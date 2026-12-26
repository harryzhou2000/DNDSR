#pragma once

#include "DNDS/Core/OMP.hpp"

#include "Geom/Cartesian/ImmersedSurface.hpp"
#include "Geom/Cartesian/CartesianSolid.hpp"
#include "Geom/Cartesian/CartesianCellNumbering.hpp"

namespace DNDS::Geom::Cartesian
{
    /// Geometry-only input for a sampled, oriented immersed body. The caller
    /// owns the surfaces and provides physical poses and conservative travel.
    struct ImmersedGeometryBody
    {
        const ImmersedSurface *surface;
        RigidPose pose;
    };

    struct ImmersedGeometryPhase
    {
        /// Index into the body catalog, or -1 for a fluid center.
        std::vector<int> owner;
    };

    namespace ImmersedGeometryDetail
    {
        template <int dim>
        ImmersedGeometryPhase Classify(const CartesianCellSpace<dim> &space, const std::vector<ImmersedGeometryBody> &bodies,
                                       real travel, real support, std::vector<index> &counts)
        {
            const auto &tree = space.Mesh().Topology();
            const auto &context = tree.Context();
            const auto &root = space.Mesh().Root();
            const size_t firstBody = counts.size();
            ImmersedGeometryPhase phase;
            const auto consume = [&](size_t i, const std::vector<uint8_t> &fluid)
            {
                const index rows = index(fluid.size());
                const index parts = std::min(index(OMP::DistributedThreads()), std::max(rows, index(1)));
                const index stride = rows / parts, remainder = rows % parts;
                std::vector<index> partial(size_t(parts), 0);
                OMP::ForSetupRows(0, parts, [&](index part)
                                  {
                    const index first = part * stride + std::min(part, remainder);
                    const index last = first + stride + (part < remainder);
                    index owned = 0;
                    for (index k = first; k < last; ++k)
                    {
                        if (fluid[size_t(k)]) continue;
                        DNDS_check_throw_info(phase.owner[size_t(k)] == -1, "overlapping immersed center masks");
                        phase.owner[size_t(k)] = int(i);
                        ++owned;
                    }
                    partial[size_t(part)] = owned; });
                for (const auto owned : partial)
                    counts[firstBody + i] += owned;
            };
            context->LocalStage([&]
                                {
                phase.owner.assign(size_t(tree.OwnedCount()), -1);
                counts.resize(firstBody + bodies.size());
                for (size_t i = 0; i < bodies.size(); ++i)
                {
                    DNDS_check_throw_info(bodies[i].surface, "missing immersed surface");
                    const auto &surface = *bodies[i].surface;
                    const auto [center, radius] = surface.BoundingBall(bodies[i].pose);
                    Point<dim> point;
                    std::copy_n(center.data(), dim, point.begin());
                    const auto x = root.Normalized(point);
                    for (int side = 0; side < 2 * dim; ++side)
                        if (side != surface.SymmetrySide())
                            DNDS_check_throw_info((side % 2 ? 1 - x[side / 2] : x[side / 2]) * root.side > radius + travel,
                                                  "immersed wall travel envelope touches a Cartesian outer boundary");
                    for (size_t j = 0; j < i; ++j)
                    {
                        const auto [other, r] = bodies[j].surface->BoundingBall(bodies[j].pose);
                        DNDS_check_throw_info((center - other).norm() > radius + r + 2 * travel + support,
                                              "insufficient clearance for the swept immersed donor neighborhood");
                    }
                    if (surface.Analytic())
                        consume(i, surface.ClassifyAnalytic(space, bodies[i].pose));
                } });
            // Only imported surfaces need a distributed classifier. Cauchy
            // admits one such body, standalone Geom also allows mixed lists.
            for (size_t i = 0; i < bodies.size(); ++i)
                if (!bodies[i].surface->Analytic())
                {
                    const auto fluid = bodies[i].surface->Classify(space, bodies[i].pose);
                    context->LocalStage([&]
                                        { consume(i, fluid); });
                }
            return phase;
        }

        inline void CheckCounts(std::vector<index> &counts, MPI_Comm comm)
        {
            MPI::AllreduceInPlace<MPI::Reduction::Sum, index>({counts.data(), counts.size()}, comm);
            for (index count : counts)
                DNDS_check_throw_info(count > 0, "immersed body does not cover a cell center");
        }
    }

    template <int dim>
    ImmersedGeometryPhase ClassifyImmersedGeometry(const CartesianCellSpace<dim> &space,
                                                   const std::vector<ImmersedGeometryBody> &bodies,
                                                   real travel, real support)
    {
        std::vector<index> counts;
        auto phase = ImmersedGeometryDetail::Classify(space, bodies, travel, support, counts);
        ImmersedGeometryDetail::CheckCounts(counts, space.Mesh().Topology().Context()->Communicator());
        return phase;
    }

    template <int dim>
    CartesianSolidMask<dim> PrepareImmersedGeometryMask(const CartesianCellSpace<dim> &space,
                                                        const std::vector<ImmersedGeometryBody> &bodies,
                                                        const ImmersedGeometryPhase &phase,
                                                        SolidGuardSettings guards)
    {
        std::vector<SolidCellRecord> records(phase.owner.size());
        OMP::ForSetupRows(0, index(records.size()), [&](index i)
                          {
            if (phase.owner[i] >= 0)
            {
                const auto &body = *bodies.at(size_t(phase.owner[i])).surface;
                records[i] = {body.Body(), body.Zone(), SolidCellKind::Hole};
            } });
        return CartesianSolidMask<dim>::PrepareImmersed(space, records, std::move(guards));
    }

    /// Geometry publication for an ordered set of poses on one candidate tree.
    /// Each sample retains its own center activity; support is their union.
    /// Surfaces are borrowed from the stationary material catalog and must
    /// outlive this preparation object. All participants construct it together.
    template <int dim>
    class ImmersedGeometry
    {
        CartesianCellSpace<dim> _space;
        std::vector<std::vector<ImmersedGeometryBody>> _bodies;
        std::vector<ImmersedGeometryPhase> _phases;
        std::vector<std::vector<uint8_t>> _activity;
        std::vector<uint8_t> _support;

    public:
        ImmersedGeometry(CartesianCellSpace<dim> space,
                         std::vector<std::vector<ImmersedGeometryBody>> bodies,
                         const std::vector<real> &travel, real supportRadius)
            : _space(std::move(space)), _bodies(std::move(bodies)),
              _support(size_t(_space.Mesh().Topology().OwnedCount()), 0)
        {
            DNDS_check_throw_info(!_bodies.empty() && _bodies.size() == travel.size(),
                                  "invalid immersed geometry sample list");
            std::vector<index> counts;
            for (size_t sample = 0; sample < _bodies.size(); ++sample)
            {
                _phases.push_back(ImmersedGeometryDetail::Classify(_space, _bodies[sample], travel[sample], supportRadius, counts));
                _activity.emplace_back(_support.size(), 0);
                OMP::ForRows(0, index(_support.size()), [&](index leaf)
                             {
                    _activity.back()[leaf] = _phases.back().owner[leaf] < 0;
                    _support[leaf] |= _activity.back()[leaf]; });
            }
            ImmersedGeometryDetail::CheckCounts(counts, _space.Mesh().Topology().Context()->Communicator());
        }

        size_t Samples() const { return _phases.size(); }
        const ImmersedGeometryPhase &Phase(size_t sample) const { return _phases.at(sample); }
        const std::vector<uint8_t> &Activity(size_t sample) const { return _activity.at(sample); }
        const std::vector<uint8_t> &Support() const { return _support; }
        /// Collective publication; callers retain the returned immutable map
        /// for the entire interval and all stage operators.
        CartesianCellNumbering BuildNumbering() const
        {
            return CartesianCellNumbering::Build(_space.Cells(), _support);
        }
        CartesianSolidMask<dim> Mask(size_t sample, SolidGuardSettings guards) const
        {
            return PrepareImmersedGeometryMask(_space, _bodies.at(sample), _phases.at(sample), std::move(guards));
        }
    };

}
