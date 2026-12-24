#include "ImmersedObservations.hpp"
#include "ImmersedLeafSizes.hpp"
#include "FiniteVolume.hpp"
#include "ImmersedWall.hpp"
#include "Geom/Setup/RecordBatch.hpp"
#include "Geom/Cartesian/RootQueryGeometry.hpp"
#include "DNDS/Core/OMP.hpp"
#include "DNDS/Math/HardEigen.hpp"
#include <utility>

namespace DNDS::Cauchy
{
    using Geom::tPoint;

    ImmersedCurvature ImmersedCurvature::Fit(int dim, real h, const std::vector<std::pair<index, tPoint>> &offsets)
    {
        ImmersedCurvature result;
        if (offsets.empty())
            return result;
        Eigen::MatrixXd design(offsets.size(), dim), inverse;
        Eigen::VectorXd weights(offsets.size());
        for (size_t j = 0; j < offsets.size(); ++j)
        {
            const auto &dx = offsets[j].second;
            DNDS_check_throw_info(h > 0 && dx.norm() > 0, "degenerate gradient-neighbor offset");
            weights[j] = h / dx.norm();
            design.row(j) = dx.head(dim).transpose() * (weights[j] / h);
        }
        result.complete = HardEigen::EigenSVDInverse(design, inverse, 1e-10, 1e-13).rank == dim;
        for (size_t j = 0; j < offsets.size(); ++j)
        {
            tPoint w = tPoint::Zero();
            w.head(dim) = inverse.col(j) * (weights[j] / h);
            result.entries.push_back({offsets[j].first, w});
        }
        return result;
    }

    namespace
    {
        namespace C = Geom::Cartesian;
        namespace R = Runtime;

        template <class Point>
        tPoint World(const Point &x)
        {
            tPoint v = tPoint::Zero();
            std::copy(x.begin(), x.end(), v.data());
            return v;
        }

        template <int dim>
        void AssignSites(const CartesianDomainSource<dim> &source, const ImmersedWall &wall,
                         const std::vector<BoundaryPoint> &faces, std::vector<ImmersedReceiver> &sites)
        {
            const auto &tree = source.space.Mesh().Topology();
            const auto &context = tree.Context();
            const C::RootQueryGeometry<dim> root(source.space.Mesh().Root(), tree.Topology().Height());
            const auto poses = wall.At(0, context);
            const auto meshRead = source.space.Mesh().AcquireRead();
            const auto grid = meshRead.HostView();
            for (size_t b = 0; b < wall.bodies.size(); ++b)
            {
                const auto &surface = wall.bodies[b].surface;
                const auto rule = wall.stationary ? wall.stationary->Quadrature() : surface.Quadrature(poses[b].pose);
                const auto h = ImmersedDetail::LeafSizes(source.space, rule);
                std::vector<Geom::DyadicTree::LatticeBox<dim>> boxes;
                // Only surface-adjacent cells have receiver metadata. Keep
                // one entry per actual subface, including split faces.
                std::map<index, std::vector<std::pair<index, index>>> rows;
                context->LocalStage([&]
                                    {
                    std::vector<index> patches(faces.size(), -1);
                    if (wall.stationary)
                        OMP::ForSetupRows(0, index(faces.size()), [&](index j)
                                          {
                            const auto &face = faces[size_t(j)];
                            if (face.zone != surface.Zone()) return;
                            const auto leaf = source.numbering->CellToLeaf(face.cell);
                            patches[size_t(j)] = wall.stationary->Project(Geom::tPointConstMap(face.point.data()),
                                2 * grid.CellSide(leaf), World(grid.CellCenter(leaf))).patch;
                        });
                    for (size_t j=0;j<faces.size();++j)
                    {
                        const auto &f=faces[j];
                        if (f.zone!=surface.Zone()) continue;
                        const auto leaf=source.numbering->CellToLeaf(f.cell);
                        rows[leaf].emplace_back(patches[j],index(j));
                    }
                    boxes.resize(rule.size());
                    OMP::ForSetupRows(0, index(rule.size()), [&](index j)
                                      {
                        const auto &p=rule[size_t(j)].point;
                        tPoint r=tPoint::Constant(3*h[size_t(j)]);
                        if constexpr (dim==2) r.z()=0;
                        const auto box=root.LatticeEnclosure({p-r,p+r});
                        DNDS_check_throw_info(box,"immersed quadrature outside tree");
                        boxes[size_t(j)] = *box;
                    }); });
                const auto hits = tree.IntersectBoxes(boxes);
                std::map<std::pair<int, index>, index> slots;
                std::vector<R::RowRequest> requests;
                R::Array<index> patches;
                context->LocalStage([&]
                                    {
                    tree.ValidateFor(hits);
                    const auto read=hits.leaves.Read();
                    for (size_t j=0;j<rule.size();++j)
                        for (const auto &hit : read.View()[j])
                        {
                            auto [it,added]=slots.try_emplace({hit.owner,hit.local},index(requests.size()));
                            if (added) requests.push_back({hit.owner,hit.local,it->second});
                        }
                    patches=R::BuildArrayRows<index>(tree.OwnedCount(),
                        [&](size_t i){auto it=rows.find(i);return it==rows.end()?size_t(0):it->second.size();},
                        [&](size_t i,auto out){
                            auto it=rows.find(i);
                            if (it!=rows.end())
                                for (size_t k=0;k<it->second.size();++k) out[k]=it->second[k].first;
                        }); });
                const R::RowTransferPlan lookup(context, tree.OwnedCount(), index(requests.size()), requests);
                const R::PayloadPlan plan(lookup, patches.Layout(), R::ElementSchema::Arithmetic<index>());
                R::Array<index> received(plan.DestinationLayout());
                auto binding = plan.Bind(patches, received);
                binding.Begin().Wait();
                std::vector<std::array<index, 6>> ids;
                std::vector<std::array<real, 7>> values;
                std::vector<std::vector<index>> send(MPIInfo(context->Communicator()).size);
                context->LocalStage([&]
                                    {
                    const auto read=hits.leaves.Read();
                    const auto reply=received.Read();
                    const auto hitRows = read.View();
                    const auto patchRows = reply.View();
                    const auto &lookup = std::as_const(slots);
                    std::vector<index> winners(rule.size());
                    OMP::ForSetupRows(0, index(rule.size()), [&](index j)
                                      {
                        const auto &q=rule[size_t(j)];
                        std::optional<std::array<real,4>> best;
                        index winner=-1;
                        for (const auto &hit : hitRows[j])
                        {
                            const auto slot=lookup.at({hit.owner,hit.local});
                            const auto labels=patchRows[slot];
                            if (std::find(labels.begin(),labels.end(),q.patch)==labels.end()) continue;
                            const tPoint x=root.Sample(hit.key,1u<<dim);
                            const tPoint dx=x-q.point;
                            const std::array<real,4> key{dx.squaredNorm(),x.x(),x.y(),x.z()};
                            if ((best && key>=*best) || dx.dot(q.normal)<=0 || dx.norm()>3*h[j] || (q.visible && !q.visible(x))) continue;
                            bool clear=true;
                            for (size_t other=0;other<wall.bodies.size();++other)
                                if (other!=b)
                                {
                                    const auto [center,radius]=wall.bodies[other].surface.BoundingBall(poses[other].pose);
                                    const auto t=std::clamp(dx.dot(center-q.point)/dx.squaredNorm(),real(0),real(1));
                                    if ((q.point+t*dx-center).norm()<=radius) clear=false;
                                }
                            if (!clear) continue;
                            best=key;
                            winner=slot;
                        }
                        DNDS_check_throw_info(winner>=0,"missing visible same-patch Cartesian receiver at physical quadrature site "+std::to_string(q.primitive));
                        winners[size_t(j)] = winner;
                    });
                    for (size_t j=0;j<rule.size();++j)
                    {
                        const auto &q = rule[j];
                        const auto &row=requests[size_t(winners[j])];
                        send[row.sourceRank].push_back(index(ids.size()));
                        ids.push_back({row.sourceRow,q.patch,q.primitive,q.site,q.ownerRank,q.ownerRow});
                        values.push_back({q.point.x(),q.point.y(),q.point.z(),q.normal.x(),q.normal.y(),q.normal.z(),q.weight});
                    } });
                const auto keys = Geom::Setup::ExchangeRecords(context, ids, send);
                const auto records = Geom::Setup::ExchangeRecords(context, values, send);
                context->LocalStage([&]
                                    {
                    const auto keysRead=keys.rows.Read();
                    const auto data=records.rows.Read();
                    const tPoint origin=Geom::tPointConstMap(poses[b].sample.center.data());
                    DNDS_check_throw_info(keys.sourceOffsets==records.sourceOffsets,"inconsistent surface site routes");
                    const auto siteKeys = keysRead.View();
                    const auto siteData = data.View();
                    const auto &faceRows = std::as_const(rows);
                    const size_t first = sites.size();
                    sites.resize(first + size_t(keys.rows.RowCount()));
                    OMP::ForSetupRows(0, keys.rows.RowCount(), [&](index i)
                                      {
                        const int rank = int(std::upper_bound(keys.sourceOffsets.begin(), keys.sourceOffsets.end(), i) - keys.sourceOffsets.begin() - 1);
                        const index cell = siteKeys(i, 0), patch = siteKeys(i, 1);
                        const auto *v = siteData.Row(i);
                        const tPoint point = Geom::tPointConstMap(v);
                        index receiver = -1;
                        std::array<real, 4> best{};
                        for (const auto &[label, j] : faceRows.at(cell))
                        {
                            if (label != patch) continue;
                            const tPoint x = Geom::tPointConstMap(faces[j].point.data());
                            const std::array<real, 4> key{(point - x).squaredNorm(), x.x(), x.y(), x.z()};
                            if (receiver < 0 || key < best) { receiver = j; best = key; }
                        }
                        DNDS_check_throw_info(receiver >= 0, "missing routed immersed receiver");
                        const auto numeric = source.numbering->LeafToCell(cell);
                        DNDS_check_throw_info(numeric != UnInitIndex, "immersed receiver has no numerical cell");
                        sites[first + size_t(i)] = {surface.Body(), numeric, receiver, point, Geom::tPointConstMap(v + 3), point - origin,
                                                   World(grid.CellCenter(cell)), v[6], grid.CellSide(cell), surface.Zone(), rank != tree.Rank(), siteKeys(i, 2),
                                                   siteKeys(i, 3), int(siteKeys(i, 4)), siteKeys(i, 5)};
                    }); });
            }
        }
    }

    ImmersedObservations::ImmersedObservations(const FiniteVolume &fv)
    {
        const auto &geometry = fv.PreparedGeometry();
        const int degree = fv.Settings().numerics.reconstruction == "variational" ? fv.Settings().numerics.cfv.maxOrder : 1;
        const auto faces = fv.BoundaryFaces();
        std::map<index, ImmersedCurvature> curvature;
        geometry.VisitSource([&](const auto &source)
                             {
            if constexpr (!std::is_same_v<std::decay_t<decltype(source)>,ssp<Geom::UnstructuredMesh>>)
            {
                AssignSites(source,*geometry.Immersed(),faces,_sites);
                fv.Metrics().Communication()->LocalStage([&]{
                    const auto read=source.space.Mesh().AcquireRead();
                    const auto grid=read.HostView();
                    const auto activeRead=source.solid.AcquireRead();
                    const auto active=activeRead.HostView();
                    const int dim=geometry.Dimension();
                    Geom::tGPoint axes=Geom::tGPoint::Identity();
                    for (int i=0;i<dim;++i)
                        for (int j=0;j<dim;++j) axes(i,j)=grid.root.axes[i][j];
                    _basis=CFV::Math::MakeCartesianTaylorBasis(dim,degree,axes);
                    if (degree>1 || !fv.Equation().IsACM()) return;
                    for (const auto &q:_sites)
                    {
                        if (curvature.count(q.cell)) continue;
                        std::vector<std::pair<index,tPoint>> offsets;
                        const auto leaf=source.numbering->CellToLeaf(q.cell);
                        for (auto f:grid.CellFaces(leaf))
                        {
                            const auto other=grid.OtherCell(leaf,f);
                            if (other<0 || !active.IsActive(other) || grid.IsPeriodicFace(f)) continue;
                            const auto numeric=source.numbering->LeafToCell(other);
                            DNDS_check_throw_info(numeric != UnInitIndex,"active curvature neighbor has no numerical cell");
                            offsets.emplace_back(numeric,World(grid.CellCenter(other))-q.center);
                        }
                        auto fit=ImmersedCurvature::Fit(dim,q.side,offsets);
                        for (auto &entry:fit.entries) entry.side=grid.CellSide(source.numbering->CellToLeaf(entry.neighbor));
                        curvature.emplace(q.cell,std::move(fit));
                    }
                });
            } });
        Pack(fv, curvature);
    }
}
