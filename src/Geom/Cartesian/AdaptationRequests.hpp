#pragma once

#include "CartesianTransition.hpp"
#include <variant>

namespace DNDS::Geom::Cartesian
{
    enum class CoarseningVote : uint8_t
    {
        Abstain,
        Permit,
        Veto
    };

    struct LeafRequest
    {
        unsigned minimumLevel = 0;
        CoarseningVote coarsening = CoarseningVote::Abstain;
    };

    struct LeafDecision
    {
        unsigned minimumFinalLevel, maximumFinalLevel;
        bool veto, migrated;
    };

    /// Immutable source-sized controls. Vetoes are lower bounds on the
    /// original spatial extent and survive every split, merge and rank cut.
    class AdaptationRequests
    {
        std::variant<CartesianCellSpace<2>, CartesianCellSpace<3>> _base;
        std::shared_ptr<const void> _epoch;
        uint64_t _version;
        std::vector<LeafRequest> _rows;

    public:
        template <int dim>
        AdaptationRequests(CartesianCellSpace<dim> source, uint64_t version, std::vector<LeafRequest> rows,
                           std::shared_ptr<const void> epoch = {})
            : _base(std::move(source)), _epoch(std::move(epoch)), _version(version), _rows(std::move(rows)) {}
        uint64_t Version() const { return _version; }
        const auto &Rows() const { return _rows; }

        /// One result per original request. The inverse overlap includes
        /// remote descendants and resolves the final, post-balance levels.
        template <int dim>
        std::vector<LeafDecision> Decisions(const CartesianTransition<dim> &transition,
                                            const std::shared_ptr<const void> &epoch = {}) const
        {
            ValidateFor(transition.Source(), epoch);
            const auto &inverse = transition.Inverse();
            DNDS_check_throw_info(_rows.size() + 1 == inverse.Offsets().size(), "invalid adaptation request extent");
            std::vector<LeafDecision> result;
            result.reserve(_rows.size());
            for (size_t row = 0; row < _rows.size(); ++row)
            {
                LeafDecision decision{UINT_MAX, 0, _rows[row].coarsening == CoarseningVote::Veto, false};
                for (index slot = inverse.Offsets()[row]; slot < inverse.Offsets()[row + 1]; ++slot)
                {
                    const auto &pair = inverse.Pairs()[slot];
                    const unsigned level = pair.source.key.level;
                    decision.minimumFinalLevel = std::min(decision.minimumFinalLevel, level);
                    decision.maximumFinalLevel = std::max(decision.maximumFinalLevel, level);
                    decision.migrated |= pair.migrated;
                }
                result.push_back(decision);
            }
            return result;
        }

        template <int dim>
        void ValidateFor(const CartesianCellSpace<dim> &space, const std::shared_ptr<const void> &epoch = {}) const
        {
            const auto *base = std::get_if<CartesianCellSpace<dim>>(&_base);
            DNDS_check_throw_info(base && base->Cells().SameOrder(space.Cells()) && _epoch == epoch, "stale adaptation request order or epoch");
        }
        template <int dim>
        void ValidateSource(const DyadicTree::DistributedDyadicTree<dim> &source, const CartesianRoot<dim> &root,
                            uint64_t version, unsigned maximumLevel) const
        {
            const auto *base = std::get_if<CartesianCellSpace<dim>>(&_base);
            DNDS_check_throw_info(base && base->Mesh().Topology().PublicationIdentity() == source.PublicationIdentity() &&
                                      base->Mesh().Root().origin == root.origin && base->Mesh().Root().axes == root.axes &&
                                      base->Mesh().Root().side == root.side && _version == version && _rows.size() == size_t(source.OwnedCount()),
                                  "stale adaptation request tree, root, version or row count");
            for (const auto &request : _rows)
                DNDS_check_throw_info(request.minimumLevel <= maximumLevel && unsigned(request.coarsening) <= unsigned(CoarseningVote::Veto),
                                      "inadmissible external adaptation request");
        }
        template <int dim>
        Setup::ExchangeCounters Apply(const DyadicTree::DistributedDyadicTree<dim> &current,
                                      std::vector<real> &caps) const
        {
            const auto &mesh = std::get<CartesianCellSpace<dim>>(_base).Mesh();
            const auto &source = mesh.Topology();
            return VisitOverlaps(source, current, [&](index row)
                                 {
                    const auto &request = _rows[row];
                    const bool veto = request.coarsening == CoarseningVote::Veto;
                    const auto level = veto ? std::max(request.minimumLevel, unsigned(source.OwnedNode(row).level)) : request.minimumLevel;
                    return level; }, [&](index row, const auto &, uint64_t level)
                                 {
                    if (level) caps[row] = std::min(caps[row], std::ldexp(mesh.Root().side, -int(level))); });
        }
    };
}
