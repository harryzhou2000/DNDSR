#pragma once

#include "PeriodicAxesPolicy.hpp"
#include "Geom/DyadicTree/DistributedDyadicTree.hpp"

namespace DNDS::Geom::Cartesian
{
    namespace PeriodicDetail
    {
        inline void Accumulate(DyadicTree::TreeQueryCounters &to, const DyadicTree::TreeQueryCounters &from)
        {
            to.routeNodeVisits += from.routeNodeVisits;
            to.localNodeVisits += from.localNodeVisits;
            to.servedQueries += from.servedQueries;
            to.exchange += from.exchange;
        }
    }
    /// Only nonzero images are returned. Limit queries to the opposite
    /// boundary slabs and intersect in the source's unwrapped frame.
    template <int dim>
    template <class Emit>
    DyadicTree::TreeQueryCounters PeriodicAxes<dim>::Contacts(const Tree &tree, const std::vector<Key> &nodes, DyadicTree::BalanceMode mode, Emit emit) const
    {
        const auto context = tree.Context();
        Setup::AgreeControl(context, std::array<uint64_t, 2>{Mask(), unsigned(mode)});
        context->Preflight(unsigned(mode) >= 1 && unsigned(mode) <= 3, "invalid periodic contact mode");
        if (!Mask())
            return {};
        using Box = DyadicTree::LatticeBox<dim>;
        const auto extent = tree.Topology().LatticeSize();
        std::vector<Box> boxes;
        std::vector<std::pair<size_t, Image>> requests;
        context->LocalStage([&]
                            {
                for (size_t q = 0; q < nodes.size(); ++q)
                {
                    const auto bounds = tree.Bounds(nodes[q]);
                    Image image{};
                    auto append = [&](auto &&self, int axis, unsigned codim, Box box) -> void
                    {
                        if (axis == dim)
                        {
                            if (codim)
                            {
                                boxes.push_back(box);
                                requests.emplace_back(q, image);
                            }
                            return;
                        }
                        image[axis] = 0;
                        self(self, axis + 1, codim, box);
                        if (!enabled[axis] || codim >= unsigned(mode)) return;
                        for (const int direction : {-1, 1})
                        {
                            if (direction < 0 ? bounds.lower[axis] != 0 : bounds.upper[axis] != extent) continue;
                            image[axis] = direction;
                            box.lower[axis] = box.upper[axis] = direction < 0 ? extent : 0;
                            self(self, axis + 1, codim + 1, box);
                        }
                    };
                    append(append, 0, 0, bounds);
                } });
        const auto candidates = tree.IntersectBoxes(boxes);
        context->LocalStage([&]
                            {
                const auto read = candidates.leaves.Read();
                for (size_t row = 0; row < boxes.size(); ++row)
                    for (const auto &leaf : read.View()[row])
                    {
                        const auto bounds = tree.Bounds(leaf.key);
                        unsigned codim = 0;
                        for (int i = 0; i < dim; ++i)
                            codim += std::max(boxes[row].lower[i], bounds.lower[i]) == std::min(boxes[row].upper[i], bounds.upper[i]);
                        if (codim <= unsigned(mode))
                            emit(requests[row].first, leaf, requests[row].second, codim);
                    } });
        return candidates.counters;
    }

    template <int dim>
    bool PeriodicAxes<dim>::IsBalanced(const Tree &tree, DyadicTree::BalanceMode mode,
                                       DyadicTree::TreeQueryCounters *counters) const
    {
        DyadicTree::TreeQueryCounters measured;
        bool valid = tree.IsBalanced(mode, &measured);
        std::vector<Key> nodes;
        tree.Context()->LocalStage([&]
                                   {
            nodes.reserve(size_t(tree.OwnedCount()));
            for (index row = 0; row < tree.OwnedCount(); ++row) nodes.push_back(tree.OwnedNode(row)); });
        const auto periodic = Contacts(tree, nodes, mode, [&](size_t row, const auto &neighbor, const Image &, unsigned)
                                       { valid = valid && std::abs(int(neighbor.key.level) - int(nodes[row].level)) <= 1; });
        PeriodicDetail::Accumulate(measured, periodic);
        if (counters)
            *counters = measured;
        return MPI::AllreduceValue<MPI::Reduction::Min>(int(valid), tree.Context()->Communicator()) != 0;
    }

    template <int dim>
    typename PeriodicAxes<dim>::Tree PeriodicAxes<dim>::Balance(
        Tree tree, DyadicTree::BalanceMode mode, unsigned rounds,
        DyadicTree::BalanceCounters *counters, bool redistributeRounds) const
    {
        Setup::AgreeControl(tree.Context(), std::array<uint64_t, 4>{Mask(), unsigned(mode), rounds, redistributeRounds});
        if (!Mask())
            return tree.Balance(mode, rounds, counters, redistributeRounds);
        DyadicTree::BalanceCounters measured;
        measured.mode = mode;
        measured.peakLocalLeaves = uint64_t(tree.OwnedCount());
        for (;;)
        {
            std::vector<Key> nodes;
            std::vector<uint8_t> refine;
            tree.Context()->LocalStage([&]
                                       {
                refine.resize(size_t(tree.OwnedCount()));
                for (index row = 0; row < tree.OwnedCount(); ++row) nodes.push_back(tree.OwnedNode(row)); });
            const auto interior = tree.BoundaryLeafNeighbors(nodes, mode);
            PeriodicDetail::Accumulate(measured.queries, interior.counters);
            tree.Context()->LocalStage([&]
                                       {
                const auto read = interior.leaves.Read();
                for (size_t row = 0; row < nodes.size(); ++row)
                    for (const auto &neighbor : read.View()[index(row)])
                        if (neighbor.key.level > nodes[row].level + 1) refine[row] = 1; });
            const auto queries = Contacts(tree, nodes, mode, [&](size_t row, const auto &neighbor, const Image &, unsigned)
                                          {
                if (neighbor.key.level > nodes[row].level + 1) refine[row] = 1; });
            PeriodicDetail::Accumulate(measured.queries, queries);
            uint64_t changes = 0;
            for (auto flag : refine)
                changes += flag;
            if (!MPI::AllreduceValue<MPI::Reduction::Sum>(changes, tree.Context()->Communicator()))
            {
                if (counters)
                    *counters = measured;
                return tree;
            }
            tree.Context()->Preflight(measured.rounds < rounds, "periodic balancing exceeded the round limit");
            ++measured.rounds;
            measured.localRefinements += changes;
            tree = tree.RefineOwned(refine);
            measured.peakLocalLeaves = std::max(measured.peakLocalLeaves, uint64_t(tree.OwnedCount()));
            if (redistributeRounds)
            {
                std::vector<double> weights;
                tree.Context()->LocalStage([&]
                                           { weights.assign(size_t(tree.OwnedCount()), 1.); });
                Setup::ExchangeCounters migration;
                tree = tree.Repartition(tree.WeightedCuts(weights), nullptr, &migration);
                measured.migration += migration;
                measured.peakLocalLeaves = std::max(measured.peakLocalLeaves, uint64_t(tree.OwnedCount()));
            }
        }
    }
}
