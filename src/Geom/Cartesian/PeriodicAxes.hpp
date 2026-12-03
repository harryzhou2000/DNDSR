#pragma once

#include "CartesianCellSpace.hpp"
#include <map>
#include <set>

namespace DNDS::Geom::Cartesian
{
    /// Paired opposite root sides. Each image unit translates by one complete
    /// root axis in world space, including for a rotated or reflected root.
    template <int dim>
    struct PeriodicAxes
    {
        using Key = DyadicTree::DyadicNodeKey<dim>;
        using Tree = DyadicTree::DistributedDyadicTree<dim>;
        using Image = std::array<int, dim>;
        std::array<bool, dim> enabled{};

        unsigned Mask() const
        {
            unsigned mask = 0;
            for (int i = 0; i < dim; ++i)
                if (enabled[i])
                    mask |= 1u << i;
            return mask;
        }
        Point<dim> Translation(const CartesianRoot<dim> &root, const Image &image) const
        {
            Point<dim> offset{};
            for (int i = 0; i < dim; ++i)
                for (int j = 0; j < dim; ++j)
                    offset[i] += root.side * root.axes[i][j] * image[j];
            return offset;
        }

        /// Only nonzero images are returned. Limit queries to the opposite
        /// boundary slabs and intersect in the source's unwrapped frame.
        template <class Emit>
        DyadicTree::TreeQueryCounters Contacts(const Tree &tree, const std::vector<Key> &nodes, DyadicTree::BalanceMode mode, Emit emit) const
        {
            const auto context = tree.Context();
            Setup::AgreeControl(context, std::array<uint64_t, 2>{Mask(), unsigned(mode)});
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

        Tree Balance(Tree tree, DyadicTree::BalanceMode mode, unsigned rounds) const
        {
            for (unsigned round = 0;; ++round)
            {
                tree = tree.Balance(mode, rounds);
                std::vector<Key> nodes;
                std::vector<uint8_t> refine;
                tree.Context()->LocalStage([&]
                                           {
                    refine.resize(size_t(tree.OwnedCount()));
                    for (index row = 0; row < tree.OwnedCount(); ++row)
                        nodes.push_back(tree.OwnedNode(row)); });
                Contacts(tree, nodes, mode, [&](size_t row, const auto &neighbor, const Image &, unsigned)
                         {
                    if (neighbor.key.level > nodes[row].level + 1)
                        refine[row] = 1; });
                const auto next = tree.RefineOwned(refine);
                if (next.Generation() == tree.Generation())
                    return tree;
                tree.Context()->Preflight(round < rounds, "periodic balancing exceeded the round limit");
                tree = next;
            }
        }
    };
}
