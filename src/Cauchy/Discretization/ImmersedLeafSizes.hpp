#pragma once

#include "Geom/Cartesian/ImmersedSurface.hpp"
#include "DNDS/Core/OMP.hpp"

namespace DNDS::Cauchy::ImmersedDetail
{
    template <int dim>
    std::vector<real> LeafSizes(const Geom::Cartesian::CartesianCellSpace<dim> &space, const std::vector<Geom::Cartesian::WallIntercept> &rule)
    {
        const auto &tree = space.Mesh().Topology();
        const auto &root = space.Mesh().Root();
        std::vector<std::array<uint32_t, dim>> cells(rule.size());
        tree.Context()->LocalStage([&]
                                   { OMP::ForSetupRows(0, index(rule.size()), [&](index i)
                                                       {
                    Geom::Cartesian::Point<dim> p;
                    std::copy_n(rule[i].point.data(), dim, p.begin());
                    const auto q = root.Normalized(p);
                    for (int j = 0; j < dim; ++j)
                    {
                        DNDS_check_throw_info(q[j] > 0 && q[j] < 1, "immersed force point outside tree");
                        cells[i][j] = uint32_t(q[j] * tree.Topology().LatticeSize());
                    } }); });
        const auto hits = tree.LocateLeaves(cells);
        std::vector<real> sizes;
        tree.Context()->LocalStage([&]
                                   {
                const auto read = hits.leaves.Read();
                const auto rows = read.View();
                sizes.resize(rule.size());
                OMP::ForSetupRows(0, index(rule.size()), [&](index i)
                                  {
                    const auto leaves = rows[i];
                    DNDS_check_throw_info(leaves.size() == 1, "missing immersed force leaf");
                    sizes[size_t(i)] = std::ldexp(root.side, -int(leaves[0].key.level));
                }); });
        return sizes;
    }
}
