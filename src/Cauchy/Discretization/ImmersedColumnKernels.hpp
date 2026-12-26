#pragma once

#include "ImmersedColumns.hpp"

namespace DNDS::Cauchy
{
    /// Equilibrium, molecular or resolved (0) is selected from current means
    /// independently of the Cartesian subface distance.
    template <int SharedThreads = 0, class Stations, class Means, class Output>
    DNDS_DEVICE_CALLABLE void SelectImmersedStation(const PerfectGas &gas, ImmersedColumn column,
                                                    Stations stations, Means means, Output output)
    {
        const auto model = WallModel::ColumnGas(gas);
        const auto best = WallModel::EvaluateEquilibriumSegment<SharedThreads>(int(column.end - column.first), model, column.wall, [&](int j)
                                                                               { return stations(column.first + j, 0); }, [&](index slot)
                                                                               { return WallModel::ReadState(means, slot); }, [&](const auto &state)
                                                                               { return WallModel::CellPressure(gas, state); });
        auto flux = best.equilibrium;
        int choice = flux.height > 0 ? 1 : 0;
        if (!choice && column.molecular >= 0 && column.height > 0)
        {
            const auto state = WallModel::ReadState(means, column.molecular);
            flux = WallModel::MatchStation<false, SharedThreads>(model, column.wall, state, WallModel::CellPressure(gas, state),
                                                                 column.height, {WallModel::Damping::Molecular});
            choice = flux.height > 0 ? 2 : 0;
        }
        for (int d = 0; d < 3; ++d)
            output(column.site, d) = choice ? flux.direction[d] * flux.shear : 0;
        output(column.site, 3) = choice ? flux.heat : 0;
        output(column.site, 4) = choice;
        output(column.site, 5) = flux.height;
    }

    /// A failed match leaves its share resolved. A grazing row with
    /// zero projected area removes resolved shear and heat entirely.
    template <class Weights, class Values, class Traces>
    DNDS_DEVICE_CALLABLE void SumImmersedFlux(ImmersedFluxRow f, Weights weights, index owned,
                                              Values values, Values ghosts, Traces traces)
    {
        real total = 0, modeled = 0;
        std::array<real, 4> flux{};
        for (index i = f.first; i < f.end; ++i)
        {
            const auto q = weights(i, 0);
            total += q.coefficient;
            const auto &source = q.slot < owned ? values : ghosts;
            const index row = q.slot < owned ? q.slot : q.slot - owned;
            if (source(row, 4) == 0)
                continue;
            modeled += q.coefficient;
            for (int d = 0; d < 4; ++d)
                flux[d] += q.coefficient * source(row, d);
        }
        traces(f.point, ShiftedWall::Fraction) = total > 0 ? modeled / total : 1;
        for (int d = 0; d < 4; ++d)
            traces(f.point, ShiftedWall::Model + d) = flux[d];
    }
}
