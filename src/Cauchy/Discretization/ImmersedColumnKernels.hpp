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

    /// Normalization is by the full physical support of this face, including
    /// resolved sites. The integrated modeled flux is divided by the Cartesian
    /// area exactly once, here. All face quadrature rows use that density.
    template <class Columns, class Values, class Traces>
    DNDS_DEVICE_CALLABLE void SumImmersedFlux(ImmersedFaceColumns f, Columns columns, Values values, Traces traces)
    {
        real total = 0, modeled = 0;
        std::array<real, 4> flux{};
        for (index i = f.first; i < f.end; ++i)
        {
            const auto q = columns(i, 0);
            total += q.area;
            if (values(q.site, 4) == 0)
                continue;
            modeled += q.area;
            for (int d = 0; d < 4; ++d)
                flux[d] += q.area * values(q.site, d);
        }
        for (index i = f.point; i < f.point + f.count; ++i)
        {
            traces(i, ShiftedWall::Fraction) = total > 0 ? modeled / total : 0;
            for (int d = 0; d < 4; ++d)
                traces(i, ShiftedWall::Model + d) = flux[d] / f.area;
        }
    }
}
