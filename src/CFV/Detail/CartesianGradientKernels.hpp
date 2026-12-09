#pragma once

#include "CartesianGradient.hpp"
#include "CFV/Math/GradientEvaluation.hpp"
#include "CFV/Math/GradientLimiting.hpp"

namespace DNDS::CFV::Detail
{
    /// Runtime component count, constant-size per-component scratch. Raw output
    /// is the ordinary gradient and remains available to viscous consumers.
    template <int dim>
    DNDS_DEVICE_CALLABLE void CartesianGradientCell(const CartesianGradientView<dim> &plan,
                                                    GradientVectorRanges vectors, GradientField mean, GradientInput boundary,
                                                    GradientOutput raw, GradientOutput limited, bool barth, index cell)
    {
        if (!plan.IsActive(cell))
            return;
        Math::EvaluateGradientCell(plan, vectors, mean, boundary, raw, cell, mean.owned.Width());
        if (!barth)
            return;
        const auto faces = plan.Faces(cell);
        for (index component = 0; component < mean.owned.Width(); ++component)
        {
            const real center = mean(cell, component);
            real lower = center, upper = center, positive = 0, negative = 0;
            for (rowsize slot = 0; slot < rowsize(faces.size()); ++slot)
            {
                const index face = faces[slot], other = plan.Other(cell, face, slot);
                if (other != UnInitIndex)
                {
                    const real value = mean(other, component);
                    lower = std::min(lower, value);
                    upper = std::max(upper, value);
                }
                const auto displacement = plan.Displacement(cell, face, slot);
                real delta = 0;
                for (int direction = 0; direction < dim; ++direction)
                    delta += raw(cell, component * dim + direction) * displacement[direction];
                positive = std::max(positive, delta);
                negative = std::min(negative, delta);
            }
            real alpha = 1;
            alpha = std::min(alpha, (upper - center) / (positive + verySmallReal));
            alpha = std::min(alpha, (center - lower) / (-negative + verySmallReal));
            alpha = std::max(real(0), std::min(real(1), alpha));
            for (int direction = 0; direction < dim; ++direction)
                limited(cell, component * dim + direction) = alpha * raw(cell, component * dim + direction);
        }
    }

    template <int dim>
    DNDS_DEVICE_CALLABLE void CartesianGradientConversionRow(const CartesianGradientView<dim> &plan,
                                                             GradientInput input, GradientOutput output, index row, index firstCell, index modes,
                                                             bool toCoefficients, index firstComponent, index componentCount)
    {
        if (!plan.IsActive(firstCell + row))
            return;
        const real half = .5 * plan.mesh.CellSide(firstCell + row);
        for (index component = firstComponent; component < firstComponent + componentCount; ++component)
        {
            if (toCoefficients)
            {
                for (index mode = 0; mode < modes; ++mode)
                    output(row, component * modes + mode) = 0;
                for (int d = 0; d < dim; ++d)
                {
                    real value = input(row, component * dim + d);
                    if (!plan.identityAxes)
                    {
                        value = 0;
                        for (int k = 0; k < dim; ++k)
                            value += plan.mesh.root.axes[k][d] * input(row, component * dim + k);
                    }
                    output(row, component * modes + d) = half * value;
                }
            }
            else
                for (int d = 0; d < dim; ++d)
                {
                    real value = input(row, component * modes + d);
                    if (!plan.identityAxes)
                    {
                        value = 0;
                        for (int k = 0; k < dim; ++k)
                            value += plan.inverseAxes[k][d] * input(row, component * modes + k);
                    }
                    output(row, component * dim + d) = value / half;
                }
        }
    }
}
