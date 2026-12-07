#pragma once

#include "CFV/Detail/CartesianReconstructionBank.hpp"
#include "CFV/Plans/CartesianFiniteVolumeView.hpp"
#include "CFV/Math/CartesianTaylorBasis.hpp"
#include "DNDS/Runtime/Array/ArrayView.hpp"

namespace DNDS::CFV::Detail
{
    template <int dim>
    struct CartesianReconstructionKernelView
    {
        CartesianFiniteVolumeView<dim> geometry;
        CartesianReconstructionBankView<dim> bank;
        Runtime::ArrayView<const LocalIndex> boundaryFaces;
        Runtime::ArrayView<const index> selected;
        Runtime::ArrayView<const Math::CartesianTaylorBasisParameters> basis;
        Runtime::PairReadView<real> mean, coefficients;
        Runtime::ArrayView<const real> boundary;
        Runtime::ArrayView<real> output;
        index components = 0, count = 0;
        real relaxation = 1;
        bool all = true, resetStatus = true;

        DNDS_DEVICE_CALLABLE bool Sweep(index row) const
        {
            const index cell = all ? row : selected(row, 0);
            const auto entry = bank.Select(geometry.mesh, cell);
            const auto faces = geometry.mesh.CellFaces(cell);
            for (index component = 0; component < components; ++component)
            {
                real rhs[19]{};
                for (index slot = 0; slot < faces.size(); ++slot)
                {
                    const index face = faces[slot], neighbor = geometry.mesh.OtherCell(cell, face);
                    const index ordinal = bank.RawFaceOrdinal(entry, geometry.mesh, cell, face);
                    if (neighbor != UnInitIndex)
                    {
                        for (int i = 0; i < bank.modes; ++i)
                        {
                            rhs[i] += bank.Mean(entry, ordinal, i) * (mean(neighbor, component) - mean(cell, component));
                            for (int j = 0; j < bank.modes; ++j)
                                rhs[i] += bank.Coupling(entry, ordinal, i, j) * coefficients(neighbor, bank.modes * component + j);
                        }
                    }
                    else
                    {
                        index first = 0, end = boundaryFaces.RowCount();
                        while (first < end)
                        {
                            const index middle = first + (end - first) / 2;
                            if (boundaryFaces(middle, 0) < face)
                                first = middle + 1;
                            else
                                end = middle;
                        }
                        if (first == boundaryFaces.RowCount() || boundaryFaces(first, 0) != face)
                            return false;
                        for (index q = 0; q < geometry.faceRule.RowCount(); ++q)
                            for (int i = 0; i < bank.modes; ++i)
                                rhs[i] += bank.Injection(entry, ordinal, q, i) *
                                          (boundary(first * geometry.faceRule.RowCount() + q, component) - mean(cell, component));
                    }
                }
                for (int i = 0; i < bank.modes; ++i)
                {
                    real value = 0;
                    for (int j = 0; j < bank.modes; ++j)
                        value += bank.Inverse(entry, i, j) * rhs[j];
                    value = relaxation * value + (1 - relaxation) * coefficients(cell, bank.modes * component + i);
                    if (!std::isfinite(value))
                        return false;
                    output(cell, bank.modes * component + i) = value;
                }
            }
            return true;
        }

        template <bool IdentityFrame>
        DNDS_DEVICE_CALLABLE bool Sample(index row, Runtime::ArrayView<const index> cells,
                                         Runtime::ArrayView<const real> points, int derivative) const
        {
            const index cell = cells(row, 0);
            if (cell < 0 || cell >= geometry.mesh.localCells)
                return false;
            for (int axis = 0; axis < 3; ++axis)
                if (!std::isfinite(points(row, axis)))
                    return false;
            const auto center = geometry.GetCellCent(cell);
            const auto point = basis(0, 0).template Point<IdentityFrame>(
                {points(row, 0), points(row, 1), points(row, 2)}, {center[0], center[1], center[2]}, geometry.GetCellScale(cell));
            for (index component = 0; component < components; ++component)
            {
                real value = derivative ? 0 : mean(cell, component);
                for (int mode = 0; mode < basis(0, 0).basis.size - 1; ++mode)
                    value += basis(0, 0).template ReconstructionDerivative<IdentityFrame>(derivative, mode, point) *
                             coefficients(cell, (basis(0, 0).basis.size - 1) * component + mode);
                if (!std::isfinite(value))
                    return false;
                output(row, component) = value;
            }
            return true;
        }
    };

    void LaunchCartesianSweep(Runtime::ExecutionContext, CartesianReconstructionKernelView<2>, Runtime::ArrayView<int>);
    void LaunchCartesianSweep(Runtime::ExecutionContext, CartesianReconstructionKernelView<3>, Runtime::ArrayView<int>);
    void LaunchCartesianSample(Runtime::ExecutionContext, CartesianReconstructionKernelView<2>, Runtime::ArrayView<const index>,
                               Runtime::ArrayView<const real>, int, bool, Runtime::ArrayView<int>);
    void LaunchCartesianSample(Runtime::ExecutionContext, CartesianReconstructionKernelView<3>, Runtime::ArrayView<const index>,
                               Runtime::ArrayView<const real>, int, bool, Runtime::ArrayView<int>);
}
