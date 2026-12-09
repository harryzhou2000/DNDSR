#pragma once

#include "CFV/Detail/CartesianReconstructionBank.hpp"

namespace DNDS::CFV::Detail
{
    enum class CartesianLinearOperation
    {
        Apply,
        RightHandSide,
        Residual,
        Inverse
    };

    /// Original physical-scale operators. No inverse or relaxation enters
    /// Apply/RHS/Residual; truncated inverses remain a separate operation.
    template <int dim>
    struct CartesianLinearView
    {
        Geom::Cartesian::CartesianMeshKernelView<dim> mesh;
        Geom::TreeOverset::ActiveCellFacesView activeFaces;
        CartesianReconstructionBankView<dim> bank;
        Runtime::ArrayView<const LocalIndex> boundaryFaces;
        Runtime::PairReadView<real> input;
        Runtime::ArrayView<const real> rhs, boundary;
        Runtime::ArrayView<real> output;
        index components = 0, nq = 0;

        template <CartesianLinearOperation operation>
        DNDS_DEVICE_CALLABLE bool Evaluate(index cell) const
        {
            const CartesianNumericalTopologyView<dim> topology{mesh, activeFaces};
            if (!topology.IsActive(cell))
                return true;
            const auto selected = bank.Select(topology, cell);
            const index modes = bank.modes;
            bool finite = true;
            for (index component = 0; component < components; ++component)
            {
                real values[19]{};
                if constexpr (operation == CartesianLinearOperation::Inverse)
                {
                    for (index row = 0; row < modes; ++row)
                        for (index column = 0; column < modes; ++column)
                            values[row] += bank.Inverse(selected, row, column) * input(cell, component * modes + column);
                }
                else
                {
                    if constexpr (operation != CartesianLinearOperation::RightHandSide)
                        for (index row = 0; row < modes; ++row)
                            for (index column = 0; column < modes; ++column)
                                values[row] += bank.Matrix(selected, row, column) * input(cell, component * modes + column);
                    const auto faces = topology.Faces(cell);
                    for (index slot = 0; slot < faces.size(); ++slot)
                    {
                        const index face = faces[slot], other = topology.Other(cell, face, rowsize(slot));
                        // Matrix stores A minus the self-image B blocks. The
                        // corresponding material mean difference is zero.
                        if (other == cell)
                            continue;
                        if constexpr (operation != CartesianLinearOperation::RightHandSide)
                        {
                            if (other == UnInitIndex)
                                continue;
                            const index ordinal = bank.RawFaceOrdinal(selected, topology, cell, face, rowsize(slot));
                            const real faceMeasure = bank.FaceMeasure(selected, ordinal);
                            for (index row = 0; row < modes; ++row)
                                for (index column = 0; column < modes; ++column)
                                    values[row] -= bank.Coupling(selected, ordinal, row, column, faceMeasure) * input(other, component * modes + column);
                        }
                        else
                        {
                            const index ordinal = bank.RawFaceOrdinal(selected, topology, cell, face, rowsize(slot));
                            const real faceMeasure = bank.FaceMeasure(selected, ordinal);
                            if (other != UnInitIndex)
                                for (index row = 0; row < modes; ++row)
                                    values[row] += bank.Mean(selected, ordinal, row, faceMeasure) * (input(other, component) - input(cell, component));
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
                                for (index q = 0; q < nq; ++q)
                                    for (index row = 0; row < modes; ++row)
                                        values[row] += bank.Injection(selected, ordinal, q, row, faceMeasure) * (boundary(first * nq + q, component) - input(cell, component));
                            }
                        }
                    }
                }
                for (index row = 0; row < modes; ++row)
                {
                    real value = values[row];
                    if constexpr (operation == CartesianLinearOperation::Residual)
                        value = rhs(cell, component * modes + row) - value;
                    finite = finite && std::isfinite(value);
                    output(cell, component * modes + row) = value;
                }
            }
            return finite;
        }
    };
    void LaunchCartesianLinear(Runtime::ExecutionContext, CartesianLinearView<2>, CartesianLinearOperation, Runtime::ArrayView<int>);
    void LaunchCartesianLinear(Runtime::ExecutionContext, CartesianLinearView<3>, CartesianLinearOperation, Runtime::ArrayView<int>);
}
