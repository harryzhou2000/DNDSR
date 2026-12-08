#pragma once

#include "CFV/Math/CartesianTaylorBasis.hpp"
#include "Geom/Cartesian/CartesianMeshView.hpp"

namespace DNDS::CFV
{
    /// Borrowed arithmetic basis. Cells carry keys only; moments and the root
    /// derivative transform are shared by every cell. Derivatives use physical
    /// Cartesian coordinates, while modal coefficients use the tree root axes.
    template <int dim>
    struct CartesianPointBasisView
    {
        Geom::Cartesian::CartesianMeshKernelView<dim> mesh;
        Runtime::ArrayView<const Math::CartesianTaylorBasisParameters> parameters;
        Runtime::ArrayView<const uint8_t> active;
        int modes = 0, availableDerivatives = 0, cachedDerivatives = 0;
        bool identityAxes = true;

        void ValidateDevice(Runtime::Device device) const
        {
            mesh.ValidateDevice(device);
            Runtime::ValidateViewDevices(device, parameters, active);
            DNDS_check_throw_info(parameters.RowCount() == 1 && modes > 0 && availableDerivatives == modes + 1 &&
                                      active.RowCount() == mesh.localCells && active.Width() == 1,
                                  "invalid Cartesian point-basis extent");
        }
        DNDS_DEVICE_CALLABLE bool IsActive(index cell) const
        {
            DNDS_HD_assert(cell >= 0 && cell < mesh.localCells);
            return active(cell, 0) != 0;
        }
        /// Select IdentityFrame outside the hot loop to eliminate the root
        /// rotation entirely for axis-aligned trees.
        template <bool IdentityFrame, class Scalar = real>
        DNDS_DEVICE_CALLABLE Math::TaylorPointEvaluationT<Scalar> PreparePointInFrame(
            index cell, const std::array<real, 3> &point) const noexcept
        {
            DNDS_HD_assert(IsActive(cell));
            const auto center = mesh.CellCenter(cell);
            std::array<real, 3> worldCenter{};
            for (int axis = 0; axis < dim; ++axis)
                worldCenter[axis] = center[axis];
            return parameters(0, 0).template Point<IdentityFrame, Scalar>(point, worldCenter, .5 * mesh.CellSide(cell));
        }
        template <class Scalar = real>
        DNDS_DEVICE_CALLABLE Math::TaylorPointEvaluationT<Scalar> PreparePoint(
            index cell, const std::array<real, 3> &point) const noexcept
        {
            return identityAxes ? PreparePointInFrame<true, Scalar>(cell, point)
                                : PreparePointInFrame<false, Scalar>(cell, point);
        }
        template <bool IdentityFrame, class Scalar>
        DNDS_DEVICE_CALLABLE Scalar EvaluateAtPointInFrame(index, const Math::TaylorPointEvaluationT<Scalar> &point,
                                                           int derivative, int mode) const noexcept
        {
            DNDS_HD_assert(derivative >= 0 && derivative < availableDerivatives && mode >= 0 && mode < modes);
            return parameters(0, 0).template ReconstructionDerivative<IdentityFrame>(derivative, mode, point);
        }
        template <class Scalar>
        DNDS_DEVICE_CALLABLE Scalar EvaluateAtPoint(index cell, const Math::TaylorPointEvaluationT<Scalar> &point,
                                                    int derivative, int mode) const noexcept
        {
            return identityAxes ? EvaluateAtPointInFrame<true>(cell, point, derivative, mode)
                                : EvaluateAtPointInFrame<false>(cell, point, derivative, mode);
        }
        template <class Scalar>
        DNDS_DEVICE_CALLABLE Scalar Evaluate(index cell, index, int, const Math::TaylorPointEvaluationT<Scalar> &point,
                                             int derivative, int mode) const noexcept
        {
            return EvaluateAtPoint(cell, point, derivative, mode);
        }
        DNDS_DEVICE_CALLABLE real Evaluate(index cell, index ordinal, int side, const std::array<real, 3> &point,
                                           int derivative, int mode) const noexcept
        {
            return Evaluate(cell, ordinal, side, PreparePoint(cell, point), derivative, mode);
        }
    };
}
