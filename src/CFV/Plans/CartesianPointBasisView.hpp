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
        /// One normalized table for each box-side/full-or-half patch, shared
        /// by all cells and levels. Empty for uncached arithmetic evaluation.
        Runtime::ArrayView<const real> referenceFaceBasis;
        index facePoints = 0;
        int modes = 0, availableDerivatives = 0, cachedDerivatives = 0;
        bool identityAxes = true;

        void ValidateDevice(Runtime::Device device) const
        {
            mesh.ValidateDevice(device);
            Runtime::ValidateViewDevices(device, parameters, active);
            if (cachedDerivatives)
                referenceFaceBasis.ValidateDevice(device);
            DNDS_check_throw_info(parameters.RowCount() == 1 && modes > 0 && availableDerivatives == modes + 1 &&
                                      active.RowCount() == mesh.localCells && active.Width() == 1 &&
                                      cachedDerivatives >= 0 && cachedDerivatives <= availableDerivatives &&
                                      (cachedDerivatives ? facePoints > 0 &&
                                                               referenceFaceBasis.RowCount() == 2 * dim * (1 + (1 << (dim - 1))) * facePoints &&
                                                               referenceFaceBasis.Width() == modes * cachedDerivatives
                                                         : !referenceFaceBasis.RowCount()),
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
        /// globalPoint = global face ID * facePoints + point within that face.
        /// FaceInCell accepts the global face ID and directly reads its parent
        /// map; it does not search or index the cell's incidence list.
        DNDS_DEVICE_CALLABLE real CachedFaceDerivative(index cell, index globalPoint, int derivative, int mode) const noexcept
        {
            DNDS_HD_assert(IsActive(cell) && globalPoint >= 0 && facePoints > 0 &&
                           derivative >= 0 && derivative < cachedDerivatives && mode >= 0 && mode < modes);
            const index face = globalPoint / facePoints;
            DNDS_HD_assert(face < mesh.localFaces);
            const auto map = mesh.FaceInCell(cell, face);
            constexpr int patches = 1 + (1 << (dim - 1));
            DNDS_HD_assert(map.boxSide < 2 * dim && map.subface < patches);
            const index row = (index(map.boxSide) * patches + map.subface) * facePoints + globalPoint % facePoints;
            real value = referenceFaceBasis(row, mode * cachedDerivatives + derivative);
            const auto &powers = parameters(0, 0).basis.orders[derivative];
            const int order = powers[0] + powers[1] + powers[2];
            const real inverseScale = 2 / mesh.CellSide(cell);
            for (int power = 0; power < order; ++power)
                value *= inverseScale;
            return value;
        }
        template <class Scalar>
        DNDS_DEVICE_CALLABLE Scalar Evaluate(index cell, index ordinal, int, const Math::TaylorPointEvaluationT<Scalar> &point,
                                             int derivative, int mode) const noexcept
        {
            if (ordinal >= 0 && derivative < cachedDerivatives)
                return DNDS::Math::ScalarCast<Scalar>(CachedFaceDerivative(cell, ordinal, derivative, mode));
            return EvaluateAtPoint(cell, point, derivative, mode);
        }
        DNDS_DEVICE_CALLABLE real Evaluate(index cell, index ordinal, int side, const std::array<real, 3> &point,
                                           int derivative, int mode) const noexcept
        {
            if (ordinal >= 0 && derivative < cachedDerivatives)
                return CachedFaceDerivative(cell, ordinal, derivative, mode);
            return Evaluate(cell, ordinal, side, PreparePoint(cell, point), derivative, mode);
        }
    };
}
