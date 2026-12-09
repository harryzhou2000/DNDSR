#pragma once

#include "CFV/Math/CartesianTaylorBasis.hpp"
#include "CFV/Plans/CartesianPointGeometryView.hpp"
#include "CFV/Plans/CartesianRadialGeometry.hpp"

namespace DNDS::CFV
{
    /// Borrowed arithmetic basis. Cells carry keys only; moments and the root
    /// derivative transform are shared by every cell. Derivatives use physical
    /// Cartesian coordinates, while modal coefficients use the tree root axes.
    template <int dim>
    struct CartesianPointBasisView
    {
        CartesianPointGeometryView<dim> mesh;
        Runtime::ArrayView<const Math::CartesianTaylorBasisParameters> parameters;
        Runtime::ArrayView<const uint8_t> active;
        /// One normalized table for each box-side/full-or-half patch, shared
        /// by all cells and levels. Empty for uncached arithmetic evaluation.
        Runtime::ArrayView<const real> referenceFaceBasis;
        index facePoints = 0;
        int modes = 0, availableDerivatives = 0, cachedDerivatives = 0;
        bool identityAxes = true;
        bool axisymmetric = false;

        DNDS_DEVICE_CALLABLE real MomentCorrection(index cell, int mode) const noexcept
        {
            if (!axisymmetric)
                return 0;
            const auto &parameter = parameters(0, 0);
            return parameter.Moment(mode) - parameter.RadialMoment(mode, mesh.CellCenter(cell)[1],
                                                                   .5 * mesh.CellSide(cell), CartesianRadialDirection<dim>(mesh));
        }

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
        DNDS_DEVICE_CALLABLE Scalar EvaluateAtPointInFrame(index cell, const Math::TaylorPointEvaluationT<Scalar> &point,
                                                           int derivative, int mode) const noexcept
        {
            DNDS_HD_assert(derivative >= 0 && derivative < availableDerivatives && mode >= 0 && mode < modes);
            const Scalar value = parameters(0, 0).template ReconstructionDerivative<IdentityFrame>(derivative, mode, point);
            return derivative == 0 && axisymmetric ? value + Scalar(MomentCorrection(cell, mode + 1)) : value;
        }
        template <class Scalar>
        DNDS_DEVICE_CALLABLE Scalar EvaluateAtPoint(index cell, const Math::TaylorPointEvaluationT<Scalar> &point,
                                                    int derivative, int mode) const noexcept
        {
            return identityAxes ? EvaluateAtPointInFrame<true>(cell, point, derivative, mode)
                                : EvaluateAtPointInFrame<false>(cell, point, derivative, mode);
        }
        /// globalPoint = global face ID * facePoints + point within that face.
        /// The explicit parent side distinguishes both occurrences of a self
        /// periodic face; the material cell ID alone cannot identify its side.
        DNDS_DEVICE_CALLABLE real CachedFaceDerivative(index cell, index globalPoint, int side, int derivative, int mode) const noexcept
        {
            DNDS_HD_assert(IsActive(cell) && globalPoint >= 0 && facePoints > 0 &&
                           derivative >= 0 && derivative < cachedDerivatives && mode >= 0 && mode < modes);
            const index row = CachedFaceRow(cell, globalPoint, side);
            real value = referenceFaceBasis(row, mode * cachedDerivatives + derivative);
            if (derivative == 0 && axisymmetric)
                value += MomentCorrection(cell, mode + 1);
            const auto &powers = parameters(0, 0).basis.orders[derivative];
            const int order = powers[0] + powers[1] + powers[2];
            const real inverseScale = 2 / mesh.CellSide(cell);
            for (int power = 0; power < order; ++power)
                value *= inverseScale;
            return value;
        }
        DNDS_DEVICE_CALLABLE index CachedFaceRow(index cell, index globalPoint, int side) const noexcept
        {
            const index face = globalPoint / facePoints;
            DNDS_HD_assert(face < mesh.localFaces);
            DNDS_HD_assert((side == 0 || side == 1) && mesh.FaceCells(face)[side] == cell);
            const auto map = mesh.FaceInParent(face, unsigned(side));
            constexpr int patches = 1 + (1 << (dim - 1));
            DNDS_HD_assert(map.boxSide < 2 * dim && map.subface < patches);
            return (index(map.boxSide) * patches + map.subface) * facePoints + globalPoint % facePoints;
        }
        /// Compatibility for unambiguous material incidences.
        DNDS_DEVICE_CALLABLE real CachedFaceDerivative(index cell, index globalPoint, int derivative, int mode) const noexcept
        {
            DNDS_HD_assert(facePoints > 0 && globalPoint >= 0);
            const auto parents = mesh.FaceCells(globalPoint / facePoints);
            DNDS_HD_assert(parents[0] != parents[1]);
            return CachedFaceDerivative(cell, globalPoint, parents[0] == cell ? 0 : 1, derivative, mode);
        }
        template <class Scalar>
        DNDS_DEVICE_CALLABLE Scalar Evaluate(index cell, index ordinal, int side, const Math::TaylorPointEvaluationT<Scalar> &point,
                                             int derivative, int mode) const noexcept
        {
            if (ordinal >= 0 && derivative < cachedDerivatives)
                return DNDS::Math::ScalarCast<Scalar>(CachedFaceDerivative(cell, ordinal, side, derivative, mode));
            return EvaluateAtPoint(cell, point, derivative, mode);
        }
        DNDS_DEVICE_CALLABLE real Evaluate(index cell, index ordinal, int side, const std::array<real, 3> &point,
                                           int derivative, int mode) const noexcept
        {
            if (ordinal >= 0 && derivative < cachedDerivatives)
                return CachedFaceDerivative(cell, ordinal, side, derivative, mode);
            return Evaluate(cell, ordinal, side, PreparePoint(cell, point), derivative, mode);
        }
    };
}
