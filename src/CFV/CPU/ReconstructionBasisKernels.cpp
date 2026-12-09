#include "CFV/CPU/ReconstructionBasisKernels.hpp"
#include "CFV/Math/PeriodicFrame.hpp"

namespace DNDS::CFV::CPU
{
    template <int dim>
    Math::ReconstructionBasisView EvaluateFaceBasis(
        const CartesianPointBasisView<dim> &basis, const CartesianFiniteVolumeView<dim> &geometry,
        index face, int side, index point, int derivativeOrder, Math::SmallMatrix &scratch)
    {
        DNDS_assert(face >= 0 && face < basis.mesh.localFaces && (side == 0 || side == 1) &&
                    derivativeOrder >= 0 && derivativeOrder <= 3);
        DNDS_assert(point < 0 || (point >= geometry.FaceQuadratureBegin(face) && point < geometry.FaceQuadratureEnd(face)));
        const index cell = basis.mesh.FaceCells(face)[side];
        DNDS_assert(cell != UnInitIndex && basis.IsActive(cell));
        const auto &polynomial = basis.parameters(0, 0).basis;
        const int rows = derivativeOrder == 0 ? 1 : Math::PolynomialSize(dim, std::min(derivativeOrder, polynomial.degree));
        if (point >= 0 && rows <= basis.cachedDerivatives && !basis.axisymmetric)
        {
            const auto reference = basis.referenceFaceBasis[basis.CachedFaceRow(cell, point, side)];
            if (rows == 1 && reference.ElementStride() == 1)
                return {reference.data(), 1, basis.modes, basis.cachedDerivatives};
            const real inverseScale = 2 / basis.mesh.CellSide(cell);
            scratch.resize(rows, basis.modes);
            for (int derivative = 0; derivative < rows; ++derivative)
            {
                const auto &powers = polynomial.orders[derivative];
                const int order = powers[0] + powers[1] + powers[2];
                for (int mode = 0; mode < basis.modes; ++mode)
                {
                    real value = reference[mode * basis.cachedDerivatives + derivative];
                    for (int power = 0; power < order; ++power)
                        value *= inverseScale;
                    scratch(derivative, mode) = value;
                }
            }
            return {scratch.data(), rows, basis.modes, rows};
        }
        Math::TaylorPointEvaluation prepared;
        if (point < 0 || rows > basis.cachedDerivatives)
        {
            const auto position = geometry.Periodic().FacePoint(face, side,
                                                                point < 0 ? geometry.GetFaceCent(face) : geometry.GetFacePoint(point));
            prepared = basis.PreparePoint(cell, {position[0], position[1], position[2]});
        }
        scratch.resize(rows, basis.modes);
        for (int mode = 0; mode < basis.modes; ++mode)
            for (int derivative = 0; derivative < rows; ++derivative)
                scratch(derivative, mode) = point < 0 ? basis.EvaluateAtPoint(cell, prepared, derivative, mode)
                                                      : basis.Evaluate(cell, point, side, prepared, derivative, mode);
        return {scratch.data(), rows, basis.modes, rows};
    }
    template Math::ReconstructionBasisView EvaluateFaceBasis(const CartesianPointBasisView<2> &, const CartesianFiniteVolumeView<2> &,
                                                             index, int, index, int, Math::SmallMatrix &);
    template Math::ReconstructionBasisView EvaluateFaceBasis(const CartesianPointBasisView<3> &, const CartesianFiniteVolumeView<3> &,
                                                             index, int, index, int, Math::SmallMatrix &);

    Math::ReconstructionBasisView EvaluateFaceBasis(
        const ReconstructionBasisEvaluationView &input,
        index face, int side, index point, int derivativeOrder,
        Math::SmallMatrix &scratch)
    {
        const Math::TaylorBasis polynomial(input.dimension, input.degree);
        const int rows = polynomial.DerivativeNumber(derivativeOrder);
        if (point >= 0 && input.cached.data && rows <= input.cachedDerivatives)
            return {input.cached[2 * point + side].data(), rows,
                    input.modes, input.cachedDerivatives};
        const index cell = input.mesh.FaceCells(face)[side];
        const auto position = Detail::FacePointInCell(
            input.mesh, face, side, point < 0 ? input.geometry.GetFaceCent(face) : input.geometry.GetFacePoint(point));
        const auto center = input.geometry.GetCellCent(cell);
        const auto prepared = Math::TaylorPointEvaluation::FromPoint(
            {position[0], position[1], position[2]}, {center[0], center[1], center[2]},
            input.geometry.GetCellScale(cell));
        const auto parameters = polynomial.KernelParameters();
        scratch.resize(rows, input.modes);
        for (int mode = 0; mode < input.modes; ++mode)
            for (int derivative = 0; derivative < rows; ++derivative)
            {
                if (point >= 0 && input.cached.data && derivative < input.cachedDerivatives)
                    scratch(derivative, mode) = input.cached(2 * point + side, mode * input.cachedDerivatives + derivative);
                else
                    scratch(derivative, mode) = parameters.ReconstructionDerivative(derivative, mode, prepared, input.moments, cell);
            }
        return {scratch.data(), int(scratch.rows()), input.modes,
                int(scratch.rows())};
    }
}
