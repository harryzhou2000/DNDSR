#include "Cauchy/Config/BuildFeatures.hpp"
#include "Cauchy/Discretization/CUDA/CartesianFiniteVolumeRHSKernels.hpp"
#include "Cauchy/Discretization/CUDA/FiniteVolumeRHSKernels_Faces.hpp"
#include "Cauchy/Discretization/CUDA/FiniteVolumeACMFluxKernels_Impl.cuh"
#include "Cauchy/Discretization/CUDA/FiniteVolumeRHSKernels_Gather.cuh"
#include "Cauchy/Discretization/CUDA/FiniteVolumeRHSKernels_Validation.hpp"
#include "DNDS/Runtime/Execution/KernelArguments.hpp"

namespace DNDS::Cauchy::CUDA::Detail
{
    namespace R = Runtime;
    template <int dim>
    using Geometry = R::ArrayView<const CartesianRHSGeometry<dim>, R::AccessBoundsChecks, R::FixedRows<1>>;
    using Parameters = R::ArrayView<const RHSKernelParameters, R::AccessBoundsChecks, R::FixedRows<1>>;
    using StatusInput = R::ArrayView<const NumericalStatus, R::AccessBoundsChecks, R::FixedRows<1>>;

    template <int dim, bool Mechanical>
    __global__ void CartesianFaceRows(Geometry<dim> published, Parameters parameters, RHSKernelControls controls,
                                      RHSFields fields, RHSFaceOutputs output, RHSIndices selected)
    {
        const auto &geometry = published(0, 0);
        selected.Visit([&](auto rowAt)
                       {
            for (index row = index(blockIdx.x) * blockDim.x + threadIdx.x; row < selected.RowCount(); row += index(gridDim.x) * blockDim.x)
            {
                const index face = rowAt(row);
                index fallbacks = 0;
                NumericalStatus status;
                if constexpr (Mechanical) status = ACMFace<4>(geometry, controls, fields, output, face);
                else status = EvaluateFace<5>(geometry, parameters(0, 0), controls, fields, output, face, fallbacks);
                output.status(face, 0) = status;
                if (output.fallbackCounts.RowCount()) output.fallbackCounts(face, 0) = fallbacks;
            } });
    }
    template <int dim>
    void Faces(R::ExecutionContext context, const RHSGeometryPublication &publication, Parameters parameters,
               RHSKernelControls controls, RHSFields fields, RHSFaceOutputs output, RHSIndices selected, bool requireGhost)
    {
        const auto &geometry = publication.CartesianHostDescriptor<dim>();
        geometry.ValidateDevice(context.device);
        const index owned = geometry.stencil.jacobianOffsets.RowCount() - 1, local = geometry.LocalCells();
        const index faces = geometry.stencil.stencilFaces.RowCount(), width = controls.mechanical ? 4 : 5;
        if (!controls.mechanical)
            parameters.ValidateDevice(context.device);
        DNDS_check_throw_info((controls.mechanical ? geometry.acm.RowCount() == 1 : parameters.RowCount() == 1 && !geometry.acm.RowCount()) &&
                                  controls.components == width && controls.dimension == dim,
                              "Cartesian RHS operands differ from the active geometry");
        ValidateRHSFaceOperands(context.device, controls, fields, output, selected, owned, local, faces, requireGhost);
        ValidateRHSBasis(geometry, controls);
        R::CheckKernelArgumentBudget<Geometry<dim>, Parameters, RHSKernelControls, RHSFields, RHSFaceOutputs, RHSIndices>();
        if (!selected.RowCount())
            return;
        const unsigned blocks = unsigned(controls.gridBlocks > 0 ? controls.gridBlocks : std::min<index>((selected.RowCount() + controls.blockSize - 1) / controls.blockSize, std::max(1, publication.MultiprocessorCount()) * 8));
        const auto stream = R::CUDAStream(context);
        if (controls.mechanical)
        {
#if DNDS_CAUCHY_ENABLE_ACM
            CartesianFaceRows<dim, true><<<blocks, controls.blockSize, 0, stream>>>(publication.CartesianView<dim>(), parameters, controls, fields, output, selected);
#endif
        }
        else
        {
#if DNDS_CAUCHY_ENABLE_COMPRESSIBLE
            CartesianFaceRows<dim, false><<<blocks, controls.blockSize, 0, stream>>>(publication.CartesianView<dim>(), parameters, controls, fields, output, selected);
#endif
        }
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "Cartesian flux launch failed");
    }
    void EvaluateCartesianFluxFaces(R::ExecutionContext context, const RHSGeometryPublication &geometry, Parameters parameters,
                                    RHSKernelControls controls, RHSFields fields, RHSFaceOutputs output, RHSIndices selected, bool requireGhost)
    {
        DNDS_check_throw_info(context.device.space == R::MemorySpace::CUDA && context.device == geometry.Device(), "Cartesian RHS stream differs");
        RequireBuiltEquation(controls.mechanical, controls.dimension);
        controls.Validate();
        using P = DNDS::Math::ComputePrecision;
        DNDS_check_throw_info(!controls.frame.moving &&
                                  (!controls.mechanical || !controls.primitiveGradient) &&
                                  controls.mapping == RHSFaceMapping::Thread && !controls.doubleBuffer && !controls.hoistFaceRows &&
                                  controls.polynomialPrecision == P::FP64 && controls.dissipationPrecision == P::FP64 && controls.fluxPrecision == P::FP64,
                              "Cartesian RHS requires stationary laminar flow and FP64 thread mapping");
        if (geometry.CartesianDimension() == 2)
            Faces<2>(context, geometry, parameters, controls, fields, output, selected, requireGhost);
        else
            Faces<3>(context, geometry, parameters, controls, fields, output, selected, requireGhost);
    }
    template <int dim>
    void Gather(R::ExecutionContext context, const RHSGeometryPublication &publication, RHSInput faces, RHSInput lowFaces,
                StatusInput faceStatus, RHSOutput output, RHSOutput low, RHSStatus status, RHSIndices selected, bool produceLow)
    {
        const auto &geometry = publication.CartesianHostDescriptor<dim>();
        geometry.ValidateDevice(context.device);
        const index owned = geometry.stencil.jacobianOffsets.RowCount() - 1;
        const index count = geometry.stencil.stencilFaces.RowCount(), width = geometry.acm.RowCount() ? 4 : 5;
        R::ValidateViewDevices(context.device, faces, faceStatus, output, status, selected);
        DNDS_check_throw_info(faces.RowCount() == count && faces.Width() == width && faceStatus.RowCount() == count &&
                                  output.RowCount() == owned && output.Width() == width && status.RowCount() == owned,
                              "Cartesian residual gather shapes differ");
        if (produceLow)
        {
            R::ValidateViewDevices(context.device, lowFaces, low);
            DNDS_check_throw_info(width == 5 && lowFaces.RowCount() == count && lowFaces.Width() == width &&
                                      low.RowCount() == owned && low.Width() == width,
                                  "Cartesian low residual shapes differ");
        }
        if (!selected.RowCount())
            return;
        const unsigned blocks = unsigned(std::min<index>((selected.RowCount() + 127) / 128, std::max(1, publication.MultiprocessorCount()) * 8));
        const auto stream = R::CUDAStream(context);
        if (width == 4)
            GatherFluxCellRows<4><<<blocks, 128, 0, stream>>>(publication.CartesianView<dim>(), faces, lowFaces, faceStatus, output, low, status, selected, produceLow, 0);
        else
            GatherFluxCellRows<5><<<blocks, 128, 0, stream>>>(publication.CartesianView<dim>(), faces, lowFaces, faceStatus, output, low, status, selected, produceLow, 1);
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "Cartesian residual gather launch failed");
    }
    void GatherCartesianFluxCells(R::ExecutionContext context, const RHSGeometryPublication &geometry,
                                  RHSInput faces, RHSInput lowFaces, StatusInput faceStatus, RHSOutput output,
                                  RHSOutput low, RHSStatus status, RHSIndices selected, bool produceLow)
    {
        DNDS_check_throw_info(context.device.space == R::MemorySpace::CUDA && context.device == geometry.Device(), "Cartesian gather stream differs");
        if (geometry.CartesianDimension() == 2)
            Gather<2>(context, geometry, faces, lowFaces, faceStatus, output, low, status, selected, produceLow);
        else
            Gather<3>(context, geometry, faces, lowFaces, faceStatus, output, low, status, selected, produceLow);
    }
}
