#include "DNDS/Runtime/Execution/CUDAStream.hpp"
#include "Cauchy/Discretization/CUDA/FiniteVolumeReconstructionKernels.hpp"
#include "DNDS/Runtime/Execution/KernelArguments.hpp"
#include <cuda_runtime.h>
#include "CFV/Math/GradientEvaluation.hpp"

namespace DNDS::Cauchy::CUDA
{
    namespace R = Runtime;
    namespace
    {
        template <class T, class U>
        __global__ void ConvertRows(R::ArrayView<const T> source, R::ArrayView<U> output)
        {
            for (index i = index(blockIdx.x) * blockDim.x + threadIdx.x; i < output.rows * output.width; i += index(gridDim.x) * blockDim.x)
                output(i / output.width, i % output.width) = U(source(i / output.width, i % output.width));
        }
        template <class T, class U>
        void LaunchConvert(R::ExecutionContext ctx, R::ArrayView<const T> source, R::ArrayView<U> output)
        {
            R::ValidateViewDevices(ctx.device, source, output);
            DNDS_check_throw_info(source.rows == output.rows && source.width == output.width, "modal interchange shape mismatch");
            if (output.rows)
                ConvertRows<<<unsigned(std::min<index>(512, output.rows)), 128, 0, R::CUDAStream(ctx)>>>(source, output);
            DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "modal interchange launch failed");
        }
        __global__ void CheckRange(R::ArrayView<const real> source, R::ArrayView<int> invalid)
        {
            for (index i = index(blockIdx.x) * blockDim.x + threadIdx.x; i < source.rows * source.width; i += index(gridDim.x) * blockDim.x)
                if (!isfinite(float(source(i / source.width, i % source.width))))
                    atomicExch(&invalid(0, 0), 1);
        }
    }
    void CheckModalRange(R::ExecutionContext ctx, R::ArrayView<const real> source, R::ArrayView<int> invalid)
    {
        R::ValidateViewDevices(ctx.device, source, invalid);
        DNDS_check_throw_info(invalid.rows == 1 && invalid.width == 1, "invalid modal range status");
        const auto stream = R::CUDAStream(ctx);
        DNDS_check_throw_info(cudaMemsetAsync(invalid.data, 0, sizeof(int), stream) == cudaSuccess, "modal status initialization failed");
        if (source.rows)
            CheckRange<<<unsigned(std::min<index>(512, source.rows)), 128, 0, stream>>>(source, invalid);
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "modal range check failed");
    }
    void ConvertModal(R::ExecutionContext ctx, R::ArrayView<const float> source, R::ArrayView<real> output)
    {
        LaunchConvert(ctx, source, output);
    }
    void ConvertModal(R::ExecutionContext ctx, R::ArrayView<const real> source, R::ArrayView<float> output)
    {
        LaunchConvert(ctx, source, output);
    }
    using ScaleRows = R::ArrayView<const real, R::AccessBoundsChecks, R::FixedRows<1>>;
    static __global__ void SetLinear(ScaleRows scales, R::ArrayView<const real> gradient, R::ArrayView<float> output,
                                     int dimension, index modes, index first, index count)
    {
        const CFV::Detail::GradientCellGeometry cells{scales.data, scales.offsets, scales.rows, scales.width, scales.stride,
                                                      scales.sizes, scales.kind, scales.device};
        for (index i = index(blockIdx.x) * blockDim.x + threadIdx.x; i < output.rows; i += index(gridDim.x) * blockDim.x)
            CFV::Math::ConvertGradientRow(cells, gradient, output, i, 0, dimension, modes, true, first, count);
    }
    void SetPackedLinear(R::ExecutionContext context, ScaleRows scales, R::ArrayView<const real> gradient, R::ArrayView<float> output,
                         int dimension, index modes, index first, index count)
    {
        R::ValidateViewDevices(context.device, scales, gradient, output);
        DNDS_check_throw_info(scales.rows >= output.rows && gradient.rows == output.rows && first >= 0 && count > 0 &&
                                  (first + count) * dimension <= gradient.width && (first + count) * modes <= output.width,
                              "invalid packed RANS overlay");
        if (output.rows)
            SetLinear<<<unsigned(std::min<index>(256, (output.rows + 127) / 128)), 128, 0, R::CUDAStream(context)>>>(
                scales, gradient, output, dimension, modes, first, count);
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "packed VR overlay launch failed");
    }
    namespace
    {
        using NormInput = R::ArrayView<const real, R::AccessBoundsChecks, R::UniformTableRows>;
        using NormOutput = R::ArrayView<real, R::AccessBoundsChecks, R::FixedRows<2>>;
        template <bool Partial, class Cells, class Next>
        __global__ void UpdateNorm(Cells cells, Next current, Next next, NormOutput partial, NormOutput result)
        {
            __shared__ real differences[128], values[128];
            real difference = 0, value = 0;
            const index rows = Partial ? next.RowCount() : partial.RowCount();
            for (index iRow = index(blockIdx.x) * blockDim.x + threadIdx.x; iRow < rows; iRow += index(gridDim.x) * blockDim.x)
            {
                if constexpr (Partial)
                {
                    if (!cells.IsActive(iRow))
                        continue;
                    for (index j = 0; j < next.Width(); ++j)
                    {
                        const real b = next(iRow, j), delta = b - current(iRow, j);
                        difference += delta * delta;
                        value += b * b;
                    }
                }
                else
                    difference += partial(iRow, 0), value += partial(iRow, 1);
            }
            differences[threadIdx.x] = difference;
            values[threadIdx.x] = value;
            __syncthreads();
            for (int stride = 64; stride; stride /= 2)
            {
                if (threadIdx.x < stride)
                {
                    differences[threadIdx.x] += differences[threadIdx.x + stride];
                    values[threadIdx.x] += values[threadIdx.x + stride];
                }
                __syncthreads();
            }
            if (threadIdx.x == 0)
            {
                const auto output = Partial ? partial : result;
                output(blockIdx.x, 0) = differences[0];
                output(blockIdx.x, 1) = values[0];
            }
        }
    }
    template <class Cells, class Scalar>
    void ReconstructionUpdateNorm(R::ExecutionContext context, Cells cells, R::ArrayView<const Scalar, R::AccessBoundsChecks, R::UniformTableRows> current, R::ArrayView<const Scalar, R::AccessBoundsChecks, R::UniformTableRows> next,
                                  NormOutput partial, NormOutput result)
    {
        R::ValidateViewDevices(context.device, cells, current, next, partial, result);
        DNDS_check_throw_info(cells.NumCell() == current.RowCount(), "reconstruction norm activity extent differs");
        const index blocks = std::max<index>(1, std::min<index>(256, (next.RowCount() + 127) / 128));
        DNDS_check_throw_info(context.device.space == R::MemorySpace::CUDA && current.RowCount() == next.RowCount() &&
                                  current.Width() == next.Width() && partial.RowCount() == blocks && result.RowCount() == 1,
                              "reconstruction norm shape or backend differs");
        R::CheckKernelArgumentBudget<Cells, decltype(current), decltype(next), NormOutput, NormOutput>();
        const auto stream = ::DNDS::Runtime::CUDAStream(context);
        UpdateNorm<true><<<unsigned(blocks), 128, 0, stream>>>(cells, current, next, partial, result);
        UpdateNorm<false><<<1, 128, 0, stream>>>(cells, current, next, partial, result);
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "reconstruction norm reduction launch failed");
    }
    void ReconstructionUpdateNorm(R::ExecutionContext context, NormInput current, NormInput next, NormOutput partial, NormOutput result)
    {
        ReconstructionUpdateNorm(context, CellKernelDetail::SelectedRows{{}, current.RowCount()}, current, next, partial, result);
    }
    template void ReconstructionUpdateNorm(R::ExecutionContext, CFV::StoredFiniteVolumeCellView, R::ArrayView<const float, R::AccessBoundsChecks, R::UniformTableRows>,
                                           R::ArrayView<const float, R::AccessBoundsChecks, R::UniformTableRows>, NormOutput, NormOutput);
#define DNDS_INSTANTIATE_NORM(Cells) \
    template void ReconstructionUpdateNorm(R::ExecutionContext, Cells, NormInput, NormInput, NormOutput, NormOutput);
    DNDS_INSTANTIATE_NORM(CellKernelDetail::SelectedRows)
    DNDS_INSTANTIATE_NORM(CFV::StoredFiniteVolumeCellView)
    DNDS_INSTANTIATE_NORM(CFV::CartesianFiniteVolumeCellView<2>)
    DNDS_INSTANTIATE_NORM(CFV::CartesianFiniteVolumeCellView<3>)
#undef DNDS_INSTANTIATE_NORM
}
