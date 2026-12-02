#include "DNDS/Algebra/AmgXPreconditioner.hpp"
#include "DNDS/Algebra/AmgXPreconditioner_Inverse.hpp"
#include "DNDS/Algebra/ScaledBlockInverse.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <limits>

namespace DNDS::Algebra
{
    namespace
    {
        using namespace Direct::ScaledBlock;

        /// Four independent eight-lane groups participate as one whole warp,
        /// including identity padding for the final incomplete group. Constant
        /// full-warp masks avoid lane-varying subgroup convergence machinery.
        /// Each lane owns one original matrix row in registers. The arithmetic
        /// order for accepted blocks matches AmgX's row-major Gauss-Jordan.
        template <int N>
        __global__ void GuardedGaussJordan(int rows, const int *diag, const double *values, double *output, int *record)
        {
            constexpr unsigned mask = 0xffffffffu;
            constexpr double relativePivotFloor = N * std::numeric_limits<double>::epsilon();
            // The remaining Schur complement must not grow past 1/sqrt(eps)
            // times its original row scale. This is a growth screen, not rcond.
            constexpr double growthLimit = 67108864.;
            const int lane = threadIdx.x % 8, group = threadIdx.x % 32 / 8;
            const int first = ((blockIdx.x * blockDim.x + threadIdx.x) / 32) * 4;
            for (int start = first; start < rows; start += gridDim.x * blockDim.x / 8)
            {
                const int row = start + group;
                const bool valid = row < rows;
                const size_t source = valid ? size_t(diag[row]) * N * N : 0;
                double a[N]{}, scale = 0;
                unsigned reason = 0;
#pragma unroll
                for (int j = 0; j < N; ++j)
                {
                    a[j] = lane < N ? (valid ? values[source + lane * N + j] : double(lane == j)) : 0;
                    scale = fmax(scale, fabs(a[j]));
                    reason |= unsigned(!isfinite(a[j]));
                }
                const double growthBound = scale * growthLimit;
#pragma unroll
                for (int k = 0; k < N; ++k)
                {
                    double inv = 0;
                    // Only the pivot owner checks/divides; all eight lanes
                    // receive that same reciprocal before row elimination.
                    // Group reason bits are combined before any result store.
                    if (lane == k)
                    {
                        const double pivot = a[k];
                        const bool safe = isfinite(pivot) && fabs(pivot) >= 1e-12 &&
                                          scale > 0 && fabs(pivot) > relativePivotFloor * scale;
                        reason |= unsigned(!safe) * 2u;
                        inv = 1. / (safe ? pivot : 1.);
                    }
                    inv = __shfl_sync(mask, inv, k, 8);
                    const double column = a[k];
#pragma unroll
                    for (int j = 0; j < N; ++j)
                    {
                        const double normalized = __shfl_sync(mask, a[j], k, 8) * inv;
                        if (j != k)
                        {
                            a[j] = lane == k ? normalized : a[j] - column * normalized;
                            reason |= unsigned(lane < N && lane > k && j > k && fabs(a[j]) > growthBound) * 4u;
                        }
                    }
                    a[k] = lane == k ? inv : -column * inv;
                }
#pragma unroll
                for (int j = 0; j < N; ++j)
                    reason |= unsigned(lane < N && !isfinite(a[j])) * 8u;
                reason |= __shfl_xor_sync(mask, reason, 1, 8);
                reason |= __shfl_xor_sync(mask, reason, 2, 8);
                reason |= __shfl_xor_sync(mask, reason, 4, 8);
                if (valid && !reason && lane < N)
                {
#pragma unroll
                    for (int j = 0; j < N; ++j)
                        output[(size_t(row) * N + lane) * N + j] = a[j];
                }
                if (valid && lane == 0 && reason)
                {
                    // One sentinel per exceptional block replaces an O(rows)
                    // flag array. Fast finite inverses can never equal this.
                    output[size_t(row) * N * N] = std::numeric_limits<double>::quiet_NaN();
                    atomicAdd(record, 1);
                    for (int bit = 0; bit < 4; ++bit)
                        if (reason & (1u << bit))
                            atomicAdd(record + 1 + bit, 1);
                }
            }
        }

        template <int N>
        __global__ void ReplayExceptionalRows(int rows, const int *diag, const double *values, double *output, int *record)
        {
            const auto row = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (row >= size_t(rows) || !isnan(output[row * N * N]))
                return;
            InverseDetails details;
            // A small rejected diagonal must not itself become the divisor:
            // that can turn a well-conditioned permutation-like block into
            // an ill-conditioned normalized SVD problem. This flow fallback
            // uses row maxima; the existing ACM signed-diagonal policy stays
            // selected by the default InvertBlock instantiations below.
            const auto status = InvertBlock<N, RowNormalization::MaximumMagnitude>(
                values + size_t(diag[row]) * N * N, output + row * N * N, &details);
            if (details.svd)
                atomicAdd(record + 5, 1);
            if (details.truncatedModes)
                atomicAdd(record + 6, details.truncatedModes);
            if (status != Success && atomicCAS(record + 7, -1, int(row)) == -1)
                record[8] = status;
        }

        template <int N>
        void LaunchGuarded(int rows, const int *diag, const double *values, double *output, int *record)
        {
            GuardedGaussJordan<N><<<std::min(4096, (rows + 15) / 16), 128>>>(rows, diag, values, output, record);
        }
        template <int N>
        void LaunchExceptional(int rows, const int *diag, const double *values, double *output, int *record)
        {
            ReplayExceptionalRows<N><<<(unsigned(rows) + 127) / 128, 128>>>(rows, diag, values, output, record);
        }

        template <int N>
        __global__ void InvertRows(int rows, const int *diag, const double *values, double *output, int *failed)
        {
            const auto row = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (row >= size_t(rows))
                return;
            const auto status = InvertBlock<N>(values + size_t(diag[row]) * N * N, output + row * N * N);
            if (status != Success && atomicCAS(failed, -1, int(row)) == -1)
                failed[1] = status;
        }

        // AmgX's 1x1 BlockJacobi smoother stores the uninverted scalar diagonal
        // in Dinv and divides by it (x + omega * (b - y) / d), unlike width >= 2
        // which multiplies by the inverted block.
        __global__ void CopyScalarDiagonal(int rows, const int *diag, const double *values, double *output, int *failed)
        {
            const auto row = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (row >= size_t(rows))
                return;
            const double d = values[size_t(diag[row])];
            if (!std::isfinite(d) || d == 0.0 || !std::isfinite(1.0 / d))
            {
                if (atomicCAS(failed, -1, int(row)) == -1)
                    failed[1] = !std::isfinite(d) ? NonfiniteInput : NonfiniteOutput;
                return;
            }
            output[row] = d;
        }
    }

    int ComputeGuardedAmgXBlockInverse(int rows, int width, const int *diag, const double *values, double *output,
                                       GuardedAmgXInverseStatistics *statistics)
    {
        if (statistics)
            *statistics = {};
        if (rows < 0 || width < 5 || width > 7)
            return 1;
        if (!rows)
            return 0;
        int host[9]{0, 0, 0, 0, 0, 0, 0, -1, -1};
        int *record = nullptr;
        if (cudaMalloc(&record, sizeof(host)) != cudaSuccess)
            return 1;
        int result = 1;
        if (cudaMemcpy(record, host, sizeof(host), cudaMemcpyHostToDevice) == cudaSuccess)
        {
            if (width == 5)
                LaunchGuarded<5>(rows, diag, values, output, record);
            if (width == 6)
                LaunchGuarded<6>(rows, diag, values, output, record);
            if (width == 7)
                LaunchGuarded<7>(rows, diag, values, output, record);
            if (cudaGetLastError() == cudaSuccess &&
                cudaMemcpy(host, record, sizeof(host), cudaMemcpyDeviceToHost) == cudaSuccess)
            {
                if (host[0])
                {
                    if (width == 5)
                        LaunchExceptional<5>(rows, diag, values, output, record);
                    if (width == 6)
                        LaunchExceptional<6>(rows, diag, values, output, record);
                    if (width == 7)
                        LaunchExceptional<7>(rows, diag, values, output, record);
                    if (cudaGetLastError() == cudaSuccess &&
                        cudaMemcpy(host, record, sizeof(host), cudaMemcpyDeviceToHost) == cudaSuccess)
                        result = host[7] != -1;
                    std::fprintf(stderr, "AmgX guarded inverse: width=%d rows=%d fallback=%d input=%d pivot=%d growth=%d output=%d svd=%d truncated=%d failedRow=%d status=%d\n",
                                 width, rows, host[0], host[1], host[2], host[3], host[4], host[5], host[6], host[7], host[8]);
                }
                else
                    result = 0;
            }
        }
        if (statistics)
            *statistics = {host[0], host[1], host[2], host[3], host[4], host[5], host[6], host[7], host[8]};
        return cudaFree(record) == cudaSuccess ? result : 1;
    }

    int ComputeAmgXBlockInverse(int rows, int width, const int *diag, const double *values, double *output)
    {
        const bool supportedWidth = (width >= 1 && width <= 10) || width == 19;
        if (rows <= 0 || !supportedWidth)
            return 1;
        // AmgX setup is already synchronous. Keep its numerical failure visible
        // before returning through the C ABI, including during coarse resetup.
        int *failed = nullptr;
        if (cudaMalloc(&failed, 2 * sizeof(int)) != cudaSuccess)
            return 1;
        int status = 1;
        if (cudaMemset(failed, -1, 2 * sizeof(int)) == cudaSuccess)
        {
            const unsigned blocks = 1 + (unsigned(rows) - 1) / 128;
            switch (width)
            {
            case 1:
                CopyScalarDiagonal<<<blocks, 128>>>(rows, diag, values, output, failed);
                break;
            case 2:
                InvertRows<2><<<blocks, 128>>>(rows, diag, values, output, failed);
                break;
            case 3:
                InvertRows<3><<<blocks, 128>>>(rows, diag, values, output, failed);
                break;
            case 4:
                InvertRows<4><<<blocks, 128>>>(rows, diag, values, output, failed);
                break;
            case 5:
                InvertRows<5><<<blocks, 128>>>(rows, diag, values, output, failed);
                break;
            case 6:
                InvertRows<6><<<blocks, 128>>>(rows, diag, values, output, failed);
                break;
            case 7:
                InvertRows<7><<<blocks, 128>>>(rows, diag, values, output, failed);
                break;
            case 8:
                InvertRows<8><<<blocks, 128>>>(rows, diag, values, output, failed);
                break;
            case 9:
                InvertRows<9><<<blocks, 128>>>(rows, diag, values, output, failed);
                break;
            case 10:
                InvertRows<10><<<blocks, 128>>>(rows, diag, values, output, failed);
                break;
            case 19:
                InvertRows<19><<<blocks, 128>>>(rows, diag, values, output, failed);
                break;
            }
            int failure[2];
            if (cudaGetLastError() == cudaSuccess &&
                cudaMemcpy(failure, failed, sizeof(failure), cudaMemcpyDeviceToHost) == cudaSuccess)
            {
                status = failure[0] != -1;
                if (status)
                {
                    const char *reason = failure[1] == NonfiniteInput     ? "nonfinite block input"
                                         : failure[1] == SVDNoConvergence ? "SVD did not converge"
                                                                          : "nonfinite inverse";
                    std::fprintf(stderr, "AmgX ACM inverse failed on row %d of %d (width %d): %s\n",
                                 failure[0], rows, width, reason);
                    int block;
                    double entries[19 * 19];
                    const size_t entryCount = size_t(width) * size_t(width);
                    if (cudaMemcpy(&block, diag + failure[0], sizeof(block), cudaMemcpyDeviceToHost) == cudaSuccess &&
                        cudaMemcpy(entries, values + size_t(block) * entryCount, entryCount * sizeof(double),
                                   cudaMemcpyDeviceToHost) == cudaSuccess)
                    {
                        std::fprintf(stderr, "AmgX diagonal block row-major:");
                        for (size_t i = 0; i < entryCount; ++i)
                            std::fprintf(stderr, " %.17g", entries[i]);
                        std::fputc('\n', stderr);
                    }
                }
            }
        }
        return cudaFree(failed) == cudaSuccess ? status : 1;
    }
}
