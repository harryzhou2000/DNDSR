#include "ImmersedColumns.hpp"
#include "Cauchy/Discretization/ImmersedColumnKernels.hpp"
#include "DNDS/Runtime/Execution/CUDAStream.hpp"
#include "DNDS/Runtime/Execution/KernelArguments.hpp"

namespace DNDS::Cauchy::CUDA
{
    namespace
    {
        constexpr int Threads = 128;
        unsigned Blocks(index n) { return unsigned(std::min<index>(65535, (n + Threads - 1) / Threads)); }
        __global__ void Match(PerfectGas gas, ColumnInput<ImmersedColumn> columns, ColumnInput<WallModel::PointRow> points,
                              ColumnTable<const real> means, ColumnTable<real> matches)
        {
            for (index i = index(blockIdx.x) * blockDim.x + threadIdx.x; i < columns.RowCount(); i += index(blockDim.x) * gridDim.x)
                SelectImmersedStation<Threads>(gas, columns(i, 0), points, means, matches);
        }
        __global__ void SumColumns(ColumnInput<ImmersedFaceColumns> faces, ColumnInput<ImmersedColumn> columns,
                                   ColumnTable<real> matches, ColumnTable<real> traces)
        {
            for (index i = index(blockIdx.x) * blockDim.x + threadIdx.x; i < faces.RowCount(); i += index(blockDim.x) * gridDim.x)
                SumImmersedFlux(faces(i, 0), columns, matches, traces);
        }
    }
    void EvaluateImmersedColumns(Runtime::ExecutionContext context, PerfectGas gas, ColumnInput<ImmersedColumn> columns,
                                 ColumnInput<WallModel::PointRow> points, ColumnInput<ImmersedFaceColumns> faces,
                                 ColumnTable<const real> means, ColumnTable<real> matches, ColumnTable<real> traces)
    {
        Runtime::ValidateViewDevices(context.device, columns, points, faces, means, matches, traces);
        DNDS_check_throw_info(matches.Width() == 6 && matches.stride == 6 && traces.Width() == ShiftedWall::Width &&
                                  (!columns.RowCount() || means.Width() == 5),
                              "invalid immersed wall model operands");
        const auto stream = Runtime::CUDAStream(context);
        if (matches.RowCount())
            DNDS_check_throw_info(cudaMemsetAsync(matches.data, 0, matches.RowCount() * 6 * sizeof(real), stream) == cudaSuccess,
                                  "immersed wall station reset failed");
        Runtime::CheckKernelArgumentBudget<PerfectGas, decltype(columns), decltype(points), decltype(means), decltype(matches)>();
        if (columns.RowCount())
            Match<<<Blocks(columns.RowCount()), Threads, 0, stream>>>(gas, columns, points, means, matches);
        Runtime::CheckKernelArgumentBudget<decltype(faces), decltype(columns), decltype(matches), decltype(traces)>();
        if (faces.RowCount())
            SumColumns<<<Blocks(faces.RowCount()), Threads, 0, stream>>>(faces, columns, matches, traces);
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "immersed wall column launch failed");
    }
}
