#pragma once
#include "Cauchy/Discretization/ImmersedColumns.hpp"
namespace DNDS::Cauchy::CUDA
{
    template <class T>
    using ColumnInput = Runtime::ArrayView<const T, Runtime::AccessBoundsChecks, Runtime::FixedRows<1, 1>>;
    template <class T>
    using ColumnTable = Runtime::ArrayView<T, Runtime::AccessBoundsChecks, Runtime::UniformTableRows>;
    void EvaluateImmersedColumns(Runtime::ExecutionContext, PerfectGas, ColumnInput<ImmersedColumn>,
                                 ColumnInput<WallModel::PointRow>, ColumnInput<ImmersedFaceColumns>,
                                 ColumnTable<const real>, ColumnTable<real>, ColumnTable<real>);
}
