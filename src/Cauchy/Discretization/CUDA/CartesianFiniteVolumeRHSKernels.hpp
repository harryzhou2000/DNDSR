#pragma once

#include "Cauchy/Discretization/CUDA/FiniteVolumeRHSKernels.hpp"

namespace DNDS::Cauchy::CUDA::Detail
{
    void EvaluateCartesianFluxFaces(Runtime::ExecutionContext, const RHSGeometryPublication &,
                                    Runtime::ArrayView<const RHSKernelParameters, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>>,
                                    RHSKernelControls, RHSFields, RHSFaceOutputs, RHSIndices, bool);
    void GatherCartesianFluxCells(Runtime::ExecutionContext, const RHSGeometryPublication &,
                                  RHSInput, RHSInput, Runtime::ArrayView<const NumericalStatus, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>>,
                                  RHSOutput, RHSOutput, RHSStatus, RHSIndices, bool);
}
