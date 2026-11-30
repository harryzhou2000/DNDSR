#include "CFV/Detail/LimitedVRKernels.hpp"
#include "CFV/Math/LimitedVRStencil.hpp"
#include "DNDS/Core/OMP.hpp"

namespace DNDS::CFV::Detail
{
    void BuildLimitedVRSeeds(LimitedVRStencilView stencil, Runtime::RowSelection selection, LVRField scalars, LVRField gates,
                             LVRInput previous, LVROutput output, LimitedVRKernelParameters settings)
    {
        Runtime::ValidateViewDevices(Runtime::Device::Host(), stencil, selection, scalars, gates, previous, output);
        OMP::ForRows(0, selection.RowCount(), [&](index iWork) noexcept
                     { Math::BuildLimitedVRSeedCell(stencil, scalars, gates, previous, output, settings, selection.RowAt(iWork)); });
    }
    void LimitedVRMaximum(LimitedVRStencilView stencil, Runtime::RowSelection selection, LVRField input, LVROutput output,
                          std::array<bool, 4> active, bool excludeBoundary, bool saturatedOnly, std::array<real, 4> caps, LVRInput base, unsigned mergeMask)
    {
        Runtime::ValidateViewDevices(Runtime::Device::Host(), stencil, selection, input, output, base);
        OMP::ForRows(0, selection.RowCount(), [&](index iWork) noexcept
                     { Math::LimitedVRMaximumCell(stencil, input, output, selection.RowAt(iWork), active, excludeBoundary, saturatedOnly, caps, base, mergeMask); });
    }
    void PublishLimitedVRMaximum(LimitedVRStencilView stencil, Runtime::RowSelection selection,
                                 LVRField input, std::array<bool, 4> active,
                                 bool excludeBoundary, bool saturatedOnly, std::array<real, 4> caps,
                                 LVRInput base, unsigned mergeMask, LVRHistory history,
                                 LVRPenalty penalty, LimitedVRTemporalUpdate update)
    {
        Runtime::ValidateViewDevices(Runtime::Device::Host(), stencil, selection, input, base, history, penalty);
        OMP::ForRows(0, selection.RowCount(), [&](index iWork) noexcept
                     {
                         const index cell = selection.RowAt(iWork);
                         penalty(cell, 0) = Math::PublishLimitedVRMaximumCell(stencil, input, history, cell, active,
                             excludeBoundary, saturatedOnly, caps, base, mergeMask, update); });
    }
}
