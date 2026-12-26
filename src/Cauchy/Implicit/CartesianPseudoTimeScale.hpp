#pragma once

#include "CFV/Plans/FiniteVolumePlan.hpp"
#include <functional>
#include <optional>

namespace DNDS::Cauchy
{
    class FiniteVolume;
    /// Setup controller for an implicit numerical level. Only a Cartesian
    /// level with a positive pass count needs a separate field.
    std::optional<Runtime::Array<real>> PreparePseudoTimeScale(const FiniteVolume &, Runtime::ExecutionContext);
    /// Static-geometry setup of the ordinary Euler pseudo-time min filter.
    /// Storage is a solver auxiliary, independent of reconstruction coordinates.
    /// Matching collectives use only the existing cell halo; holes are identity
    /// rows and are excluded from fluid-neighbor averages. Domain solvers
    /// provide their configured halo binder, including lazy DITR stages.
    /// A standalone metrics plan uses its own default transport.
    Runtime::Array<real> BuildCartesianPseudoTimeScale(
        const CFV::FiniteVolumePlan &geometry, Runtime::ExecutionContext context,
        const std::function<Runtime::TransferBinding(CFV::FVField &)> &bindHalo = {});
}
