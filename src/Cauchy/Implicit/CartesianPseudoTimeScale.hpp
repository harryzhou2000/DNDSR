#pragma once

#include "CFV/Plans/FiniteVolumePlan.hpp"
#include <functional>

namespace DNDS::Cauchy
{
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
