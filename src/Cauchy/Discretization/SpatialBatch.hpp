#pragma once

#include "Cauchy/Discretization/FiniteVolume.hpp"

namespace DNDS::Cauchy
{
    /// Borrowed numerical operands for a single stage slot. The caller pins the
    /// domain, state and scratch through publication. No operation is launched
    /// by constructing a request. An absent domain contributes no request.
    struct SpatialInput
    {
        const FiniteVolume &plan;
        EquationDofs &state;
        FiniteVolume::ReconstructionState &reconstruction;
        FiniteVolume::Workspace &work;
        real time;
    };

    /// Controller for one independent spatial phase. The maximum sweep count
    /// and limiter order come from the common configuration, including domains
    /// absent from this rank. Only a domain's own criteria advance its rows.
    /// Standalone FV calls enter with one request and the same scheduler.
    class SpatialBatch
    {
        friend class FiniteVolume;
        struct Request
        {
            SpatialInput input;
            OptionalRef<EquationDofs> residual{};
            OptionalRef<AuxiliaryValues> auxiliary{};
            OptionalRef<const QueuedEvaluationDependency> dependency{};
            OptionalRef<Runtime::Array<real>> sourceDerivative{};
            std::function<void()> submitResidualConsumer{};
            OptionalRef<SpatialPublication> publication{};
            bool seedSweep = false;
            FiniteVolume::SpatialPurpose purpose = FiniteVolume::SpatialPurpose::Solver;
        };
        static void Run(const Runtime::CommunicationContext &control, Runtime::EagerEngine &engine,
                        const Runtime::ExecutionStream &compute, const Runtime::ExecutionStream &communication,
                        const std::vector<Request> &requests, int sweepCount, int limiterOrder, bool samplingOnly);

    public:
        /// Sampling refreshes the means and finalized coefficients without
        /// changing the stored reconstruction. Reconstruction uses the previous
        /// packet and publishes new coefficients before interface sampling.
        static void PrepareDonors(const Runtime::CommunicationContext &control, RankExecution &rank,
                                  const std::vector<SpatialInput> &inputs, const SimulationConfig &config, bool reconstruct);
    };
}
