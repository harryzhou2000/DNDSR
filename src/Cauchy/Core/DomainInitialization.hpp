#pragma once

#include "Cauchy/Core/Domain.hpp"
#include "Cauchy/Core/DomainPlacement.hpp"

namespace DNDS::Cauchy
{
    struct DomainSetupTimings;
    /// Controller for the boundary between construction and numerical use.
    /// Only local groups construct domains. All control ranks finish the
    /// same initial-state admission, including ranks without a domain.
    class DomainInitialization final
    {
        struct Input
        {
            size_t slot;
            Domain &domain;
            Diagnostics::SetupProgress progress;
            real *seconds;
        };
        static void BindImmersed(Domain &);
        static bool BindStatistics(const MPIInfo &, const std::vector<Input> &);
        friend class Domain;
        static void ResetStatistics(Domain &);
        static DomainCoupledStageOperator BuildMiddle(Domain &, EquationDofs &, const DomainSettings &);
        static void BindSpatial(const MPIInfo &, const std::vector<Input> &, size_t);
        static void BindImplicit(const std::shared_ptr<Runtime::CommunicationContext> &, RankExecution &,
                                 const std::vector<Input> &, size_t,
                                 const std::vector<std::optional<DomainSettings>> *migration = nullptr);
        static void Complete(const std::shared_ptr<Runtime::CommunicationContext> &, RankExecution &,
                             const std::vector<Input> &, const std::vector<index> &membership, bool gauges, bool nccl);

    public:
        /// The moving IBM provider is the only stage-dependent geometry.
        /// Fixed-support stages validate the identity prepared at setup.
        static void BindStage(Domain &);
        /// Private to a setup or detached restart transaction. Publish this
        /// bundle together with the prepared time stepper.
        static std::optional<DomainCoupledStageOperator> PrepareMiddle(Domain &, EquationTimeStepper &, const DomainSettings &);
        static void Standalone(Domain &, const Diagnostics::SetupProgress &);
        /// Migrate a set of detached, already placed domain candidates.
        /// All control ranks participate, including ranks with no candidates.
        static void Migrate(const std::shared_ptr<Runtime::CommunicationContext> &control, RankExecution &rank,
                            const std::vector<std::unique_ptr<Domain>> &sources,
                            std::vector<std::unique_ptr<Domain>> &candidates,
                            const std::vector<CFV::DerivedDataTransfer *> &transfers,
                            const InterfaceCoupling *oldInterfaces, InterfaceCoupling *newInterfaces);
        /// Joint initial and replacement construction. Resolve physical
        /// inputs on each rank before admitting any mesh provider. Keep all
        /// candidates private until initial means and bindings are accepted.
        static std::vector<std::unique_ptr<Domain>> Build(
            const SimulationConfig &, const DomainPlacement &, const std::shared_ptr<RankExecution> &,
            std::vector<std::optional<PreparedDomainGeometry>> sources,
            const std::vector<std::optional<Diagnostics::SetupProgress>> &progress = {},
            std::vector<DomainSetupTimings> *timings = nullptr);
    };
}
