#pragma once

#include "DNDS/Core/OptionalRef.hpp"

#include "CFV/Plans/FiniteVolumePlan.hpp"

namespace DNDS::CFV::Detail
{
    class ParentColumns;
    /// Unstructured VR construction and migration on a shared setup controller.
    /// Cartesian providers retain their bounded template preparation.
    class ReconstructionPreparation
    {
    public:
        struct Input
        {
            const FiniteVolumePlan &metrics;
            const ReconstructionSettings &settings;
            ReconstructionCapabilities capabilities;
            Diagnostics::SetupProgress progress;
            bool packRawMatricesOnHost = false;
            OptionalRef<DerivedDataTransfer> rebuild;                           ///< Transition for a rebuild or an eligible numeric import.
            OptionalRef<real> seconds = nullptr;                                ///< Local setup only, excluding shared communication.
            OptionalRef<const VariationalReconstructionPlan> migrationSource{}; ///< Supplied only for Migrate.
        };
        /// Local registration shared by the standalone redistribution adapter
        /// and the placement-wide build. Keep the payload alive through exchange.
        static std::unique_ptr<ReconstructionMigration> PrepareMigration(const Input &, ParentColumns &);
        /// Already admitted metric slots in placement order. Nonmembers and
        /// domains without unstructured VR leave a slot empty. Inputs stay alive
        /// until return. Published plans include complete global diagnostics.
        static std::vector<std::optional<VariationalReconstructionPlan>> Build(
            const MPIInfo &control, const std::vector<std::optional<Input>> &slots);
    };
}
