#pragma once

#include "CFV/Plans/FiniteVolumePlan.hpp"

namespace DNDS::CFV::Detail
{
    /// Unstructured VR construction on a shared setup controller. Existing
    /// migrated payloads and Cartesian providers keep their own preparation.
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
            DerivedDataTransfer *rebuild = nullptr; ///< Record an explicit Rebuild, never copy prior tables.
            real *seconds = nullptr;                ///< Local setup only, excluding shared agreement.
        };
        /// Already admitted metric slots in placement order. Nonmembers and
        /// domains without fresh VR leave a slot empty. Inputs stay alive
        /// until return. Published plans include complete global diagnostics.
        static std::vector<std::optional<VariationalReconstructionPlan>> Build(
            const MPIInfo &control, const std::vector<std::optional<Input>> &slots);
    };
}
