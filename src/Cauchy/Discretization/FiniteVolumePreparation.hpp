#pragma once

#include "Cauchy/Discretization/FiniteVolume.hpp"
#include "Cauchy/Geometry/PreparedDomainGeometry.hpp"

namespace DNDS::Cauchy
{
    /// Internal controller for unpublished spatial plans. Slots are ordered
    /// as in DomainPlacement, including omissions on nonmember ranks. The
    /// equation and optional transfer sources live through Build.
    class FiniteVolumePreparation
    {
    public:
        struct Input
        {
            PreparedDomainGeometry geometry;
            DomainSettings settings;
            const EquationSystem &equation;
            Diagnostics::SetupProgress progress;
            std::shared_ptr<Runtime::CommunicationWorker> worker;
            std::optional<CFV::FiniteVolumePlan> preparedMetrics{};
            std::optional<CFV::VariationalReconstructionPlan> preparedReconstruction{};
            const FiniteVolume *source = nullptr;
            CFV::DerivedDataTransfer *transfer = nullptr;
            real *seconds = nullptr; ///< Owner's setup time, excluding shared agreement.
        };
        static std::vector<std::optional<FiniteVolume>> Build(
            const MPIInfo &control, std::vector<std::optional<Input>> inputs);

        /// Only the local zone IDs and physical condition table are
        /// needed. A settled mask may remove a complete configured zone.
        struct BoundaryUsage
        {
            const BoundarySystem &conditions;
            const std::vector<int> &local;
            bool masked;
        };
        /// One sparse union for all slots, retaining the original slot
        /// indices on nonmembers. Returns the pressure-anchor predicate.
        static std::vector<uint8_t> AdmitBoundaries(
            const MPIInfo &control, const std::vector<std::optional<BoundaryUsage>> &inputs);

    private:
        struct Candidate;
    };
}
