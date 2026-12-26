#pragma once

#include "Cauchy/Discretization/BoundaryFluxIntegral.hpp"

namespace DNDS::Cauchy
{
    class Domain;
    class Simulation;
    class SpatialBatch;
    class NumericalReductions;
    struct DomainSettings;

    /// Compact reporting payload indexed by simulation domain, even for
    /// disjoint placements. Absent slots never allocate a mesh or FV field.
    struct HistorySample
    {
        bool member = false;
        bool residualAvailable = false;
        real volume = 0;
        std::vector<real> bounds; ///< local (-min,max), published (min,max)
        std::vector<BoundaryFluxIntegral> fluxes;
        std::pair<index, real> positivity{0, 1};
        std::array<real, 14> diagnostics{};
    };

    /// Reporting boundary for accepted states and nonlinear observations.
    /// Communication is explicit here. Only compact local results cross
    /// ranks. A rank outside every numerical group still enters each round.
    class HistoryBatch
    {
        struct Slot;
        static void Prepare(std::vector<Slot> &, const NumericalReductions &, SpatialBatch &);
        static std::vector<HistorySample> Measure(std::vector<Slot> &, const NumericalReductions &, SpatialBatch &, bool bounds);

    public:
        /// Called after all requested local measurements. The shape round
        /// distinguishes an absent owner from an unavailable face product.
        static void Combine(std::vector<HistorySample> &, const NumericalReductions &, bool accepted);
        static std::vector<HistorySample> Accepted(Simulation &, const std::vector<int> &forceZones,
                                                   const std::vector<std::vector<int>> &fluxZones,
                                                   bool record, bool bounds);
        static void PrepareVisualization(Simulation &);
        /// Standalone one-domain entry points use the same schedule.
        static void PrepareSingle(Domain &);
        static std::array<real, 14> Single(Domain &, const DomainSettings &, const std::vector<int> &);
    };
}
