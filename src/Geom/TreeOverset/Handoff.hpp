#pragma once

#include "DistanceStack.hpp"
#include "SpatialOverlay.hpp"
#include <functional>
#include <optional>

namespace DNDS::Geom::TreeOverset
{
    enum class CompetitionMode : uint8_t
    {
        Disabled,
        Observe,
        Suppress
    };

    /// Both enabled modes check new FG activations against the old published
    /// BG. Only Suppress changes which optional overlap holes may be published.
    struct HandoffSettings
    {
        CompetitionMode mode = CompetitionMode::Disabled;
        /// Physical pair error at the NEXT selection, including categorical
        /// decisions. If absent, protect every reachable foreign candidate.
        /// A supplied estimate only gives a conditional no-deferral guarantee.
        std::optional<real> nextGapError;
        /// Optional additional strict interior sites in material coordinates.
        /// Called on owned gains only. Must be deterministic and noncollective.
        std::function<std::vector<ElementsGeometry::GeometryPoint>(const MaterialCell &)> additionalSites;

        bool Enabled() const { return mode != CompetitionMode::Disabled; }
        void Validate() const;
    };

    struct HandoffCounters
    {
        uint64_t atRiskBackground = 0, missingBounds = 0, suppressedBackground = 0;
        uint64_t proposedForeground = 0, deferredForeground = 0;
        uint64_t gainSites = 0, unsupportedSites = 0, remoteLeaves = 0;
    };

    enum class CompetitionRisk : uint8_t
    {
        None,
        Near,
        Unknown
    };

    /// The moderator stack includes all swept FG guards, even inactive ones.
    /// Numerical bounds assume distances to the represented closed solids,
    /// with certified FG errors. No sign is inferred from an exterior tag.
    template <int dim>
    CompetitionRisk AssessCompetition(const std::vector<BodyDistanceStack<dim>> &stack,
                                      const ElementsGeometry::QueryBox &box, uint32_t witness,
                                      const std::vector<real> &displacement, std::optional<real> nextGapError);

    /// Optional history in the two overlays' owned row orders. The gain
    /// filter joins by (body, persistent ID) even after repartition.
    struct ForegroundDeferralHistory
    {
        const std::vector<size_t> &previous;
        std::vector<size_t> &repeated;
    };

    /// Native owned rows, with all peers in coupling rank order. Absent
    /// domains still participate and have zero rows on the absent rank.
    struct ForegroundTransition
    {
        Runtime::RowTransferPlan route;
        std::vector<index> gained; // candidate rows
        std::vector<index> lost;   // source rows
    };

    namespace HandoffDetail
    {
        /// Verify global identity once before the first successor. A native
        /// recut is a permutation of these same owned rows.
        void ValidateIdentities(const std::shared_ptr<Runtime::CommunicationContext> &context,
                                const std::vector<MaterialCell> &owned);

        /// The manager appends each body's native rows in snapshot order.
        /// An empty migration denotes unchanged foreground order on all ranks.
        std::vector<ForegroundTransition> Transitions(
            const std::shared_ptr<Runtime::CommunicationContext> &context, size_t bodies,
            const std::vector<MaterialCell> &from, const Runtime::Array<uint8_t>::ReadLease &before,
            const std::vector<MaterialCell> &to, const Runtime::Array<uint8_t>::ReadLease &after,
            const std::vector<Runtime::RowTransferPlan> &migration);
    }

    /// Exact node mean, plus halfway points from the mean to each vertex
    /// for simplices. Additional user sites are validated before posing.
    std::vector<ElementsGeometry::GeometryPoint> GainSites(const MaterialCell &cell, const HandoffSettings &settings);

    /// Current poses must be the previous interval's endpoint, with the
    /// same material IDs, root and physical solids. Call after repaired B
    /// has excluded foreign walls. Strict interior sites are fluid under
    /// the wall-fitted input contract. Returns deferred next.Owned() rows.
    /// Leave migration empty for standalone overlays. Manager routes use
    /// coupling peers and native row order within each overlay body.
    template <int dim>
    std::vector<size_t> FilterForegroundGains(const SpatialOverlay<dim> &previous, const Runtime::Array<uint8_t> &previousFG,
                                              const Runtime::Array<uint8_t> &previousBG, const SpatialOverlay<dim> &next,
                                              Runtime::Array<uint8_t> &proposed, const HandoffSettings &settings, HandoffCounters &counters,
                                              std::optional<ForegroundDeferralHistory> history = {},
                                              const std::vector<Runtime::RowTransferPlan> &migration = {});
}
