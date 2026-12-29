#pragma once

#include "Assembly.hpp"
#include "PartitionPolicy.hpp"
#include <functional>

namespace DNDS::Geom::TreeOverset
{
    struct PartitionCounters
    {
        DyadicTree::TreeQueryCounters anchors;
        bool candidateBuilt = false;
        real candidateSeconds = 0, measurementSeconds = 0;
        Setup::ExchangeCounters anchorWeights;
        uint64_t anchorCodeSentBytes = 0, anchorCodeReceivedBytes = 0;
        uint64_t localMaterialRows = 0, localLeafRows = 0, localIncidenceRows = 0;
    };

    /// Unified positive BG/FG bundles along the existing BG curve.
    /// Node-average anchors control ownership only; all geometry uses the complete
    /// overlay. Rho counts actual FG incidences, including inactive FG.
    template <int dim>
    class UnifiedPartition
    {
        struct State
        {
            Assembly<dim> assembly;
            PlacementMetrics current, candidate;
            MigrationEstimate migration;
            std::vector<uint64_t> anchors, cuts;
            std::vector<int> targets;
            std::vector<real> leafWeights;
            PartitionCounters counters;
            explicit State(Assembly<dim> source) : assembly(std::move(source)) {}
        };
        std::shared_ptr<const State> _state;
        explicit UnifiedPartition(std::shared_ptr<const State> state) : _state(std::move(state)) {}
        const State &ProposalState() const
        {
            DNDS_check_throw_info(HasCandidate(), "no partition candidate was requested");
            return *_state;
        }
        static real Value(uint64_t bits)
        {
            real result;
            std::memcpy(&result, &bits, sizeof(result));
            return result;
        }

    public:
        /// balancedCuts=false evaluates reassociation to current BG cuts, useful
        /// for a locality-only repair. No entity-sized vector is replicated.
        /// A collective request may decline the candidate after measuring actual
        /// load and locality. The default always constructs a complete proposal.
        static UnifiedPartition Prepare(Assembly<dim> assembly, PartitionWeights weights = {}, bool balancedCuts = true,
                                        DyadicTree::CutRule rule = DyadicTree::CutRule::NearestPrefix,
                                        const std::function<bool(const PlacementMetrics &)> &request = {})
        {
            using Clock = std::chrono::steady_clock;
            const auto start = Clock::now();
            const auto &overlay = assembly.Overlay();
            const auto &tree = overlay.Tree();
            const auto context = tree.Context();
            const MPIInfo mpi(context->Communicator());
            Setup::AgreeControl(context, std::array<uint64_t, 5>{dim, overlay.Revision(), balancedCuts, uint64_t(rule), bool(request)});
            context->LocalStage([&]
                                {
                weights.Validate();
                DNDS_check_throw_info(rule == DyadicTree::CutRule::NearestPrefix || rule == DyadicTree::CutRule::FirstCrossing,
                                      "invalid overset cut rule"); });
            Setup::AgreeControl(context, std::array<uint64_t, 5>{RealBits(weights.backgroundBase), RealBits(weights.backgroundActive),
                                                                 RealBits(weights.foregroundBase), RealBits(weights.foregroundActive),
                                                                 RealBits(weights.foregroundIncidence)});
            std::shared_ptr<State> result;
            struct Deposit
            {
                int owner;
                index local;
                real work;
            };
            std::vector<Deposit> locations;
            Runtime::Array<uint64_t> anchorCodes;
            real currentWork = 0;
            context->LocalStage([&]
                                {
                result = std::make_shared<State>(assembly);
                const RootGeometry<dim> world(overlay.Root(), tree.Topology().Height());
                const auto fg = assembly.ReadForegroundActive(), bg = assembly.ReadBackgroundActive();
                result->anchors.resize(overlay.Owned().size());
                locations.resize(overlay.Owned().size());
                OMP::ForSetupRows(0, index(locations.size()), [&](index row)
                {
                    const auto &cell = overlay.Owned()[row];
                    const auto point = world.NormalizedPoint(overlay.Geometry(cell).NodeAverage());
                    const auto bounds = point.Bounds();
                    const real work = weights.foregroundBase + weights.foregroundActive * fg.View()(row, 0);
                    DyadicTree::LeafLocation<dim> anchor;
                    auto code = std::numeric_limits<uint64_t>::max();
                    overlay.VisitOwnedHits(row, world, [&](const auto &hit)
                    {
                        const auto leaf = world.NormalizedCellBounds(hit.key);
                        if (!world.Intersects(bounds, leaf)) return;
                        // The closed leaf contains the entire enclosure, or an
                        // exact comparison must resolve a rounded face contact.
                        const bool contained = (leaf.lower.array() <= bounds.lower.array()).all() &&
                                               (bounds.upper.array() <= leaf.upper.array()).all();
                        if (!contained && !point.InBox(leaf)) return;
                        // Only genuine shared-boundary contacts can tie.
                        const auto next = tree.Codec().Interval(hit.key).begin;
                        if (next < code) { code = next; anchor = hit; }
                    });
                    DNDS_check_throw_info(anchor.owner >= 0, "placement anchor has no BG leaf");
                    result->anchors[row] = code;
                    locations[size_t(row)] = {anchor.owner, anchor.local, work};
                });
                // Keep the exact original floating reduction order.
                for (const auto &deposit : locations) currentWork += deposit.work;
                auto &leafWork = result->leafWeights;
                leafWork.resize(size_t(tree.OwnedCount()));
                for (index row = 0; row < tree.OwnedCount(); ++row)
                    leafWork[size_t(row)] = weights.backgroundBase + weights.backgroundActive * bg.View()(size_t(row), 0);
                overlay.VisitSupport([&](index leaf, index) { leafWork[size_t(leaf)] += weights.foregroundIncidence; });
                // Charge current owners before anchor deposits turn these into candidate bundle weights.
                for (real work : leafWork) currentWork += work;
                DNDS_check_throw_info(std::isfinite(currentWork), "local partition weight overflow");
                result->counters.localMaterialRows = overlay.Owned().size();
                result->counters.localLeafRows = leafWork.size();
                result->counters.localIncidenceRows = overlay.Counters().servedIncidences;
                anchorCodes = Runtime::BuildArrayRows<uint64_t>(result->anchors.size(), [](size_t) { return size_t(1); },
                    [&](size_t row, auto out) { out[0] = result->anchors[row]; }, 1); });
            const auto supportAnchors = overlay.Share(anchorCodes);
            std::array<uint64_t, 3> actual{};
            context->LocalStage([&]
                                {
                result->current.rankWork.resize(size_t(mpi.size));
                const auto read = supportAnchors.Read();
                std::vector<int> owners(overlay.HandleCount());
                for (size_t row = 0; row < owners.size(); ++row)
                    owners[row] = tree.Directory().Owner(read.View()(row, 0));
                overlay.VisitSupport([&](index, index handle)
                {
                    ++actual[0];
                    actual[1] += overlay.Owner(handle) != mpi.rank;
                    actual[2] += owners[size_t(handle)] != mpi.rank;
                });
                const auto &route = overlay.SourceToGeometry();
                for (int rank = 0; rank < mpi.size; ++rank)
                    if (rank != mpi.rank)
                    {
                        result->counters.anchorCodeSentBytes += route.SendRows()[size_t(rank)].size() * sizeof(uint64_t);
                        result->counters.anchorCodeReceivedBytes += route.ReceiveRows()[size_t(rank)].size() * sizeof(uint64_t);
                    } });
            MPI::AllreduceInPlace<MPI::Reduction::Sum>(actual, mpi.comm);
            auto &current = result->current;
            DNDS_check_throw_info(MPI::Allgather(&currentWork, 1, MPI_DOUBLE, current.rankWork.data(), 1, MPI_DOUBLE, mpi.comm) == MPI_SUCCESS,
                                  "rank work exchange failed");
            bool propose = true;
            context->LocalStage([&]
                                {
                current.imbalance = WorkImbalance(current.rankWork);
                current.foregroundIncidences = actual[0];
                current.remoteForegroundIncidences = actual[1];
                current.anchorRemoteForegroundIncidences = actual[2];
                if (actual[0])
                {
                    current.rho = real(actual[1]) / actual[0];
                    current.rhoAnchor = real(actual[2]) / actual[0];
                }
                if (request) propose = request(current); });
            if (request)
                Setup::AgreeControl(context, std::array<uint64_t, 1>{propose});
            const auto measured = Clock::now();
            result->counters.measurementSeconds = std::chrono::duration<real>(measured - start).count();
            if (!propose)
                return UnifiedPartition(std::move(result));

            std::vector<std::array<uint64_t, 2>> deposits;
            std::vector<std::vector<index>> peers;
            context->LocalStage([&]
                                {
                peers.resize(size_t(mpi.size));
                deposits.reserve(locations.size());
                result->targets.resize(locations.size());
                for (const auto &entry : locations)
                {
                    peers[size_t(entry.owner)].push_back(index(deposits.size()));
                    deposits.push_back({uint64_t(entry.local), RealBits(entry.work)});
                } });
            const auto incoming = Setup::ExchangeRecords(context, deposits, peers);
            context->LocalStage([&]
                                {
                result->counters.anchorWeights = incoming.counters;
                const auto read = incoming.rows.Read();
                for (size_t row = 0; row < size_t(incoming.rows.RowCount()); ++row)
                {
                    const auto record = read.BorrowRow(row);
                    DNDS_check_throw_info(record[0] < uint64_t(tree.OwnedCount()), "anchor weight targets absent BG row");
                    result->leafWeights[size_t(record[0])] += Value(record[1]);
                } });
            result->cuts = balancedCuts ? tree.WeightedCuts(result->leafWeights, rule) : tree.Directory().Cuts();
            const DyadicTree::SfcPartition candidate(result->cuts, tree.Topology().RootEnd());
            std::array<uint64_t, 3> predicted{};
            context->LocalStage([&]
                                {
                result->candidate.rankWork.assign(size_t(mpi.size), 0);
                std::vector<int> futureLeafOwners(result->leafWeights.size());
                for (index row = 0; row < tree.OwnedCount(); ++row)
                {
                    const int owner = candidate.Owner(tree.Codec().Interval(tree.OwnedNode(row)).begin);
                    futureLeafOwners[size_t(row)] = owner;
                    result->candidate.rankWork[size_t(owner)] += result->leafWeights[size_t(row)];
                    predicted[2] += owner != mpi.rank;
                }
                for (size_t row = 0; row < overlay.Owned().size(); ++row)
                {
                    const int owner = candidate.Owner(result->anchors[row]);
                    result->targets[row] = owner;
                    predicted[1] += owner != mpi.rank;
                }
                const auto read = supportAnchors.Read();
                std::vector<int> owners(overlay.HandleCount());
                for (size_t row = 0; row < owners.size(); ++row)
                    owners[row] = candidate.Owner(read.View()(row, 0));
                overlay.VisitSupport([&](index leaf, index handle)
                {
                    predicted[0] += owners[size_t(handle)] != futureLeafOwners[size_t(leaf)];
                }); });
            MPI::AllreduceInPlace<MPI::Reduction::Sum>(predicted, mpi.comm);
            auto &next = result->candidate;
            MPI::AllreduceInPlace<MPI::Reduction::Sum>(MPI::ContiguousView<real>{next.rankWork.data(), next.rankWork.size()}, mpi.comm);
            context->LocalStage([&]
                                {
                next.imbalance = WorkImbalance(next.rankWork);
                next.foregroundIncidences = actual[0];
                next.remoteForegroundIncidences = next.anchorRemoteForegroundIncidences = predicted[0];
                if (actual[0]) next.rho = next.rhoAnchor = real(predicted[0]) / actual[0];
                result->migration = {predicted[1], predicted[2]}; });
            result->counters.candidateBuilt = true;
            result->counters.candidateSeconds = std::chrono::duration<real>(Clock::now() - measured).count();
            return UnifiedPartition(std::move(result));
        }
        void ValidateFor(const Assembly<dim> &assembly) const
        {
            DNDS_check_throw_info(assembly.Publication() == _state->assembly.Publication(), "partition proposal belongs to another assembly");
        }
        const Assembly<dim> &Source() const { return _state->assembly; }
        const PlacementMetrics &Current() const { return _state->current; }
        bool HasCandidate() const { return _state->counters.candidateBuilt; }
        const PlacementMetrics &Candidate() const { return ProposalState().candidate; }
        const MigrationEstimate &Migration() const { return ProposalState().migration; }
        /// Empty on a metrics-only result. Anchor codes are available in both modes.
        const auto &Cuts() const { return _state->cuts; }
        const auto &OwnedAnchorCodes() const { return _state->anchors; }
        const auto &OwnedTargetRanks() const { return ProposalState().targets; }
        const auto &LeafWeights() const { return ProposalState().leafWeights; }
        const PartitionCounters &Counters() const { return _state->counters; }
        PartitionDecision Decide(const PartitionPolicy &policy, uint64_t epoch,
                                 std::optional<uint64_t> lastMigration = {}, bool force = false) const
        {
            const auto context = Source().Overlay().Tree().Context();
            policy.Agree(context);
            Setup::AgreeControl(context, std::array<uint64_t, 4>{epoch, lastMigration.has_value(), lastMigration.value_or(0), force});
            PartitionDecision decision;
            context->LocalStage([&]
                                {
                decision = policy.AssessCurrent(Current(), epoch, lastMigration, force);
                if (decision.reason == PartitionReason::Requested)
                    decision = policy.Decide(Current(), Candidate(), Migration(), epoch, lastMigration, force); });
            Setup::AgreeControl(context, std::array<uint64_t, 6>{uint64_t(decision.action), uint64_t(decision.reason),
                                                                 decision.loadTriggered, decision.localityTriggered, decision.forced, decision.degraded});
            return decision;
        }
    };
}
