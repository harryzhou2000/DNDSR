#pragma once

#include "Assembly.hpp"
#include "PartitionPolicy.hpp"

namespace DNDS::Geom::TreeOverset
{
    struct PartitionCounters
    {
        DyadicTree::TreeQueryCounters anchors;
        Setup::ExchangeCounters anchorWeights;
        uint64_t anchorCodeSentBytes = 0, anchorCodeReceivedBytes = 0;
        uint64_t localMaterialRows = 0, localLeafRows = 0, localIncidenceRows = 0;
    };

    /// Unified positive BG/FG/solid bundles along the existing BG curve.
    /// Node-average anchors control ownership only; all geometry uses the complete
    /// overlay. Rho counts FG incidences, including inactive FG, while solid
    /// maintenance/service work has separate counters and weights.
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
        static real Value(uint64_t bits)
        {
            real result;
            std::memcpy(&result, &bits, sizeof(result));
            return result;
        }

    public:
        /// balancedCuts=false evaluates reassociation to current BG cuts, useful
        /// for a locality-only repair. No entity-sized vector is replicated.
        static UnifiedPartition Prepare(Assembly<dim> assembly, PartitionWeights weights = {}, bool balancedCuts = true)
        {
            const auto &overlay = assembly.Overlay();
            const auto &tree = overlay.Tree();
            const auto context = tree.Context();
            const MPIInfo mpi(context->Communicator());
            Setup::AgreeControl(context, std::array<uint64_t, 3>{dim, overlay.Revision(), balancedCuts});
            context->LocalStage([&]
                                { weights.Validate(); });
            Setup::AgreeControl(context, std::array<uint64_t, 7>{RealBits(weights.backgroundBase), RealBits(weights.backgroundActive),
                                                                 RealBits(weights.foregroundBase), RealBits(weights.foregroundActive), RealBits(weights.solidBase),
                                                                 RealBits(weights.foregroundIncidence), RealBits(weights.solidIncidence)});
            std::shared_ptr<State> result;
            std::vector<std::array<uint64_t, 2>> deposits;
            std::vector<std::vector<index>> peers;
            Runtime::Array<uint64_t> anchorCodes;
            real currentWork = 0;
            context->LocalStage([&]
                                {
                result = std::make_shared<State>(assembly);
                const RootGeometry<dim> world(overlay.Root(), tree.Topology().Height());
                const auto fg = assembly.ReadForegroundActive(), bg = assembly.ReadBackgroundActive();
                result->anchors.resize(overlay.Owned().size());
                result->targets.resize(overlay.Owned().size());
                const auto read = overlay.ReadOwnedHits();
                peers.resize(size_t(mpi.size));
                deposits.reserve(overlay.Owned().size());
                for (size_t row = 0; row < overlay.Owned().size(); ++row)
                {
                    const auto &cell = overlay.Owned()[row];
                    const auto point = world.NormalizedPoint(overlay.Geometry(cell).NodeAverage());
                    const auto bounds = point.Bounds();
                    const real work = cell.role == MaterialRole::Solid ? weights.solidBase :
                        weights.foregroundBase + weights.foregroundActive * fg.View()(row, 0);
                    currentWork += work;
                    const auto hits = read.View()[row];
                    DyadicTree::LeafLocation<dim> anchor;
                    auto code = std::numeric_limits<uint64_t>::max();
                    for (const auto &hit : hits)
                    {
                        const auto leaf = world.NormalizedCellBounds(hit.key);
                        if (!world.Intersects(bounds, leaf)) continue;
                        // The closed leaf contains the entire enclosure, or an
                        // exact comparison must resolve a rounded face contact.
                        const bool contained = (leaf.lower.array() <= bounds.lower.array()).all() &&
                                               (bounds.upper.array() <= leaf.upper.array()).all();
                        if (!contained && !point.InBox(leaf)) continue;
                        // Only genuine shared-boundary contacts can tie.
                        const auto next = tree.Codec().Interval(hit.key).begin;
                        if (next < code) { code = next; anchor = hit; }
                    }
                    DNDS_check_throw_info(anchor.owner >= 0, "placement anchor has no BG leaf");
                    result->anchors[row] = code;
                    peers[size_t(anchor.owner)].push_back(index(deposits.size()));
                    deposits.push_back({uint64_t(anchor.local), RealBits(work)});
                }
                auto &leafWork = result->leafWeights;
                leafWork.resize(size_t(tree.OwnedCount()));
                for (index row = 0; row < tree.OwnedCount(); ++row)
                    leafWork[size_t(row)] = weights.backgroundBase + weights.backgroundActive * bg.View()(size_t(row), 0);
                for (const auto &support : overlay.Support())
                    leafWork[size_t(support.leaf)] += support.material.role == MaterialRole::Solid ?
                        weights.solidIncidence : weights.foregroundIncidence;
                // Charge current owners before anchor deposits turn these into candidate bundle weights.
                for (real work : leafWork) currentWork += work;
                DNDS_check_throw_info(std::isfinite(currentWork), "local partition weight overflow");
                result->counters.localMaterialRows = overlay.Owned().size();
                result->counters.localLeafRows = leafWork.size();
                result->counters.localIncidenceRows = overlay.Support().size();
                anchorCodes = Runtime::BuildArrayRows<uint64_t>(result->anchors.size(), [](size_t) { return size_t(1); },
                    [&](size_t row, auto out) { out[0] = result->anchors[row]; }, 1); });
            const auto incoming = Setup::ExchangeRecords(context, deposits, peers);
            context->LocalStage([&]
                                {
                result->counters.anchorWeights = incoming.counters;
                const auto read = incoming.rows.Read();
                for (size_t row = 0; row < size_t(incoming.rows.RowCount()); ++row)
                {
                    const auto record = read.View()[row];
                    DNDS_check_throw_info(record[0] < uint64_t(tree.OwnedCount()), "anchor weight targets absent BG row");
                    result->leafWeights[size_t(record[0])] += Value(record[1]);
                } });
            result->cuts = balancedCuts ? tree.WeightedCuts(result->leafWeights) : tree.Directory().Cuts();
            const DyadicTree::SfcPartition candidate(result->cuts, tree.Topology().RootEnd());
            const Runtime::PayloadPlan anchorPayload(overlay.SourceToGeometry(), anchorCodes.Layout(), Runtime::ElementSchema::Arithmetic<uint64_t>());
            Runtime::Array<uint64_t> supportAnchors;
            context->LocalStage([&]
                                { supportAnchors = Runtime::Array<uint64_t>(anchorPayload.DestinationLayout()); });
            auto binding = anchorPayload.Bind(anchorCodes, supportAnchors);
            auto operation = binding.Begin();
            operation.Wait();
            std::array<uint64_t, 10> totals{};
            context->LocalStage([&]
                                {
                result->current.rankWork.resize(size_t(mpi.size));
                result->candidate.rankWork.assign(size_t(mpi.size), 0);
                std::vector<int> futureLeafOwners(result->leafWeights.size());
                for (index row = 0; row < tree.OwnedCount(); ++row)
                {
                    const int owner = candidate.Owner(tree.Codec().Interval(tree.OwnedNode(row)).begin);
                    futureLeafOwners[size_t(row)] = owner;
                    result->candidate.rankWork[size_t(owner)] += result->leafWeights[size_t(row)];
                    totals[8] += owner != mpi.rank;
                }
                for (size_t row = 0; row < overlay.Owned().size(); ++row)
                {
                    const int owner = candidate.Owner(result->anchors[row]);
                    result->targets[row] = owner;
                    totals[overlay.Owned()[row].role == MaterialRole::Foreground ? 7 : 9] += owner != mpi.rank;
                }
                const auto read = supportAnchors.Read();
                // A support geometry row can serve many leaves. Resolve its
                // anchor once in each directory before counting incidences.
                std::vector<std::pair<int, int>> anchorOwners(overlay.SupportGeometry().size());
                for (size_t row = 0; row < anchorOwners.size(); ++row)
                {
                    const auto anchor = read.View()(row, 0);
                    anchorOwners[row] = {tree.Directory().Owner(anchor), candidate.Owner(anchor)};
                }
                for (const auto &support : overlay.Support())
                {
                    const auto [currentAnchor, futureAnchor] = anchorOwners[size_t(support.geometryRow)];
                    const bool remote = support.sourceRank != mpi.rank;
                    const bool futureRemote = futureAnchor != futureLeafOwners[size_t(support.leaf)];
                    if (support.material.role == MaterialRole::Foreground)
                    {
                        ++totals[0]; totals[1] += remote;
                        totals[2] += currentAnchor != mpi.rank;
                        totals[5] += futureRemote;
                    }
                    else { ++totals[3]; totals[4] += remote; totals[6] += futureRemote; }
                }
                const auto &route = overlay.SourceToGeometry();
                for (int rank = 0; rank < mpi.size; ++rank)
                    if (rank != mpi.rank)
                    {
                        result->counters.anchorCodeSentBytes += route.SendRows()[size_t(rank)].size() * sizeof(uint64_t);
                        result->counters.anchorCodeReceivedBytes += route.ReceiveRows()[size_t(rank)].size() * sizeof(uint64_t);
                    } });
            MPI::AllreduceInPlace<MPI::Reduction::Sum>(totals, mpi.comm);
            DNDS_check_throw_info(MPI::Allgather(&currentWork, 1, MPI_DOUBLE, result->current.rankWork.data(), 1, MPI_DOUBLE, mpi.comm) == MPI_SUCCESS,
                                  "rank work exchange failed");
            MPI::AllreduceInPlace<MPI::Reduction::Sum>(MPI::ContiguousView<real>{result->candidate.rankWork.data(), result->candidate.rankWork.size()}, mpi.comm);
            context->LocalStage([&]
                                {
                auto &current = result->current; auto &next = result->candidate;
                current.imbalance = WorkImbalance(current.rankWork); next.imbalance = WorkImbalance(next.rankWork);
                current.foregroundIncidences = next.foregroundIncidences = totals[0];
                current.remoteForegroundIncidences = totals[1]; current.anchorRemoteForegroundIncidences = totals[2];
                next.remoteForegroundIncidences = next.anchorRemoteForegroundIncidences = totals[5];
                current.solidIncidences = next.solidIncidences = totals[3];
                current.remoteSolidIncidences = totals[4]; next.remoteSolidIncidences = totals[6];
                if (totals[0])
                {
                    current.rho = real(totals[1]) / totals[0]; current.rhoAnchor = real(totals[2]) / totals[0];
                    next.rho = next.rhoAnchor = real(totals[5]) / totals[0];
                }
                result->migration = {totals[7], totals[8], totals[9]}; });
            return UnifiedPartition(std::move(result));
        }
        void ValidateFor(const Assembly<dim> &assembly) const
        {
            DNDS_check_throw_info(assembly.Publication() == _state->assembly.Publication(), "partition proposal belongs to another assembly");
        }
        const Assembly<dim> &Source() const { return _state->assembly; }
        const PlacementMetrics &Current() const { return _state->current; }
        const PlacementMetrics &Candidate() const { return _state->candidate; }
        const MigrationEstimate &Migration() const { return _state->migration; }
        const auto &Cuts() const { return _state->cuts; }
        const auto &OwnedAnchorCodes() const { return _state->anchors; }
        const auto &OwnedTargetRanks() const { return _state->targets; }
        const auto &LeafWeights() const { return _state->leafWeights; }
        const PartitionCounters &Counters() const { return _state->counters; }
        PartitionDecision Decide(const PartitionPolicy &policy, uint64_t epoch,
                                 std::optional<uint64_t> lastMigration = {}, bool force = false) const
        {
            const auto context = Source().Overlay().Tree().Context();
            policy.Agree(context);
            Setup::AgreeControl(context, std::array<uint64_t, 4>{epoch, lastMigration.has_value(), lastMigration.value_or(0), force});
            PartitionDecision decision;
            context->LocalStage([&]
                                { decision = policy.Decide(Current(), Candidate(), Migration(), epoch, lastMigration, force); });
            Setup::AgreeControl(context, std::array<uint64_t, 6>{uint64_t(decision.action), uint64_t(decision.reason),
                                                                 decision.loadTriggered, decision.localityTriggered, decision.forced, decision.degraded});
            return decision;
        }

        /// Auxiliary represented-solid primitives follow the same anchor cuts.
        /// Authoritative FG cells must use native mesh/field migration instead.
        std::vector<MaterialCell> MigrateSolid(Setup::ExchangeCounters *counters = nullptr) const
        {
            const auto &overlay = Source().Overlay();
            const auto context = overlay.Tree().Context();
            const MPIInfo mpi(context->Communicator());
            std::vector<std::array<uint64_t, 44>> records;
            std::vector<std::vector<index>> peers;
            context->LocalStage([&]
                                {
                peers.resize(size_t(mpi.size));
                for (size_t row = 0; row < overlay.Owned().size(); ++row)
                {
                    const auto &cell = overlay.Owned()[row];
                    if (cell.role != MaterialRole::Solid) continue;
                    std::array<uint64_t, 44> record{};
                    record[0] = cell.body; record[1] = uint64_t(cell.type); record[2] = uint64_t(cell.persistentId);
                    for (size_t j = 0; j < 24; ++j) record[3+j] = RealBits(cell.coordinates[j]);
                    for (size_t j = 0; j < 8; ++j) { record[27+j] = RealBits(cell.distance[j]); record[35+j] = RealBits(cell.nodalError[j]); }
                    record[43] = RealBits(cell.interpolationError);
                    peers[size_t(_state->targets[row])].push_back(index(records.size()));
                    records.push_back(record);
                } });
            const auto incoming = Setup::ExchangeRecords(context, records, peers);
            std::vector<MaterialCell> result;
            context->LocalStage([&]
                                {
                const auto read = incoming.rows.Read();
                result.resize(size_t(incoming.rows.RowCount()));
                for (size_t row = 0; row < result.size(); ++row)
                {
                    const auto in = read.View()[row]; auto &cell = result[row];
                    DNDS_check_throw_info(in[0] < overlay.Poses().size() && in[1] < Elem::ElemType_NUM && in[2] <= INT64_MAX, "invalid migrated solid identity");
                    cell.body = uint32_t(in[0]); cell.type = Elem::ElemType(in[1]); cell.persistentId = index(in[2]); cell.role = MaterialRole::Solid;
                    for (size_t j = 0; j < 24; ++j) cell.coordinates[j] = Value(in[3+j]);
                    for (size_t j = 0; j < 8; ++j) { cell.distance[j] = Value(in[27+j]); cell.nodalError[j] = Value(in[35+j]); }
                    cell.interpolationError = Value(in[43]); cell.Validate(dim);
                } });
            if (counters)
                *counters += incoming.counters;
            return result;
        }
    };
}
