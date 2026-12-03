#pragma once

#include "RootQueryGeometry.hpp"
#include "AdaptationRequests.hpp"
#include "SizeField.hpp"
#include "Geom/Access/EntityField.hpp"
#include "Geom/Unstructured/UnstructuredMesh.hpp"
#include <cstring>
#include <map>

namespace DNDS::Geom::Cartesian
{
    /// Desired size is the minimum background/box cap. Complete box support
    /// defines a lower envelope, never a sampled pointwise size estimate.
    struct SizeContribution
    {
        ElementsGeometry::QueryBox support;
        real cap = 0;
    };

    /// Collective on the native mesh domain; nonmembers omit this call. Owned
    /// results can be submitted on a different coupling communicator. Uses
    /// native P1 nodal bounds, exact field association and positive finite caps.
    std::vector<SizeContribution> NativeSizeContributions(UnstructuredMesh &mesh,
                                                          const EntityField<real> &ownedCellSize,
                                                          real supportPadding = 0);

    struct DistributedSizeCounters
    {
        /// receivedCandidates counts reduced leaf minima; routedCandidates
        /// counts geometric candidates before source-side box tests/reduction.
        uint64_t evaluations = 0, ownedContributions = 0, receivedCandidates = 0, boxTests = 0;
        uint64_t routedCandidates = 0, issuedMinima = 0;
        DyadicTree::TreeQueryCounters queries;
        Setup::ExchangeCounters exchange;
    };

    namespace SizeDetail
    {
        inline uint64_t Bits(real value)
        {
            static_assert(sizeof(real) == sizeof(uint64_t));
            uint64_t result;
            std::memcpy(&result, &value, sizeof(result));
            return result;
        }
        inline real Value(uint64_t bits)
        {
            real result;
            std::memcpy(&result, &bits, sizeof(result));
            return result;
        }
        inline void Accumulate(DyadicTree::TreeQueryCounters &to, const DyadicTree::TreeQueryCounters &from)
        {
            to.routeNodeVisits += from.routeNodeVisits;
            to.localNodeVisits += from.localNodeVisits;
            to.servedQueries += from.servedQueries;
            to.exchange += from.exchange;
        }
    }

    /// Matching coupling collective. Returns conservative lower size bounds
    /// for owned leaves, with storage proportional to owned/requested support
    /// plus rank metadata. Contributions never require a global FG/BG list.
    template <int dim>
    std::vector<real> EvaluateDistributedSize(
        const DyadicTree::DistributedDyadicTree<dim> &tree, const CartesianRoot<dim> &root,
        const std::vector<SizeContribution> &owned, real backgroundCap, uint64_t version,
        DistributedSizeCounters *counters = nullptr)
    {
        const auto context = tree.Context();
        const MPIInfo mpi(context->Communicator());
        Setup::AgreeControl(context, std::array<uint64_t, 4>{dim, version, tree.Generation(), SizeDetail::Bits(backgroundCap)});
        std::array<uint64_t, dim * dim + dim + 1> rootBits;
        size_t slot = 0;
        for (auto value : root.origin)
            rootBits[slot++] = SizeDetail::Bits(value);
        for (const auto &row : root.axes)
            for (auto value : row)
                rootBits[slot++] = SizeDetail::Bits(value);
        rootBits[slot] = SizeDetail::Bits(root.side);
        Setup::AgreeControl(context, rootBits);
        std::vector<DyadicTree::LatticeBox<dim>> queries;
        std::vector<size_t> querySource;
        std::vector<real> result;
        context->LocalStage([&]
                            {
            const RootQueryGeometry<dim> geometry(root, tree.Topology().Height());
            DNDS_check_throw_info(std::isfinite(backgroundCap) && backgroundCap > 0, "invalid background size cap");
            result.assign(size_t(tree.OwnedCount()), backgroundCap);
            queries.reserve(owned.size());
            querySource.reserve(owned.size());
            for (size_t row = 0; row < owned.size(); ++row)
            {
                const auto &source = owned[row];
                DNDS_check_throw_info(std::isfinite(source.cap) && source.cap > 0, "invalid distributed size cap");
                const auto box = geometry.LatticeEnclosure(source.support);
                if (box && source.cap < backgroundCap)
                {
                    queries.push_back(*box);
                    querySource.push_back(row);
                }
            } });
        const auto locations = tree.IntersectBoxes(queries);
        std::vector<std::array<uint64_t, 2>> records;
        std::vector<std::vector<index>> peers;
        uint64_t routedCandidates = 0;
        context->LocalStage([&]
                            {
            const RootQueryGeometry<dim> geometry(root, tree.Topology().Height());
            const auto read = locations.leaves.Read();
            peers.resize(size_t(mpi.size));
            struct Target
            {
                ElementsGeometry::QueryBox bounds;
                real cap;
            };
            std::map<std::pair<int, index>, Target> targets;
            for (size_t query = 0; query < queries.size(); ++query)
            {
                const auto &source = owned[querySource[query]];
                for (const auto &leaf : read.View()[query])
                {
                    ++routedCandidates;
                    const auto key = std::make_pair(leaf.owner, leaf.local);
                    auto target = targets.find(key);
                    if (target == targets.end())
                        target = targets.emplace(key, Target{geometry.CellBounds(leaf.key), backgroundCap}).first;
                    if (RootQueryGeometry<dim>::Intersects(source.support, target->second.bounds))
                        target->second.cap = std::min(target->second.cap, source.cap);
                }
            }
            // The same closed-box predicate is evaluated at the source. Min
            // commutes with distribution: one scalar per target/source retains
            // every cap that could affect the receiving leaf's lower envelope.
            for (const auto &entry : targets)
                if (entry.second.cap < backgroundCap)
                {
                    peers[size_t(entry.first.first)].push_back(index(records.size()));
                    records.push_back({uint64_t(entry.first.second), SizeDetail::Bits(entry.second.cap)});
                } });
        const auto incoming = Setup::ExchangeRecords(context, records, peers);
        context->LocalStage([&]
                            {
            const auto read = incoming.rows.Read();
            for (size_t row = 0; row < size_t(incoming.rows.RowCount()); ++row)
            {
                const auto fields = read.View()[row];
                DNDS_check_throw_info(fields[0] < uint64_t(tree.OwnedCount()), "size contribution targets an invalid leaf");
                result[size_t(fields[0])] = std::min(result[size_t(fields[0])], SizeDetail::Value(fields[1]));
            }
            if (counters)
            {
                ++counters->evaluations;
                counters->ownedContributions += owned.size();
                counters->receivedCandidates += incoming.rows.RowCount();
                counters->boxTests += routedCandidates;
                counters->routedCandidates += routedCandidates;
                counters->issuedMinima += records.size();
                SizeDetail::Accumulate(counters->queries, locations.counters);
                counters->exchange += incoming.counters;
            } });
        return result;
    }

    struct DistributedSizeUpdateCounters
    {
        SizeUpdateCounters tree;
        DistributedSizeCounters field;
        uint64_t requestedVetoes = 0;
        Setup::ExchangeCounters requestExchange;
    };

    /// Full distributed field refresh with incremental leaf transitions.
    /// Coarsening uses every sibling's whole-leaf size vote and external
    /// neighbor-level admission. The old tree survives coherent rejection.
    /// Local leaves/contributions are scanned each round; this is not claimed
    /// to be a changed-region-only cost. No final solver fields are moved here.
    template <int dim>
    DyadicTree::DistributedDyadicTree<dim> PrepareDistributedSizeUpdate(
        DyadicTree::DistributedDyadicTree<dim> tree, const CartesianRoot<dim> &root,
        const std::vector<SizeContribution> &owned, real backgroundCap, uint64_t version,
        const SizeUpdateSettings &settings, DistributedSizeUpdateCounters *counters = nullptr,
        const std::function<bool(const DyadicTree::DyadicNodeKey<dim> &)> &coarseningAllowed = {},
        const AdaptationRequests *requests = nullptr)
    {
        const auto context = tree.Context();
        Setup::AgreeControl(context, std::array<uint64_t, 10>{dim, version, tree.Generation(), settings.maximumLevel, bool(requests),
                                                              settings.allowCoarsening, settings.balanceRoundLimit, settings.redistributeRefinement, SizeDetail::Bits(settings.minimumSide), uint64_t(settings.balanceMode)});
        context->LocalStage([&]
                            {
            root.Validate();
            if (requests) requests->ValidateSource(tree, root, version, settings.maximumLevel);
            DNDS_check_throw_info(unsigned(settings.balanceMode) >= 1 && unsigned(settings.balanceMode) <= 3, "invalid distributed size balance connectivity");
            DNDS_check_throw_info(settings.fullScan, "distributed size updates currently require full local field refresh");
            DNDS_check_throw_info(std::isfinite(settings.minimumSide) && settings.minimumSide > 0 && settings.maximumLevel <= tree.Topology().Height(), "invalid distributed size contract");
            DNDS_check_throw_info(std::ldexp(root.side, -int(settings.maximumLevel)) >= settings.minimumSide, "maximum level violates BG side floor");
            DNDS_check_throw_info(std::isfinite(backgroundCap) && backgroundCap >= settings.minimumSide, "background size cap is below the BG floor");
            for (const auto &source : owned)
                DNDS_check_throw_info(std::isfinite(source.cap) && source.cap >= settings.minimumSide, "FG size cap is below the BG floor");
            for (index row = 0; row < tree.OwnedCount(); ++row)
                DNDS_check_throw_info(tree.OwnedNode(row).level <= settings.maximumLevel, "input BG tree exceeds admitted depth"); });
        DistributedSizeUpdateCounters measured;
        if (requests)
            for (const auto &request : requests->Rows())
                measured.requestedVetoes += request.coarsening == CoarseningVote::Veto;
        auto evaluate = [&]
        {
            auto caps = EvaluateDistributedSize(tree, root, owned, backgroundCap, version, &measured.field);
            if (requests)
                measured.requestExchange += requests->Apply(tree, caps);
            return caps;
        };
        measured.tree.peakLocalLeaves = tree.OwnedCount();
        std::optional<std::vector<real>> finalCoarseningCaps;
        if (settings.allowCoarsening)
            for (unsigned round = 0; round <= tree.Topology().Height(); ++round)
            {
                auto caps = evaluate();
                std::vector<uint8_t> eligible;
                std::vector<DyadicTree::DyadicNodeKey<dim>> parents;
                std::map<DyadicTree::DyadicNodeKey<dim>, size_t> parentIndices;
                context->LocalStage([&]
                                    {
                    eligible.assign(size_t(tree.OwnedCount()), 0);
                    for (index row = 0; row < tree.OwnedCount(); ++row)
                    {
                        ++measured.tree.localScannedLeaves;
                        const auto parent = tree.Topology().Parent(tree.OwnedNode(row));
                        if (!parent || (coarseningAllowed && !coarseningAllowed(*parent))) continue;
                        if (std::ldexp(root.side, -int(parent->level)) > caps[size_t(row)]) continue;
                        eligible[size_t(row)] = 1;
                        if (parentIndices.emplace(*parent, parents.size()).second)
                            parents.push_back(*parent);
                    } });
                const auto neighbors = tree.BoundaryLeafNeighbors(parents, settings.balanceMode);
                SizeDetail::Accumulate(measured.tree.balance.queries, neighbors.counters);
                context->LocalStage([&]
                                    {
                    const auto read = neighbors.leaves.Read();
                    std::vector<uint8_t> compatible(parentIndices.size(), 1);
                    for (size_t query = 0; query < parents.size(); ++query)
                        for (const auto &neighbor : read.View()[query])
                            if (neighbor.key.level > parents[query].level + 1) compatible[query] = 0;
                    for (index row = 0; row < tree.OwnedCount(); ++row)
                        if (eligible[size_t(row)]) eligible[size_t(row)] = compatible[parentIndices.at(*tree.Topology().Parent(tree.OwnedNode(row)))]; });
                auto next = tree.CoarsenOwned(eligible, nullptr, &measured.tree.coarseningExchange);
                if (next.Generation() == tree.Generation())
                {
                    // The refinement scan starts on this identical partition
                    // with the same provider, geometry and field version.
                    finalCoarseningCaps = std::move(caps);
                    break;
                }
                ++measured.tree.coarseningRounds;
                tree = std::move(next);
            }
        for (unsigned round = 0; round <= tree.Topology().Height(); ++round)
        {
            const auto caps = finalCoarseningCaps ? std::move(*finalCoarseningCaps) : evaluate();
            finalCoarseningCaps.reset();
            std::vector<uint8_t> refine;
            context->LocalStage([&]
                                {
                refine.assign(size_t(tree.OwnedCount()), 0);
                for (index row = 0; row < tree.OwnedCount(); ++row)
                {
                    ++measured.tree.localScannedLeaves;
                    const auto key = tree.OwnedNode(row);
                    if (std::ldexp(root.side, -int(key.level)) > caps[size_t(row)])
                    {
                        DNDS_check_throw_info(key.level < settings.maximumLevel, "FG size cap cannot satisfy admitted BG depth");
                        refine[size_t(row)] = 1;
                    }
                } });
            auto next = tree.RefineOwned(refine);
            if (next.Generation() == tree.Generation())
                break;
            ++measured.tree.refinementRounds;
            tree = std::move(next);
            measured.tree.peakLocalLeaves = std::max(measured.tree.peakLocalLeaves, uint64_t(tree.OwnedCount()));
            if (settings.redistributeRefinement)
            {
                std::vector<double> weights;
                context->LocalStage([&]
                                    { weights.assign(size_t(tree.OwnedCount()), 1); });
                tree = tree.Repartition(tree.WeightedCuts(weights), nullptr, &measured.tree.migration);
            }
        }
        DyadicTree::BalanceCounters balance;
        tree = tree.Balance(settings.balanceMode, settings.balanceRoundLimit, &balance, settings.redistributeRefinement);
        measured.tree.balance.mode = balance.mode;
        measured.tree.balance.rounds = balance.rounds;
        measured.tree.balance.localRefinements = balance.localRefinements;
        measured.tree.balance.peakLocalLeaves = balance.peakLocalLeaves;
        measured.tree.balance.migration = balance.migration;
        SizeDetail::Accumulate(measured.tree.balance.queries, balance.queries);
        measured.tree.migration += balance.migration;
        measured.tree.peakLocalLeaves = std::max(measured.tree.peakLocalLeaves, balance.peakLocalLeaves);
        if (counters)
            *counters = std::move(measured);
        return tree;
    }
}
