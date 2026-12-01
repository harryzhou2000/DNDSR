#pragma once

#include "RootQueryGeometry.hpp"
#include "SizeField.hpp"
#include "Geom/Access/EntityField.hpp"
#include "Geom/Unstructured/UnstructuredMesh.hpp"
#include <cstring>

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
        uint64_t evaluations = 0, ownedContributions = 0, receivedCandidates = 0, boxTests = 0;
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
                if (box)
                {
                    queries.push_back(*box);
                    querySource.push_back(row);
                }
            } });
        const auto locations = tree.IntersectBoxes(queries);
        std::vector<std::array<uint64_t, 8>> records;
        std::vector<std::vector<index>> peers;
        context->LocalStage([&]
                            {
            const auto read = locations.leaves.Read();
            peers.resize(size_t(mpi.size));
            for (size_t query = 0; query < queries.size(); ++query)
            {
                const auto &source = owned[querySource[query]];
                for (const auto &leaf : read.View()[query])
                {
                    std::array<uint64_t, 8> record;
                    record[0] = uint64_t(leaf.local);
                    record[1] = SizeDetail::Bits(source.cap);
                    for (int axis = 0; axis < 3; ++axis)
                    {
                        record[size_t(2 + axis)] = SizeDetail::Bits(source.support.lower[axis]);
                        record[size_t(5 + axis)] = SizeDetail::Bits(source.support.upper[axis]);
                    }
                    peers[size_t(leaf.owner)].push_back(index(records.size()));
                    records.push_back(record);
                }
            } });
        const auto incoming = Setup::ExchangeRecords(context, records, peers);
        context->LocalStage([&]
                            {
            const RootQueryGeometry<dim> geometry(root, tree.Topology().Height());
            const auto read = incoming.rows.Read();
            std::vector<ElementsGeometry::QueryBox> boxes;
            boxes.reserve(size_t(tree.OwnedCount()));
            for (index row = 0; row < tree.OwnedCount(); ++row)
                boxes.push_back(geometry.CellBounds(tree.OwnedNode(row)));
            for (size_t row = 0; row < size_t(incoming.rows.RowCount()); ++row)
            {
                const auto fields = read.View()[row];
                DNDS_check_throw_info(fields[0] < uint64_t(tree.OwnedCount()), "size contribution targets an invalid leaf");
                ElementsGeometry::QueryBox support;
                for (int axis = 0; axis < 3; ++axis)
                {
                    support.lower[axis] = SizeDetail::Value(fields[size_t(2 + axis)]);
                    support.upper[axis] = SizeDetail::Value(fields[size_t(5 + axis)]);
                }
                if (RootQueryGeometry<dim>::Intersects(support, boxes[size_t(fields[0])]))
                    result[size_t(fields[0])] = std::min(result[size_t(fields[0])], SizeDetail::Value(fields[1]));
            }
            if (counters)
            {
                ++counters->evaluations;
                counters->ownedContributions += owned.size();
                counters->receivedCandidates += incoming.rows.RowCount();
                counters->boxTests += incoming.rows.RowCount();
                SizeDetail::Accumulate(counters->queries, locations.counters);
                counters->exchange += incoming.counters;
            } });
        return result;
    }

    struct DistributedSizeUpdateCounters
    {
        SizeUpdateCounters tree;
        DistributedSizeCounters field;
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
        const std::function<bool(const DyadicTree::DyadicNodeKey<dim> &)> &coarseningAllowed = {})
    {
        const auto context = tree.Context();
        Setup::AgreeControl(context, std::array<uint64_t, 8>{dim, version, tree.Generation(), settings.maximumLevel,
                                                             settings.allowCoarsening, settings.balanceRoundLimit, settings.redistributeRefinement, SizeDetail::Bits(settings.minimumSide)});
        context->LocalStage([&]
                            {
            root.Validate();
            DNDS_check_throw_info(settings.fullScan, "distributed size updates currently require full local field refresh");
            DNDS_check_throw_info(std::isfinite(settings.minimumSide) && settings.minimumSide > 0 && settings.maximumLevel <= tree.Topology().Height(), "invalid distributed size contract");
            DNDS_check_throw_info(std::ldexp(root.side, -int(settings.maximumLevel)) >= settings.minimumSide, "maximum level violates BG side floor");
            DNDS_check_throw_info(std::isfinite(backgroundCap) && backgroundCap >= settings.minimumSide, "background size cap is below the BG floor");
            for (const auto &source : owned)
                DNDS_check_throw_info(std::isfinite(source.cap) && source.cap >= settings.minimumSide, "FG size cap is below the BG floor");
            for (index row = 0; row < tree.OwnedCount(); ++row)
                DNDS_check_throw_info(tree.OwnedNode(row).level <= settings.maximumLevel, "input BG tree exceeds admitted depth"); });
        DistributedSizeUpdateCounters measured;
        measured.tree.peakLocalLeaves = tree.OwnedCount();
        if (settings.allowCoarsening)
            for (unsigned round = 0; round <= tree.Topology().Height(); ++round)
            {
                const auto caps = EvaluateDistributedSize(tree, root, owned, backgroundCap, version, &measured.field);
                std::vector<uint8_t> eligible;
                std::vector<DyadicTree::FaceNeighborQuery<dim>> parentFaces;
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
                        if (parentIndices.emplace(*parent, parentFaces.size() / (2 * dim)).second)
                            for (unsigned axis = 0; axis < unsigned(dim); ++axis)
                                for (bool upper : {false, true}) parentFaces.push_back({*parent, axis, upper});
                    } });
                const auto neighbors = tree.FaceLeafNeighbors(parentFaces);
                SizeDetail::Accumulate(measured.tree.balance.queries, neighbors.counters);
                context->LocalStage([&]
                                    {
                    const auto read = neighbors.leaves.Read();
                    std::vector<uint8_t> compatible(parentIndices.size(), 1);
                    for (size_t query = 0; query < parentFaces.size(); ++query)
                        for (const auto &neighbor : read.View()[query])
                            if (neighbor.key.level > parentFaces[query].node.level + 1) compatible[query / (2 * dim)] = 0;
                    for (index row = 0; row < tree.OwnedCount(); ++row)
                        if (eligible[size_t(row)]) eligible[size_t(row)] = compatible[parentIndices.at(*tree.Topology().Parent(tree.OwnedNode(row)))]; });
                auto next = tree.CoarsenOwned(eligible, nullptr, &measured.tree.coarseningExchange);
                if (next.Generation() == tree.Generation())
                    break;
                ++measured.tree.coarseningRounds;
                tree = std::move(next);
            }
        for (unsigned round = 0; round <= tree.Topology().Height(); ++round)
        {
            const auto caps = EvaluateDistributedSize(tree, root, owned, backgroundCap, version, &measured.field);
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
        tree = tree.Balance(settings.balanceRoundLimit, &balance, settings.redistributeRefinement);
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
