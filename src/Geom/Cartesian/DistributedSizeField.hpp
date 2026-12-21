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

    /// One stationary material source. The pose maps the original vertices
    /// to the interval start. Padding includes the full displacement budget.
    struct MeshSizeSource
    {
        ElementsGeometry::RigidPose pose;
        real multiplier = 1, padding = 0;
        const EntityField<real> *cellSize = nullptr;
    };

    SizeContribution P1SizeContribution(const ElementsGeometry::P1GeometryView &geometry,
                                        const MeshSizeSource &source, std::optional<real> size = {});

    /// Append each domain's owned cells to the same local batch. Nonmembers
    /// skip this domain call but participate in the coupled reduction.
    void AppendNativeSizeContributions(std::vector<SizeContribution> &owned, UnstructuredMesh &mesh,
                                       const MeshSizeSource &source = {});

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
        uint64_t routedSupports = 0, localOnly = 0, accepted = 0, acceptedLocal = 0;
        uint64_t peakCandidates = 0, peakRemoteTargets = 0;
        DyadicTree::TreeQueryCounters queries;
        Setup::ExchangeCounters exchange, requests, replies;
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
    }

    /// Matching coupling collective. Returns conservative lower size bounds
    /// for owned leaves, with storage proportional to owned/requested support
    /// plus rank metadata. Contributions never require a global FG/BG list.
    template <int dim>
    std::vector<real> EvaluateDistributedSize(
        const DyadicTree::DistributedDyadicTree<dim> &tree, const CartesianRoot<dim> &root,
        const std::vector<SizeContribution> &owned, real backgroundCap, uint64_t version,
        DistributedSizeCounters *counters = nullptr, bool requireContained = false)
    {
        const auto context = tree.Context();
        const MPIInfo mpi(context->Communicator());
        Setup::AgreeControl(context, std::array<uint64_t, 5>{dim, version, tree.Generation(), SizeDetail::Bits(backgroundCap), requireContained});
        AgreeRoot(context, root);
        std::vector<DyadicTree::LatticeBox<dim>> queries;
        std::vector<size_t> querySource;
        std::vector<ElementsGeometry::QueryBox> normalized;
        std::vector<real> result;
        context->LocalStage([&]
                            {
            const RootQueryGeometry<dim> geometry(root, tree.Topology().Height());
            DNDS_check_throw_info(std::isfinite(backgroundCap) && backgroundCap > 0, "invalid background size cap");
            result.assign(size_t(tree.OwnedCount()), backgroundCap);
            queries.reserve(owned.size());
            querySource.reserve(owned.size());
            normalized.reserve(owned.size());
            for (size_t row = 0; row < owned.size(); ++row)
            {
                const auto &source = owned[row];
                DNDS_check_throw_info(std::isfinite(source.cap) && source.cap > 0, "invalid distributed size cap");
                source.support.Validate();
                const auto bounds = geometry.NormalizedBounds(source.support);
                const auto box = geometry.NormalizedLatticeEnclosure(bounds, requireContained);
                if (box && source.cap < backgroundCap)
                {
                    queries.push_back(*box);
                    querySource.push_back(row);
                    normalized.push_back(bounds);
                }
            } });
        const auto locations = tree.IntersectBoxes(queries);
        std::vector<std::array<uint64_t, 2>> records;
        std::vector<std::vector<index>> peers;
        uint64_t routedCandidates = 0, acceptedLocal = 0, accepted = 0, remoteTargets = 0;
        context->LocalStage([&]
                            {
            const RootQueryGeometry<dim> geometry(root, tree.Topology().Height());
            const auto read = locations.leaves.Read();
            peers.resize(size_t(mpi.size));
            std::map<std::pair<int, index>, real> targets;
            for (size_t query = 0; query < queries.size(); ++query)
            {
                const auto &source = owned[querySource[query]];
                for (const auto &leaf : read.BorrowRow(query))
                {
                    ++routedCandidates;
                    if (!geometry.Intersects(normalized[query], geometry.NormalizedCellBounds(leaf.key)) ||
                        (!geometry.IsUnitFrame() && !geometry.Intersects(source.support, geometry.CellBounds(leaf.key))))
                        continue;
                    ++accepted;
                    if (leaf.owner == mpi.rank)
                    {
                        ++acceptedLocal;
                        auto &cap = result.at(size_t(leaf.local));
                        cap = std::min(cap, source.cap);
                    }
                    else
                    {
                        auto &cap = targets.try_emplace({leaf.owner, leaf.local}, source.cap).first->second;
                        cap = std::min(cap, source.cap);
                    }
                }
            }
            // The same closed-box predicate is evaluated at the source. Min
            // commutes with distribution: one scalar per target/source retains
            // every cap that could affect the receiving leaf's lower envelope.
            remoteTargets = targets.size();
            records.reserve(targets.size());
            for (const auto &[target, cap] : targets)
            {
                peers[size_t(target.first)].push_back(index(records.size()));
                records.push_back({uint64_t(target.second), SizeDetail::Bits(cap)});
            } });
        const auto incoming = Setup::ExchangeRecords(context, records, std::move(peers));
        context->LocalStage([&]
                            {
            const auto read = incoming.rows.Read();
            for (size_t row = 0; row < size_t(incoming.rows.RowCount()); ++row)
            {
                const auto fields = read.BorrowRow(row);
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
                counters->routedSupports += queries.size();
                counters->localOnly += locations.localOnly;
                counters->acceptedLocal += acceptedLocal;
                counters->accepted += accepted;
                counters->peakCandidates = std::max(counters->peakCandidates, routedCandidates);
                counters->peakRemoteTargets = std::max(counters->peakRemoteTargets, remoteTargets);
                counters->requests += locations.requests;
                counters->replies += locations.replies;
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
        uint64_t tighterCaps = 0, extraRefineVotes = 0, finalSizedLeaves = 0;
        double maxSideOverCap = 0, elapsedSeconds = 0;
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
        const AdaptationRequests *requests = nullptr, const std::shared_ptr<const void> &sourceEpoch = {},
        const PeriodicAxes<dim> &periodic = {}, const SizeField<dim> &analytic = {}, bool requireContained = false)
    {
        const auto start = std::chrono::steady_clock::now();
        const auto context = tree.Context();
        Setup::AgreeControl(context, std::array<uint64_t, 13>{dim, version, tree.Generation(), settings.maximumLevel, bool(requests), bool(analytic), requireContained,
                                                              settings.allowCoarsening, settings.balanceRoundLimit, settings.redistributeRefinement, SizeDetail::Bits(settings.minimumSide), uint64_t(settings.balanceMode), periodic.Mask()});
        context->LocalStage([&]
                            {
            SizeDetail::ValidateLimits(tree, root, settings);
            SizeDetail::ValidateLeafLevels(tree, settings.maximumLevel);
            DNDS_check_throw_info(settings.fullScan, "distributed size updates currently require full local field refresh");
            DNDS_check_throw_info(std::isfinite(backgroundCap) && backgroundCap >= settings.minimumSide, "background size cap is below the BG floor");
            for (size_t i = 0; i < owned.size(); ++i)
                DNDS_check_throw_info(std::isfinite(owned[i].cap) && owned[i].cap >= settings.minimumSide,
                                      "FG size cap below BG floor at local source " + std::to_string(i)); });
        DistributedSizeUpdateCounters measured;
        const RootQueryGeometry<dim> geometry(root, tree.Topology().Height());
        const auto analyticCap = [&](const auto &key)
        {
            if (!analytic)
                return backgroundCap;
            const auto world = geometry.CellBounds(key);
            ++measured.tree.localWorldBoxes;
            Box<dim> box;
            std::copy_n(world.lower.data(), dim, box.lower.begin());
            std::copy_n(world.upper.data(), dim, box.upper.begin());
            ++measured.tree.localProviderCalls;
            const auto bound = analytic(box);
            DNDS_check_throw_info(bound.version == version && bound.lower >= settings.minimumSide &&
                                      bound.lower <= bound.upper && std::isfinite(bound.upper),
                                  "invalid analytic sizing bounds or version");
            return std::min(backgroundCap, bound.lower);
        };
        std::optional<AdaptationRequests::Binding<dim>> binding;
        if (requests)
        {
            binding.emplace(requests->Bind(tree, root, version, settings.maximumLevel, sourceEpoch));
            for (const auto &request : requests->Rows())
                measured.requestedVetoes += request.coarsening == CoarseningVote::Veto;
        }
        auto evaluate = [&]
        {
            auto caps = EvaluateDistributedSize(tree, root, owned, backgroundCap, version, &measured.field, requireContained || periodic.Mask());
            context->LocalStage([&]
                                {
                for (index row = 0; row < tree.OwnedCount(); ++row)
                {
                    const auto key = tree.OwnedNode(row);
                    const auto limit = analyticCap(key);
                    auto &cap = caps[size_t(row)];
                    const auto side = std::ldexp(root.side, -int(key.level));
                    measured.tighterCaps += cap < limit;
                    measured.extraRefineVotes += cap < side && side <= limit;
                    if (key.level == settings.maximumLevel && side > std::min(cap, limit))
                        DNDS_check_throw_info(false, std::string(cap < limit ? "FG" : "analytical/base") +
                            " size cannot satisfy admitted BG depth at owned row " + std::to_string(row));
                    cap = std::min(cap, limit);
                } });
            if (binding)
                measured.requestExchange += binding->Apply(tree, caps);
            return caps;
        };
        measured.tree.peakLocalLeaves = tree.OwnedCount();
        std::optional<std::vector<real>> finalCoarseningCaps;
        if (settings.allowCoarsening)
            for (unsigned round = 0; round <= tree.Topology().Height(); ++round)
            {
                auto caps = evaluate();
                std::vector<uint8_t> eligible;
                context->LocalStage([&]
                                    {
                    eligible.assign(size_t(tree.OwnedCount()), 0);
                    std::map<DyadicTree::DyadicNodeKey<dim>, real> parentLimits;
                    for (index row = 0; row < tree.OwnedCount(); ++row)
                    {
                        ++measured.tree.localScannedLeaves;
                        const auto parent = tree.Topology().Parent(tree.OwnedNode(row));
                        if (!parent || (coarseningAllowed && !coarseningAllowed(*parent))) continue;
                        const auto side = std::ldexp(root.side, -int(parent->level));
                        if (side > caps[size_t(row)]) continue;
                        if (analytic)
                        {
                            const auto [it, inserted] = parentLimits.try_emplace(*parent);
                            if (inserted) it->second = analyticCap(*parent);
                            if (side > it->second) continue;
                        }
                        eligible[size_t(row)] = 1;
                    } });
                auto next = SizeDetail::Coarsen(tree, eligible, settings, measured.tree, periodic);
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
        bool balanced = false;
        for (unsigned round = 0; round <= 2 * tree.Topology().Height() + 1; ++round)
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
                        DNDS_check_throw_info(key.level < settings.maximumLevel, "request cannot satisfy admitted BG depth");
                        refine[size_t(row)] = 1;
                    }
                } });
            auto next = tree.RefineOwned(refine);
            if (next.Generation() == tree.Generation())
            {
                const auto generation = tree.Generation();
                SizeDetail::FinishBalance(tree, settings, measured.tree, periodic);
                // The completed scan certifies the final leaves only when
                // balance preserved their keys and ownership.
                if (tree.Generation() != generation)
                    continue;
                measured.finalSizedLeaves = tree.OwnedCount();
                for (index row = 0; row < tree.OwnedCount(); ++row)
                    measured.maxSideOverCap = std::max(measured.maxSideOverCap,
                                                       std::ldexp(root.side, -int(tree.OwnedNode(row).level)) / caps[size_t(row)]);
                balanced = true;
                break;
            }
            ++measured.tree.refinementRounds;
            tree = std::move(next);
            SizeDetail::AfterRefinement(tree, settings, measured.tree);
        }
        context->Preflight(balanced, "composed size refinement did not stabilize");
        measured.elapsedSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        if (counters)
            *counters = std::move(measured);
        return tree;
    }
}
