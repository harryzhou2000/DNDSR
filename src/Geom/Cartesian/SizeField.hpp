#pragma once

#include "RootQueryGeometry.hpp"
#include "RootAgreement.hpp"
#include "Geom/DyadicTree/DistributedDyadicTree.hpp"
#include <functional>
#include <map>

namespace DNDS::Geom::Cartesian
{
    struct SizeEnvelope
    {
        double lower = 0, upper = 0;
        uint64_t version = 0;
    };

    /// CPU local evaluation after the provider's distributed support has been
    /// prepared. Bounds enclose the requested size over the ENTIRE world box.
    /// A callback cannot enter MPI or synthesize an uncertified point sample.
    template <int dim>
    using SizeField = std::function<SizeEnvelope(const Box<dim> &)>;

    template <int dim>
    SizeField<dim> ConstantSize(double size, uint64_t version = 1)
    {
        DNDS_check_throw_info(size > 0 && std::isfinite(size), "constant size must be positive and finite");
        return [size, version](const Box<dim> &)
        { return SizeEnvelope{size, size, version}; };
    }

    /// A conservative local box primitive. A straddling query gets both size
    /// values; refinement uses the lower one and cannot under-resolve its cut.
    template <int dim>
    SizeField<dim> BoxSize(Box<dim> region, double inside, double outside, uint64_t version = 1)
    {
        DNDS_check_throw_info(inside > 0 && outside > 0 && std::isfinite(inside) && std::isfinite(outside), "invalid box size values");
        for (int axis = 0; axis < dim; ++axis)
            DNDS_check_throw_info(std::isfinite(region.lower[axis]) && std::isfinite(region.upper[axis]) &&
                                      region.lower[axis] <= region.upper[axis],
                                  "invalid size region");
        return [region, inside, outside, version](const Box<dim> &query)
        {
            bool contained = true;
            for (int axis = 0; axis < dim; ++axis)
                contained = contained && query.lower[axis] >= region.lower[axis] && query.upper[axis] <= region.upper[axis];
            if (contained)
                return SizeEnvelope{inside, inside, version};
            if (!region.Intersects(query))
                return SizeEnvelope{outside, outside, version};
            return SizeEnvelope{std::min(inside, outside), std::max(inside, outside), version};
        };
    }

    template <int dim>
    SizeField<dim> MinimumSizeField(std::vector<SizeField<dim>> providers, uint64_t version)
    {
        DNDS_check_throw_info(!providers.empty(), "minimum size field has no providers");
        for (const auto &provider : providers)
            DNDS_check_throw_info(provider, "empty size provider");
        return [providers = std::move(providers), version](const Box<dim> &query)
        {
            SizeEnvelope result{std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity(), version};
            for (const auto &provider : providers)
            {
                const auto bounds = provider(query);
                DNDS_check_throw_info(bounds.lower > 0 && bounds.upper >= bounds.lower && std::isfinite(bounds.upper), "invalid size provider envelope");
                result.lower = std::min(result.lower, bounds.lower);
                result.upper = std::min(result.upper, bounds.upper);
            }
            return result;
        };
    }

    struct SizeUpdateSettings
    {
        double minimumSide = 0;
        unsigned maximumLevel = 0;
        bool allowCoarsening = true;
        /// With redistribution the provider must be available on every new
        /// owner and a full scan overrides this flag.
        bool fullScan = true;
        unsigned balanceRoundLimit = 0;
        bool redistributeRefinement = false;
        DyadicTree::BalanceMode balanceMode = DyadicTree::BalanceMode::Face;
    };

    struct SizeUpdateCounters
    {
        uint64_t localScannedLeaves = 0, localProviderCalls = 0;
        unsigned refinementRounds = 0, coarseningRounds = 0;
        DyadicTree::BalanceCounters balance;
        Setup::ExchangeCounters coarseningExchange;
        Setup::ExchangeCounters migration;
        uint64_t peakLocalLeaves = 0;
    };

    namespace SizeDetail
    {
        inline void Accumulate(DyadicTree::TreeQueryCounters &to, const DyadicTree::TreeQueryCounters &from)
        {
            to.routeNodeVisits += from.routeNodeVisits;
            to.localNodeVisits += from.localNodeVisits;
            to.servedQueries += from.servedQueries;
            to.exchange += from.exchange;
        }

        /// Validate the requested depth and floor independently of the current
        /// leaves. The analytic provider may coarsen a finer source tree.
        template <int dim>
        void ValidateLimits(const DyadicTree::DistributedDyadicTree<dim> &tree, const CartesianRoot<dim> &root,
                            const SizeUpdateSettings &settings)
        {
            DNDS_check_throw_info(unsigned(settings.balanceMode) >= 1 && unsigned(settings.balanceMode) <= 3,
                                  "invalid size update balance connectivity");
            DNDS_check_throw_info(std::isfinite(settings.minimumSide) && settings.minimumSide > 0 &&
                                      settings.maximumLevel <= tree.Topology().Height(),
                                  "invalid size update limits");
            DNDS_check_throw_info(std::ldexp(root.side, -int(settings.maximumLevel)) >= settings.minimumSide,
                                  "maximum level violates BG side floor");
        }

        template <int dim>
        void ValidateLeafLevels(const DyadicTree::DistributedDyadicTree<dim> &tree, unsigned maximumLevel)
        {
            for (index row = 0; row < tree.OwnedCount(); ++row)
                DNDS_check_throw_info(tree.OwnedNode(row).level <= maximumLevel,
                                      "BG tree exceeds admitted depth");
        }

        /// Collective. Reject parents that balance would immediately split.
        template <int dim>
        DyadicTree::DistributedDyadicTree<dim> Coarsen(const DyadicTree::DistributedDyadicTree<dim> &tree,
                                                       std::vector<uint8_t> &eligible, const SizeUpdateSettings &settings,
                                                       SizeUpdateCounters &measured)
        {
            std::vector<DyadicTree::DyadicNodeKey<dim>> parents;
            std::map<DyadicTree::DyadicNodeKey<dim>, size_t> parentIndices;
            const auto context = tree.Context();
            context->LocalStage([&]
                                {
                for (index row = 0; row < tree.OwnedCount(); ++row)
                    if (eligible[size_t(row)])
                    {
                        const auto parent = *tree.Topology().Parent(tree.OwnedNode(row));
                        if (parentIndices.emplace(parent, parents.size()).second)
                            parents.push_back(parent);
                    } });
            const auto neighbors = tree.BoundaryLeafNeighbors(parents, settings.balanceMode);
            Accumulate(measured.balance.queries, neighbors.counters);
            context->LocalStage([&]
                                {
                const auto read = neighbors.leaves.Read();
                std::vector<uint8_t> compatible(parents.size(), 1);
                for (size_t query = 0; query < parents.size(); ++query)
                    for (const auto &neighbor : read.View()[index(query)])
                        if (neighbor.key.level > parents[query].level + 1)
                            compatible[query] = 0;
                for (index row = 0; row < tree.OwnedCount(); ++row)
                    if (eligible[size_t(row)])
                    {
                        const auto parent = *tree.Topology().Parent(tree.OwnedNode(row));
                        eligible[size_t(row)] = compatible[parentIndices.at(parent)];
                    } });
            return tree.CoarsenOwned(eligible, nullptr, &measured.coarseningExchange);
        }

        /// Collective if redistribution is enabled. Count both peak populations.
        template <int dim>
        void AfterRefinement(DyadicTree::DistributedDyadicTree<dim> &tree, const SizeUpdateSettings &settings,
                             SizeUpdateCounters &measured)
        {
            measured.peakLocalLeaves = std::max(measured.peakLocalLeaves, uint64_t(tree.OwnedCount()));
            if (!settings.redistributeRefinement)
                return;
            std::vector<double> weights;
            tree.Context()->LocalStage([&]
                                       { weights.assign(size_t(tree.OwnedCount()), 1.); });
            tree = tree.Repartition(tree.WeightedCuts(weights), nullptr, &measured.migration);
            measured.peakLocalLeaves = std::max(measured.peakLocalLeaves, uint64_t(tree.OwnedCount()));
        }

        /// Collective. Preserve the coarsening admission queries in the totals.
        template <int dim>
        void FinishBalance(DyadicTree::DistributedDyadicTree<dim> &tree, const SizeUpdateSettings &settings,
                           SizeUpdateCounters &measured)
        {
            const auto admission = measured.balance.queries;
            tree = tree.Balance(settings.balanceMode, settings.balanceRoundLimit, &measured.balance, settings.redistributeRefinement);
            Accumulate(measured.balance.queries, admission);
            measured.migration += measured.balance.migration;
            measured.peakLocalLeaves = std::max(measured.peakLocalLeaves, measured.balance.peakLocalLeaves);
            tree.Context()->LocalStage([&]
                                       { ValidateLeafLevels(tree, settings.maximumLevel); });
        }
    }

    /// Matching collective. With retained placement each owner must supply
    /// dirty support for every changed leaf and candidate parent it evaluates.
    /// Redistribution uses a full scan because children can acquire new owners.
    /// All modes scan local rows and perform complete balance scans.
    template <int dim>
    DyadicTree::DistributedDyadicTree<dim> PrepareSizeUpdate(
        DyadicTree::DistributedDyadicTree<dim> tree, const CartesianRoot<dim> &root,
        const SizeField<dim> &field, uint64_t providerVersion, const SizeUpdateSettings &settings,
        const std::vector<Box<dim>> &dirty = {}, SizeUpdateCounters *counters = nullptr,
        const std::function<bool(const DyadicTree::DyadicNodeKey<dim> &)> &coarseningAllowed = {})
    {
        const auto context = tree.Context();
        Setup::AgreeControl(context, std::array<uint64_t, 9>{dim, tree.Generation(), providerVersion,
                                                             settings.maximumLevel, settings.allowCoarsening, settings.fullScan, settings.balanceRoundLimit, settings.redistributeRefinement, uint64_t(settings.balanceMode)});
        double floor = settings.minimumSide;
        const auto minFloor = MPI::AllreduceValue<MPI::Reduction::Min>(floor, context->Communicator());
        const auto maxFloor = MPI::AllreduceValue<MPI::Reduction::Max>(floor, context->Communicator());
        context->LocalStage([&]
                            {
            SizeDetail::ValidateLimits(tree, root, settings);
            DNDS_check_throw_info(field && minFloor == maxFloor, "invalid size provider or inconsistent floor");
            for (const auto &box : dirty)
                for (int axis = 0; axis < dim; ++axis)
                    DNDS_check_throw_info(std::isfinite(box.lower[axis]) && std::isfinite(box.upper[axis]) && box.lower[axis] <= box.upper[axis], "invalid dirty size region"); });
        AgreeRoot(context, root);
        const RootQueryGeometry<dim> geometry(root, tree.Topology().Height());
        const auto worldBounds = [&](const DyadicTree::DyadicNodeKey<dim> &key)
        {
            const auto enclosure = geometry.CellBounds(key);
            Box<dim> box;
            std::copy_n(enclosure.lower.data(), dim, box.lower.begin());
            std::copy_n(enclosure.upper.data(), dim, box.upper.begin());
            return box;
        };
        SizeUpdateCounters measured;
        measured.peakLocalLeaves = uint64_t(tree.OwnedCount());
        auto affected = [&](const Box<dim> &box)
        {
            if (settings.fullScan || settings.redistributeRefinement)
                return true;
            return std::any_of(dirty.begin(), dirty.end(), [&](const auto &region)
                               { return region.Intersects(box); });
        };
        auto evaluate = [&](const Box<dim> &box)
        {
            ++measured.localProviderCalls;
            const auto result = field(box);
            DNDS_check_throw_info(result.version == providerVersion && result.lower >= floor &&
                                      result.upper >= result.lower && std::isfinite(result.upper),
                                  "size provider version/bounds/floor contract failed");
            return result;
        };
        // First release obsolete refinement. Every sibling contributes an
        // eligibility vote; cross-rank families use the tree's bounded protocol.
        if (settings.allowCoarsening)
            for (unsigned round = 0; round <= tree.Topology().Height(); ++round)
            {
                std::vector<uint8_t> eligible;
                context->LocalStage([&]
                                    {
                    eligible.assign(size_t(tree.OwnedCount()), 0);
                    for (index row = 0; row < tree.OwnedCount(); ++row)
                    {
                        ++measured.localScannedLeaves;
                        const auto parent = tree.Topology().Parent(tree.OwnedNode(row));
                        if (!parent) continue;
                        const auto box = worldBounds(*parent);
                        if (!affected(box) || (coarseningAllowed && !coarseningAllowed(*parent))) continue;
                        eligible[size_t(row)] = std::ldexp(root.side, -int(parent->level)) <= evaluate(box).lower;
                    } });
                auto next = SizeDetail::Coarsen(tree, eligible, settings, measured);
                if (next.Generation() == tree.Generation())
                    break;
                ++measured.coarseningRounds;
                tree = std::move(next);
            }
        for (unsigned round = 0; round <= tree.Topology().Height(); ++round)
        {
            std::vector<uint8_t> refine;
            context->LocalStage([&]
                                {
                refine.assign(size_t(tree.OwnedCount()), 0);
                for (index row = 0; row < tree.OwnedCount(); ++row)
                {
                    ++measured.localScannedLeaves;
                    const auto node = tree.OwnedNode(row);
                    const auto box = worldBounds(node);
                    if (!affected(box)) continue;
                    if (std::ldexp(root.side, -int(node.level)) > evaluate(box).lower)
                    {
                        DNDS_check_throw_info(node.level < settings.maximumLevel, "requested BG size cannot satisfy depth and floor simultaneously");
                        refine[size_t(row)] = 1;
                    }
                } });
            auto next = tree.RefineOwned(refine);
            if (next.Generation() == tree.Generation())
                break;
            ++measured.refinementRounds;
            tree = std::move(next);
            SizeDetail::AfterRefinement(tree, settings, measured);
        }
        SizeDetail::FinishBalance(tree, settings, measured);
        if (counters)
            *counters = measured;
        return tree;
    }

    /// Distributed initialization from a single root. Repartition after every
    /// refinement/balance round, so no rank first constructs the entire final
    /// tree. With unit leaf weights, an expansion has at most 2^dim times the
    /// previous ceil(N/P) leaves per rank (plus initial constant-sized root).
    /// The callback must already cover every visited query on its current
    /// owner. The initial analytic primitives meet this contract. A static
    /// partition-local FG cache alone does not: it needs a collective support
    /// preparation service before it can be used across changing owners.
    template <int dim>
    DyadicTree::DistributedDyadicTree<dim> InitializeTree(
        std::shared_ptr<Runtime::CommunicationContext> context, unsigned height,
        DyadicTree::SfcOrdering ordering, const CartesianRoot<dim> &root,
        const SizeField<dim> &field, uint64_t providerVersion, SizeUpdateSettings settings,
        SizeUpdateCounters *counters = nullptr)
    {
        settings.allowCoarsening = false;
        settings.fullScan = true;
        settings.redistributeRefinement = true;
        auto tree = DyadicTree::DistributedDyadicTree<dim>::Uniform(context, height, 0, ordering);
        return PrepareSizeUpdate<dim>(std::move(tree), root, field, providerVersion, settings, {}, counters);
    }
}
