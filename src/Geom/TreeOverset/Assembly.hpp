#pragma once

#include "SupportBoundary.hpp"
#include "DistanceStack.hpp"
#include "BackgroundLifetime.hpp"
#include "SharedNodePolicy.hpp"
#include "Handoff.hpp"
#include "DNDS/Core/OMP.hpp"
#include <map>
#include <chrono>

namespace DNDS::Geom::TreeOverset
{
    struct AssemblyMargins
    {
        std::vector<real> displacement;
        real overlap = 0, clearance = 0;
        unsigned surfaceDepth = 6;
        ForegroundPolicy foregroundPolicy = ForegroundPolicy::SharedQ1Boundary;
        /// Minimum number of published active intervals before optional re-holing.
        uint32_t backgroundMinActiveIntervals = 0;
        /// Shared-Q1 selection consumes the base labels. Build A erosion only when requested.
        bool buildErodedPermission = true;
        bool eagerTraceExchange = false;
        HandoffSettings handoff{};
        /// Uncontested owners need no Q1 comparison. Diagnostics may request
        /// the otherwise unused distance field and eroded permissions.
        bool retainUncontestedTrace = true;

        real GuardRadius(size_t body) const
        {
            return ForegroundGuardRadius(foregroundPolicy, displacement.at(body), clearance);
        }

        real SupportRadius(size_t body) const
        {
            return std::max(CoverageRadius(body), GuardRadius(body));
        }

        real CoverageRadius(size_t body) const
        {
            return ElementsGeometry::NonnegativeSumUpper(overlap, displacement.at(body));
        }
        void Validate() const
        {
            handoff.Validate();
            DNDS_check_throw_info(!handoff.Enabled() || foregroundPolicy == ForegroundPolicy::SharedQ1Boundary,
                                  "competition requires repaired foreground policy B");
            DNDS_check_throw_info(std::isfinite(overlap) && overlap >= 0 && std::isfinite(clearance) && clearance >= 0,
                                  "overset margins must be finite and nonnegative");
            DNDS_check_throw_info(surfaceDepth <= 16, "invalid mapped face subdivision depth");
            DNDS_check_throw_info(foregroundPolicy == ForegroundPolicy::Staircase || foregroundPolicy == ForegroundPolicy::SharedQ1Nodes || foregroundPolicy == ForegroundPolicy::SharedQ1Boundary, "invalid foreground hole policy");
            for (size_t body = 0; body < displacement.size(); ++body)
                (void)CoverageRadius(body);
        }
    };

    struct AssemblyCounters : SupportCounters
    {
        uint64_t pointTests = 0, reservationTests = 0, guardTests = 0;
        uint64_t reusedCornerSamples = 0, peakPredicateCache = 0;
        uint64_t pointBoxRejects = 0, reservationBoxRejects = 0, posedBounds = 0, preparedSimplexes = 0;
        uint64_t preparedMapped = 0;
        SurfaceCounters surface;
        uint64_t mappedExclusionBoxes = 0, unresolvedPointTests = 0, conservativeReservations = 0;
        uint64_t gapPairs = 0, gapErasedLeaves = 0, stackEntries = 0;
        uint64_t gapCandidatePairs = 0, gapDistanceRejects = 0;
        bool gapLayoutReused = false;
        /// Local phase wall time ends before collective error agreement. It
        /// observes setup work and is never a geometry or policy input.
        real localModeratorSeconds = 0, localCoverSeconds = 0;
        uint64_t activeForeground = 0, activeBackground = 0, heldActiveBackground = 0;
        uint64_t gapSentBytes = 0, gapReceivedBytes = 0;
        uint64_t voteSentBytes = 0, voteReceivedBytes = 0;
        uint64_t activeSentBytes = 0, activeReceivedBytes = 0;
        DyadicTree::TreeQueryCounters gapQueries;
        NodePolicyCounters nodes;
        HandoffCounters handoff;
    };

    /// Immutable reference-time assembly. Its guarantees during motion are
    /// conditional on forward/inverse displacement admission against Margins;
    /// this type does not infer a continuous-path bound from endpoint samples.
    template <int dim>
    class Assembly
    {
        struct GapNeighborhood
        {
            std::vector<size_t> offsets;
            // Nonnegative local base row or (-1 - remote payload row).
            std::vector<index> rows;
            std::optional<Runtime::RowTransferPlan> route;
            uint64_t candidates = 0, rejects = 0;
        };
        struct State
        {
            SpatialOverlay<dim> overlay;
            AssemblyMargins margins;
            std::shared_ptr<const FittedSurface<dim>> regions;
            Runtime::Array<int64_t> base, permission, holeWitness;
            Runtime::Array<uint8_t> foregroundActive, backgroundActive, supportActive;
            std::optional<Runtime::Array<uint32_t>> backgroundAge;
            std::optional<Runtime::Array<int64_t>> geometricWitness;
            std::vector<LeafDecision> decisions;
            std::vector<size_t> deferredForeground, repeatedDeferredForeground;
            std::vector<std::vector<BodyDistanceStack<dim>>> stack;
            std::shared_ptr<const GapNeighborhood> gap;
            std::shared_ptr<const typename SharedDistanceField<dim>::Layout> traceLayout;
            AssemblyCounters counters;
            State(SpatialOverlay<dim> source, AssemblyMargins settings)
                : overlay(std::move(source)), margins(std::move(settings)) {}
        };
        std::shared_ptr<const State> _state;
        explicit Assembly(std::shared_ptr<const State> state) : _state(std::move(state)) {}

        template <class T>
        static Runtime::Array<T> Filled(size_t count, T value)
        {
            return Runtime::BuildArrayRows<T>(count, [](size_t)
                                              { return size_t(1); }, [&](size_t, auto out)
                                              { out[0] = value; }, 1);
        }
        static std::pair<uint64_t, uint64_t> TransferBytes(const Runtime::RowTransferPlan &route, size_t width)
        {
            const MPIInfo mpi(route.Communicator());
            uint64_t sent = 0, received = 0;
            for (int peer = 0; peer < mpi.size; ++peer)
                if (peer != mpi.rank)
                {
                    sent += route.SendRows()[size_t(peer)].size() * width;
                    received += route.ReceiveRows()[size_t(peer)].size() * width;
                }
            return {sent, received};
        }

    public:
        /// BG_ONLY and multiply reserved both forbid FG; keeping their base
        /// labels distinct makes wall-reservation evidence directly inspectable.
        static constexpr int64_t BackgroundOnly = -1, MultiplyReserved = -2;

        /// Wall-first plurality of same-corner nominal-distance winners.
        /// Point ties use body ID. Vote ties prefer a finite common-corner mean,
        /// then body ID. Repaired B uses nodal nominations when all abstain.
        /// Unknown/exterior/solid samples never enter finite score arithmetic.
        static int64_t BaseLabelFromCornerVotes(const std::map<uint32_t, BodyDistanceStack<dim>> &stack, bool selfNomination = false)
        {
            return CornerOwner(stack, selfNomination);
        }

    private:
        /// Prepared once per assembly. These buffers never outlive the
        /// stationary transaction or become part of its search cache.
        struct SupportScratch
        {
            std::vector<DyadicTree::LatticeBox<dim>> gapBoxes;
            std::vector<real> coverageRadii;
        };

        static index SupportPartitions(index count)
        {
            if (dim == 2 || count < 4096)
                return 1;
            return std::min<index>(OMP::DistributedThreads(), count / 512);
        }

        /// The moderator reuses material-frame inversions at shared corners.
        /// Only this bounded scratch table owns prepared predicates. A cache
        /// eviction merely recomputes the same represented point.
        DNDS_LOCAL_OPERATOR static void SampleModerator(State &result, SupportScratch &scratch, bool buildGap,
                                                        bool reuseGap, bool needTrace)
        {
            const auto &overlay = result.overlay;
            const auto &tree = overlay.Tree();
            const auto &margins = result.margins;
            const auto &regions = *result.regions;
            auto &cost = result.counters;
            cost.surface = regions.Counters();
            cost.reservationTests = cost.surface.faceBoxTests;
            cost.posedBounds = overlay.HandleCount();
            for (size_t body = 0; body < margins.displacement.size(); ++body)
                scratch.coverageRadii.push_back(margins.CoverageRadius(body));
            if (!needTrace)
                return;
            result.base = Filled<int64_t>(size_t(tree.OwnedCount()), BackgroundOnly);
            if (buildGap)
                result.permission = Filled<int64_t>(size_t(tree.OwnedCount()), BackgroundOnly);
            result.stack.resize(size_t(tree.OwnedCount()));
            if (buildGap && !reuseGap)
                scratch.gapBoxes.reserve(size_t(tree.OwnedCount()));
            const RootGeometry<dim> world(overlay.Root(), tree.Topology().Height());
            using Corner = std::array<uint32_t, dim>;
            using Point = ElementsGeometry::GeometryPoint;
            struct Entry
            {
                std::optional<ElementsGeometry::PreparedP1Point> predicate;
                std::map<Corner, DistanceSample> samples;
            };
            std::map<index, Entry> cache;
            size_t entries = 0;
            const auto membership = overlay.ReadLeafSupport();
            auto base = result.base.Write();
            for (index leaf = 0; leaf < tree.OwnedCount(); ++leaf)
            {
                const auto key = tree.OwnedNode(leaf);
                const auto box = world.CellBounds(key);
                if (buildGap && !reuseGap)
                    scratch.gapBoxes.push_back(*world.LatticeEnclosure(world.Expand(box, margins.clearance)));
                auto handles = membership.BorrowRow(size_t(leaf));
                if (handles.empty() && regions.Records(leaf).empty())
                    continue;
                std::map<uint32_t, BodyDistanceStack<dim>> stack;
                std::array<Corner, 1u << dim> corners;
                std::vector<Point> points;
                std::array<ElementsGeometry::QueryBox, 1u << dim> sampleBounds;
                points.reserve(corners.size());
                for (unsigned sample = 0; sample < corners.size(); ++sample)
                {
                    corners[sample] = key.anchor;
                    for (int axis = 0; axis < dim; ++axis)
                        if (sample & (1u << axis))
                            corners[sample][axis] += uint32_t(tree.Topology().Side(key));
                    points.push_back(world.ExactSample(key, sample));
                    sampleBounds[sample] = points.back().Bounds();
                }
                for (const auto &side : regions.Records(leaf))
                {
                    auto &body = stack[side.body];
                    body.body = side.body;
                    body.reserved = side.Reserved();
                    for (unsigned i = 0; i < points.size(); ++i)
                        if (regions.Classify(leaf, side, points[i], overlay.Poses()[side.body]) != PhysicalSide::Outside)
                            body.samples[i].tag = DistanceTag::Solid;
                }
                for (index h : handles)
                {
                    const auto cell = overlay.Cell(h);
                    auto &body = stack[cell.body];
                    body.body = cell.body;
                    const auto &bounds = overlay.Bounds()[size_t(h)];
                    ++cost.guardTests;
                    const bool available = world.Intersects(world.Expand(bounds, margins.GuardRadius(cell.body)), box);
                    body.available |= available;
                    if (available && margins.foregroundPolicy == ForegroundPolicy::SharedQ1Boundary)
                        body.selfNomination = std::min(body.selfNomination,
                                                       *std::min_element(cell.distance.begin(), cell.distance.begin() + ElementsGeometry::Capabilities(cell.type).nodes));
                    for (unsigned i = 0; i < points.size(); ++i)
                    {
                        auto &value = body.samples[i];
                        if (value.tag == DistanceTag::Solid || (value.tag == DistanceTag::Finite && value.donorId <= cell.persistentId))
                            continue;
                        if (!world.Intersects(sampleBounds[i], bounds))
                        {
                            ++cost.pointBoxRejects;
                            continue;
                        }
                        if (entries >= 32768 || cache.size() >= 4096)
                        {
                            cache.clear();
                            entries = 0;
                        }
                        auto &entry = cache[h];
                        auto [sample, inserted] = entry.samples.try_emplace(corners[i]);
                        auto &candidate = sample->second;
                        if (inserted)
                        {
                            ++entries;
                            cost.peakPredicateCache = std::max<uint64_t>(cost.peakPredicateCache, cache.size());
                            ++cost.pointTests;
                            if (!entry.predicate)
                            {
                                entry.predicate.emplace(ElementsGeometry::PreparedP1Point::Prepare(cell.Geometry(), overlay.GeometrySettings()));
                                if (ElementsGeometry::Capabilities(cell.type).preparation == ElementsGeometry::P1Backend::Mapped)
                                    ++cost.preparedMapped;
                                else
                                    ++cost.preparedSimplexes;
                            }
                            const auto located = entry.predicate->PointCell(overlay.Poses()[cell.body].Inverse(points[i]));
                            cost.mappedExclusionBoxes += located.exclusionBoxes;
                            if (located.status == ElementsGeometry::QueryStatus::Uncertain)
                            {
                                ++cost.unresolvedPointTests;
                                candidate.tag = DistanceTag::Unresolved;
                            }
                            else if (located.Contained())
                            {
                                candidate.tag = DistanceTag::Finite;
                                candidate.donorId = cell.persistentId;
                                candidate.value = ElementsGeometry::InterpolateScalar(located, cell.distance.data(),
                                                                                      cell.nodalError.data(), located.count, cell.interpolationError, &candidate.nominal);
                            }
                        }
                        else
                            ++cost.reusedCornerSamples;
                        if (candidate.tag == DistanceTag::Finite ||
                            (candidate.tag == DistanceTag::Unresolved && value.tag == DistanceTag::Exterior))
                            value = candidate;
                    }
                }
                base.View()(size_t(leaf), 0) = BaseLabelFromCornerVotes(stack, margins.foregroundPolicy == ForegroundPolicy::SharedQ1Boundary);
                for (const auto &entry : stack)
                    result.stack[size_t(leaf)].push_back(entry.second);
                cost.stackEntries += stack.size();
            }
        }

        static Runtime::Array<uint8_t> ErodePermissions(State &result, const SupportScratch &scratch,
                                                        const Assembly *previous, bool reuseGap)
        {
            const auto &overlay = result.overlay;
            const auto &tree = overlay.Tree();
            const auto context = tree.Context();
            const auto &margins = result.margins;
            Runtime::Array<uint8_t> votes;
            // Read the same unmodified base publication for every gap test.
            // No rank-local erosion order can feed back into another decision.
            if (reuseGap)
                result.gap = previous->_state->gap;
            else
            {
                const auto neighbors = tree.IntersectBoxes(scratch.gapBoxes);
                std::vector<Runtime::RowRequest> requests;
                std::shared_ptr<GapNeighborhood> gap;
                context->LocalStage([&]
                                    {
                gap = std::make_shared<GapNeighborhood>();
                result.counters.gapQueries = neighbors.counters;
                const auto read = neighbors.leaves.Read();
                const RootGeometry<dim> world(overlay.Root(), tree.Topology().Height());
                std::map<std::pair<int, index>, index> remote;
                gap->offsets.push_back(0);
                for (index leaf = 0; leaf < tree.OwnedCount(); ++leaf)
                {
                    for (const auto &neighbor : read.BorrowRow(size_t(leaf)))
                    {
                        ++gap->candidates;
                        if (!world.WithinDistance(tree.OwnedNode(leaf), neighbor.key, margins.clearance))
                        {
                            ++gap->rejects;
                            continue;
                        }
                        if (neighbor.owner == tree.Rank()) gap->rows.push_back(neighbor.local);
                        else
                        {
                            const auto [it, inserted] = remote.try_emplace(std::make_pair(neighbor.owner, neighbor.local), index(requests.size()));
                            if (inserted) requests.push_back({neighbor.owner, neighbor.local, it->second});
                            gap->rows.push_back(-1 - it->second);
                        }
                    }
                    gap->offsets.push_back(gap->rows.size());
                } });
                gap->route.emplace(context, tree.OwnedCount(), index(requests.size()), requests);
                result.gap = std::move(gap);
            }
            const auto &gap = *result.gap;
            result.counters.gapLayoutReused = reuseGap;
            result.counters.gapPairs = gap.rows.size();
            result.counters.gapCandidatePairs = gap.candidates;
            result.counters.gapDistanceRejects = gap.rejects;
            const auto &gapRoute = *gap.route;
            const Runtime::PayloadPlan gapPayload(gapRoute, result.base.Layout(), Runtime::ElementSchema::Arithmetic<int64_t>());
            Runtime::Array<int64_t> gapValues;
            context->LocalStage([&]
                                { gapValues = Runtime::Array<int64_t>(gapPayload.DestinationLayout()); });
            auto gapBinding = gapPayload.Bind(result.base, gapValues);
            auto gapOperation = gapBinding.Begin();
            gapOperation.Wait();
            context->LocalStage([&]
                                {
            std::tie(result.counters.gapSentBytes, result.counters.gapReceivedBytes) = TransferBytes(gapRoute, sizeof(int64_t));
            const auto base = result.base.Read(), neighbor = gapValues.Read();
            auto permission = result.permission.Write();
            for (index leaf = 0; leaf < tree.OwnedCount(); ++leaf)
            {
                const auto label = base.View()(size_t(leaf), 0);
                bool conflict = false;
                if (label >= 0)
                    for (size_t row = gap.offsets[size_t(leaf)]; row < gap.offsets[size_t(leaf) + 1]; ++row)
                    {
                        const auto ref = gap.rows[row];
                        const auto other = ref >= 0 ? base.View()(size_t(ref), 0) : neighbor.View()(size_t(-1 - ref), 0);
                        if (other >= 0 && other != label)
                        {
                            conflict = true;
                            break;
                        }
                    }
                permission.View()(size_t(leaf), 0) = conflict ? BackgroundOnly : label;
                result.counters.gapErasedLeaves += conflict;
            }
            if (margins.foregroundPolicy == ForegroundPolicy::Staircase)
            {
                votes = Filled<uint8_t>(overlay.HandleCount(), 1);
                auto write = votes.Write();
                const RootGeometry<dim> world(overlay.Root(), tree.Topology().Height());
                overlay.VisitSupport([&](index leaf, index h)
                {
                    const auto body = overlay.Body(h);
                    ++result.counters.guardTests;
                    if (permission.View()(size_t(leaf), 0) != int64_t(body) &&
                        world.Intersects(world.Expand(overlay.Bounds()[size_t(h)], margins.GuardRadius(body)),
                                         world.CellBounds(tree.OwnedNode(leaf))))
                        write.View()(size_t(h), 0) = 0;
                });
                result.foregroundActive = Runtime::BuildArrayRows<uint8_t>(overlay.Owned().size(), [](size_t) { return 1; },
                    [&](size_t i, auto row) { row[0] = write.View()(i, 0); }, 1);
            } });
            return votes;
        }

        static void SelectStaircase(State &result, const Runtime::Array<uint8_t> &votes)
        {
            const auto &overlay = result.overlay;
            const auto voteRoute = overlay.SourceToGeometry().Reverse();
            const Runtime::PayloadPlan votePayload(voteRoute, votes.Layout(), Runtime::ElementSchema::Arithmetic<uint8_t>());
            auto voteBinding = votePayload.Bind(votes, result.foregroundActive, Runtime::Reducer::Builtin<uint8_t>(Runtime::Reduction::Min));
            auto voteOperation = voteBinding.Begin();
            voteOperation.Wait();
            std::tie(result.counters.voteSentBytes, result.counters.voteReceivedBytes) = TransferBytes(voteRoute, 1);
        }

        static void ScatterActivity(State &result)
        {
            const auto &overlay = result.overlay;
            overlay.Tree().Context()->LocalStage([&]
                                                 {
                const auto read = result.foregroundActive.Read();
                for (size_t row = 0; row < overlay.Owned().size(); ++row)
                    result.counters.activeForeground += read.View()(row, 0) != 0; });
            result.supportActive = SupportBoundary<dim>::Publish(overlay, *result.regions, result.foregroundActive, result.counters);
        }

        struct HoleDecision
        {
            int64_t geometric = BackgroundOnly;
            int64_t published = BackgroundOnly;
            uint32_t nextAge = 0;
            CompetitionRisk risk = CompetitionRisk::None;
        };

        /// Loss of coverage activates immediately. A solid-only certificate
        /// takes precedence over both competition and minimum lifetime.
        template <class Assess>
        static HoleDecision DecideHole(const std::vector<typename SupportBoundary<dim>::Candidate> &cover,
                                       uint32_t age, uint32_t lifetime, CompetitionMode mode, Assess assess)
        {
            HoleDecision decision;
            const bool young = age && age < lifetime;
            for (const auto &c : cover)
                if (c.solidOnly)
                {
                    decision.geometric = decision.published = int64_t(c.body);
                    return decision;
                }
            for (const auto &c : cover)
            {
                if (!c.witness || c.blocked)
                    continue;
                if (decision.geometric == BackgroundOnly)
                    decision.geometric = int64_t(c.body);
                decision.risk = mode == CompetitionMode::Disabled ? CompetitionRisk::None : assess(c.body);
                if (young || (decision.risk != CompetitionRisk::None && mode == CompetitionMode::Suppress))
                    continue;
                decision.published = int64_t(c.body);
                break;
            }
            if (decision.published == BackgroundOnly)
                decision.nextAge = age >= lifetime ? lifetime : age + 1;
            return decision;
        }

        static void AccumulateCover(AssemblyCounters &total, const AssemblyCounters &part)
        {
            total.Add(part);
            total.handoff.atRiskBackground += part.handoff.atRiskBackground;
            total.handoff.missingBounds += part.handoff.missingBounds;
            total.handoff.suppressedBackground += part.handoff.suppressedBackground;
            total.heldActiveBackground += part.heldActiveBackground;
            total.activeBackground += part.activeBackground;
        }

        static void CertifyBackground(State &result, SupportScratch &scratch,
                                      const std::optional<Runtime::Array<uint32_t>> &priorAges)
        {
            const auto &overlay = result.overlay;
            const auto &margins = result.margins;
            const auto &tree = overlay.Tree();
            const auto lifetime = margins.backgroundMinActiveIntervals;
            std::tie(result.counters.activeSentBytes, result.counters.activeReceivedBytes) = TransferBytes(overlay.SourceToGeometry(), 2);
            if (!result.regions->NativeTopology())
            {
                const auto [sent, received] = TransferBytes(overlay.SourceToGeometry(), 1);
                result.counters.activeSentBytes += sent + received;
                result.counters.activeReceivedBytes += sent + received;
            }
            result.backgroundActive = Filled<uint8_t>(size_t(tree.OwnedCount()), 1);
            const auto localStart = std::chrono::steady_clock::now();
            result.holeWitness = Filled<int64_t>(size_t(tree.OwnedCount()), BackgroundOnly);
            std::optional<Runtime::Array<uint32_t>::ReadLease> ages;
            std::optional<Runtime::Array<uint32_t>::WriteLease> nextAges;
            std::optional<Runtime::Array<int64_t>::WriteLease> geometric;
            if (priorAges)
                ages.emplace(priorAges->Read());
            if (lifetime)
            {
                result.backgroundAge.emplace(Runtime::RowLayout::Dense(size_t(tree.OwnedCount()), 1));
                nextAges.emplace(result.backgroundAge->Write());
            }
            if (lifetime || margins.handoff.mode == CompetitionMode::Suppress)
            {
                result.geometricWitness = Filled<int64_t>(size_t(tree.OwnedCount()), BackgroundOnly);
                geometric.emplace(result.geometricWitness->Write());
            }
            const auto membership = overlay.ReadLeafSupport();
            const auto active = result.supportActive.Read();
            auto bg = result.backgroundActive.Write();
            auto witness = result.holeWitness.Write();
            const RootGeometry<dim> world(overlay.Root(), tree.Topology().Height());
            const index count = tree.OwnedCount();
            const index parts = SupportPartitions(count);
            const auto solve = [&](index first, index end, AssemblyCounters &counters)
            {
                std::vector<typename SupportBoundary<dim>::Candidate> cover;
                for (index leaf = first; leaf < end; ++leaf)
                {
                    const auto handles = membership.BorrowRow(size_t(leaf));
                    SupportBoundary<dim>::Evaluate(overlay, *result.regions, world, leaf, handles, active.View(),
                                                   scratch.coverageRadii, margins.surfaceDepth, cover, counters);
                    const uint32_t age = ages ? ages->View()(leaf, 0) : 0;
                    const auto decision = DecideHole(cover, age, lifetime, margins.handoff.mode, [&](uint32_t body)
                                                     {
                        if (margins.displacement.size() == 1) return CompetitionRisk::None;
                        return AssessCompetition(result.stack[size_t(leaf)], world.CellBounds(tree.OwnedNode(leaf)), body,
                                                 margins.displacement, margins.handoff.nextGapError); });
                    const bool enabled = decision.published == BackgroundOnly;
                    bg.View()(leaf, 0) = enabled;
                    witness.View()(leaf, 0) = decision.published;
                    if (geometric)
                        geometric->View()(leaf, 0) = decision.geometric;
                    if (nextAges)
                        nextAges->View()(leaf, 0) = decision.nextAge;
                    const bool atRisk = decision.risk != CompetitionRisk::None;
                    const bool suppressed = enabled && atRisk && margins.handoff.mode == CompetitionMode::Suppress;
                    counters.handoff.atRiskBackground += atRisk;
                    counters.handoff.missingBounds += decision.risk == CompetitionRisk::Unknown;
                    counters.handoff.suppressedBackground += suppressed;
                    counters.heldActiveBackground += enabled && !suppressed && decision.geometric != BackgroundOnly;
                    counters.activeBackground += enabled;
                }
            };
            if (parts == 1)
                solve(0, count, result.counters);
            else
            {
                constexpr index block = 256;
                std::vector<AssemblyCounters> contributions(static_cast<size_t>(parts));
                OMP::ForSetupRows(0, parts, [&](index part)
                                  {
                    AssemblyCounters local;
                    for (index begin = part * block; begin < count; begin += parts * block)
                        solve(begin, std::min(count, begin + block), local);
                    contributions[part] = local; });
                for (const auto &local : contributions)
                    AccumulateCover(result.counters, local);
            }
            result.counters.localCoverSeconds = std::chrono::duration<real>(std::chrono::steady_clock::now() - localStart).count();
        }

    public:
        /// Accepted history in this overlay's ownership. The reader must
        /// perform a distributed identity join, including any new SFC cuts.
        /// Replay can only suppress
        /// selected FG rows and must reproduce all BG certificates and ages.
        struct AcceptedMask
        {
            std::vector<uint8_t> foreground, background;
            std::vector<uint32_t> age;
        };
        using RestoreMask = std::function<AcceptedMask(const SpatialOverlay<dim> &)>;

        /// Optional read-only local phase observer. Every rank supplies the
        /// same presence/absence and drains it at each matching phase boundary.
        /// It may record timings or inject a coherent preparation rejection;
        /// it must not enter collectives or mutate source publications.
        static Assembly Prepare(SpatialOverlay<dim> overlay, AssemblyMargins margins,
                                const std::function<void(const char *)> &checkpoint = {}, const Assembly *previous = nullptr,
                                bool reuseSearchCache = true, const RestoreMask &restore = {},
                                const std::vector<Runtime::RowTransferPlan> &foregroundMigration = {},
                                OptionalRef<const Cartesian::CartesianCellSpace<dim>> cells = {})
        {
            const auto &tree = overlay.Tree();
            const auto context = tree.Context();
            Setup::AgreeControl(context, std::array<uint64_t, 2>{bool(restore), foregroundMigration.size()});
            DNDS_check_throw_info(!restore || !previous, "cannot replay an assembly and advance it simultaneously");
            const bool sameTree = reuseSearchCache && previous && tree.PublicationIdentity() == previous->Overlay().Tree().PublicationIdentity();
            const bool buildGap = margins.foregroundPolicy == ForegroundPolicy::Staircase || margins.buildErodedPermission;
            const bool reuseGap = buildGap && sameTree && previous->_state->gap &&
                                  overlay.Root().origin == previous->Overlay().Root().origin && overlay.Root().axes == previous->Overlay().Root().axes &&
                                  overlay.Root().side == previous->Overlay().Root().side && margins.clearance == previous->Margins().clearance;
            Setup::AgreeControl(context, std::array<uint64_t, 7>{reuseGap, buildGap, margins.eagerTraceExchange,
                                                                 uint64_t(margins.handoff.mode), margins.handoff.nextGapError.has_value(),
                                                                 RealBits(margins.handoff.nextGapError.value_or(0)), bool(margins.handoff.additionalSites)});
            Setup::AgreeControl(context, std::array<uint64_t, 8>{overlay.Revision(), margins.displacement.size(), margins.surfaceDepth, dim, bool(checkpoint), uint64_t(margins.foregroundPolicy), margins.backgroundMinActiveIntervals, bool(previous)});
            auto check = [&](const char *phase)
            {
                if (checkpoint)
                    context->LocalStage([&]
                                        { checkpoint(phase); });
            };
            Setup::ControlRecord controls;
            context->LocalStage([&]
                                {
                margins.Validate();
                DNDS_check_throw_info(margins.displacement.size() == overlay.Padding().size(), "body margin/support count mismatch");
                controls.Append(RealBits(margins.overlap));
                controls.Append(RealBits(margins.clearance));
                for (size_t body = 0; body < margins.displacement.size(); ++body)
                {
                    DNDS_check_throw_info(overlay.Padding()[body] >= margins.SupportRadius(body), "overlay padding is smaller than motion/overlap/guard contract");
                    controls.Append(RealBits(margins.displacement[body]));
                } });
            controls.Append(margins.retainUncontestedTrace);
            controls.Append(bool(cells));
            controls.Agree(context);
            const auto lifetime = margins.backgroundMinActiveIntervals;
            std::optional<Runtime::Array<uint32_t>> priorAges;
            if (lifetime && previous)
            {
                const auto &old = previous->Overlay();
                context->Preflight(old.Tree().Context()->SharesResource(*context) &&
                                       old.Tree().Topology().Height() == tree.Topology().Height() && old.Tree().Codec().Ordering() == tree.Codec().Ordering() &&
                                       old.Root().origin == overlay.Root().origin && old.Root().axes == overlay.Root().axes && old.Root().side == overlay.Root().side,
                                   "BG lifetime history requires the same tree frame, lattice, curve and communicator");
                Runtime::Array<uint32_t> prior;
                context->LocalStage([&]
                                    {
                    if (previous->_state->backgroundAge)
                        prior = *previous->_state->backgroundAge;
                    else
                    {
                        const auto active = previous->ReadBackgroundActive();
                        prior = Runtime::BuildArrayRows<uint32_t>(size_t(old.Tree().OwnedCount()), [](size_t) { return 1; },
                            [&](size_t i, auto out) { out[0] = active.View()(i, 0); }, 1);
                    } });
                priorAges = MatchBackgroundAges(old.Tree(), prior, tree);
            }
            std::shared_ptr<State> result;
            // A single real body has no competing guard or foreign solid.
            // Omit only unused Q1 traces. Masks, handoff and the certificate
            // below remain identical for all numbers of active parents.
            const bool needTrace = buildGap || margins.retainUncontestedTrace || margins.displacement.size() != 1;
            auto regions = FittedSurface<dim>::Build(overlay, margins.displacement, margins.overlap, margins.surfaceDepth, cells);
            SupportScratch scratch;
            context->LocalStage([&]
                                {
                result = std::make_shared<State>(overlay, margins);
                const auto start = std::chrono::steady_clock::now();
                result->regions = std::move(regions);
                SampleModerator(*result, scratch, buildGap, reuseGap, needTrace);
                result->counters.localModeratorSeconds = std::chrono::duration<real>(std::chrono::steady_clock::now() - start).count(); });
            check("moderator");
            std::optional<SharedDistanceField<dim>> sharedField;
            if (needTrace && margins.foregroundPolicy != ForegroundPolicy::Staircase)
            {
                sharedField = SharedDistanceField<dim>::BuildImpl(tree, overlay.Root(), result->stack, 1, overlay.Revision(),
                                                                  sameTree ? previous->_state->traceLayout : nullptr, margins.eagerTraceExchange, std::cref(result->base));
                result->traceLayout = sharedField->SearchLayout();
                result->counters.nodes.field = sharedField->Counters();
                if (margins.foregroundPolicy == ForegroundPolicy::SharedQ1Boundary)
                    context->LocalStage([&]
                                        {
                        result->decisions.reserve(sharedField->Owned().size());
                        for (const auto &row : sharedField->Owned())
                            result->decisions.push_back(sharedField->Categorical(row) ? LeafDecision::Categorical : LeafDecision::FiniteGap); });
                check("shared-trace");
            }
            Runtime::Array<uint8_t> votes;
            if (buildGap)
                votes = ErodePermissions(*result, scratch, previous, reuseGap);
            check("permission-gap");
            if (!needTrace)
                context->LocalStage([&]
                                    {
                    result->foregroundActive = Filled<uint8_t>(overlay.Owned().size(), 1);
                    result->counters.nodes.soleCandidate = overlay.Owned().size(); });
            else if (sharedField)
                result->foregroundActive = SelectSharedNodes(overlay, *sharedField, margins.displacement, margins.clearance,
                                                             result->counters.nodes, margins.foregroundPolicy);
            else
                SelectStaircase(*result, votes);

            if (margins.handoff.Enabled() && previous)
                result->deferredForeground = FilterForegroundGains(previous->Overlay(), previous->_state->foregroundActive,
                                                                   previous->_state->backgroundActive, result->overlay,
                                                                   result->foregroundActive, margins.handoff, result->counters.handoff,
                                                                   ForegroundDeferralHistory{previous->DeferredForegroundRows(), result->repeatedDeferredForeground},
                                                                   foregroundMigration);
            std::optional<AcceptedMask> saved;
            if (restore)
            {
                saved.emplace(restore(overlay));
                context->LocalStage([&]
                                    {
                    DNDS_check_throw_info(saved->foreground.size()==overlay.Owned().size() &&
                                          saved->background.size()==size_t(tree.OwnedCount()) &&
                                          saved->age.size()==(lifetime?saved->background.size():0),
                                          "invalid overset replay shape");
                    auto flags=result->foregroundActive.Write();
                    for (size_t row=0;row<saved->foreground.size();++row)
                    {
                        const auto active=saved->foreground[row];
                        auto &selected=flags.View()(row,0);
                        DNDS_check_throw_info(active==selected || (margins.handoff.Enabled() && selected && !active),
                                              "restored foreground violates its selection");
                        if (selected && !active)
                        {
                            result->deferredForeground.push_back(row);
                            ++result->counters.handoff.deferredForeground;
                        }
                        selected=active;
                    }
                    if (lifetime)
                    {
                        // Reconstruct one admissible predecessor of the saturated age.
                        // Age one requires a fresh certificate loss. Age K may have
                        // been held at K-1. Check the recomputed decision below.
                        priorAges.emplace(Runtime::RowLayout::Dense(saved->age.size(),1));
                        auto prior=priorAges->Write();
                        for (size_t i=0;i<saved->age.size();++i)
                        {
                            const auto age=saved->age[i];
                            DNDS_check_throw_info(age<=lifetime && bool(age)==bool(saved->background[i]),
                                                  "invalid committed background age");
                            prior.View()(i,0)=age ? age-1 : 0;
                        }
                    } });
            }
            ScatterActivity(*result);
            check("fg-selection");
            context->LocalStage([&]
                                { CertifyBackground(*result, scratch, priorAges); });
            if (saved)
                context->LocalStage([&]
                                    {
                    const auto flags=result->backgroundActive.Read();
                    for (size_t i=0;i<saved->background.size();++i)
                        DNDS_check_throw_info(saved->background[i]==flags.View()(i,0),
                                              "restored background disagrees with coverage");
                    if (lifetime)
                    {
                        const auto ages=result->backgroundAge->Read();
                        for (size_t i=0;i<saved->age.size();++i)
                            DNDS_check_throw_info(saved->age[i]==ages.View()(i,0), "background age changed during replay");
                    } });
            check("bg-holes");
            return Assembly(std::move(result));
        }

        const SpatialOverlay<dim> &Overlay() const { return _state->overlay; }
        const FittedSurface<dim> &Regions() const { return *_state->regions; }
        const AssemblyMargins &Margins() const { return _state->margins; }
        LeafDecision DecisionMode(index leaf) const
        {
            DNDS_check_throw_info(leaf >= 0 && leaf < Overlay().Tree().OwnedCount(), "BG decision outside owned rows");
            if (Margins().foregroundPolicy == ForegroundPolicy::Staircase)
                return LeafDecision::Staircase;
            if (Margins().foregroundPolicy == ForegroundPolicy::SharedQ1Nodes)
                return LeafDecision::AllNodes;
            if (_state->decisions.empty())
                return LeafDecision::Uncontested;
            return _state->decisions.at(size_t(leaf));
        }
        ElementsGeometry::QueryBox ForegroundGuard(size_t row) const
        {
            const auto &cell = Overlay().Owned().at(row);
            return RootGeometry<dim>::Expand(Overlay().Bounds().at(row), Margins().GuardRadius(cell.body));
        }
        bool HasTrace() const { return !_state->stack.empty() || !Overlay().Tree().OwnedCount(); }
        auto ReadBasePermission() const
        {
            DNDS_check_throw_info(HasTrace(), "uncontested trace was omitted");
            return _state->base.Read();
        }
        bool HasPermission() const { return bool(_state->gap); }
        auto ReadPermission() const
        {
            DNDS_check_throw_info(HasPermission(), "eroded permission diagnostics were disabled");
            return _state->permission.Read();
        }
        /// First certified body before competition suppression and the lifetime hold.
        auto ReadGeometricWitness() const
        {
            return _state->geometricWitness ? _state->geometricWitness->Read() : ReadHoleWitness();
        }
        /// Saturated committed age. With the delay disabled the mesh carries no age history.
        const auto &BackgroundAge() const { return _state->backgroundAge; }
        auto ReadBackgroundAge() const
        {
            DNDS_check_throw_info(_state->backgroundAge, "BG lifetime history is disabled");
            return _state->backgroundAge->Read();
        }
        auto ReadForegroundActive() const { return _state->foregroundActive.Read(); }
        /// Sparse local rows in Overlay().Owned(). Use (body, persistentId)
        /// from that publication to track repeated deferrals across migration.
        const auto &DeferredForegroundRows() const { return _state->deferredForeground; }
        /// Subset also deferred at the previous committed epoch, in ascending
        /// local row order. An initial or replayed epoch has no predecessor.
        const auto &RepeatedDeferralRows() const { return _state->repeatedDeferredForeground; }
        auto ReadBackgroundActive() const { return _state->backgroundActive.Read(); }
        auto ReadSupportActive() const { return _state->supportActive.Read(); }
        auto ReadHoleWitness() const { return _state->holeWitness.Read(); }
        const auto &DistanceStack() const { return _state->stack; }
        const AssemblyCounters &Counters() const { return _state->counters; }
        std::shared_ptr<const void> Publication() const { return _state; }
    };
}
