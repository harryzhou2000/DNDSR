#pragma once

#include "UnifiedPartition.hpp"
#include "NativeMigration.hpp"
#include "MotionInterval.hpp"
#include "Geom/Cartesian/CartesianCellSpace.hpp"
#include "Geom/Cartesian/DistributedSizeField.hpp"
#include <mutex>

namespace DNDS::Geom::TreeOverset
{
    struct NativeForeground
    {
        std::shared_ptr<UnstructuredMesh> mesh;
        NativeFieldBundle fields;
        std::string distanceField = "distance", interpolationErrorField = "error";
        uint64_t fieldVersion = 1;
    };

    struct OversetSettings
    {
        AssemblyMargins margins;
        PartitionPolicy partition;
        PartitionWeights weights;
        int ghostLayers = 1;
        ElementsGeometry::P1VolumePreparationSettings geometry;
        /// Empty selects unconfigured root sides for geometry-only runs.
        std::vector<int32_t> backgroundZones;
        DyadicTree::CutRule cutRule = DyadicTree::CutRule::NearestPrefix;
        /// Reference path for comparing candidate costs on retained updates.
        bool eagerPartition = false;
    };

    /// Supplied world-space size support at a stationary update. The caller
    /// includes every relevant FG/primitive contribution, with its error/padding.
    struct BackgroundSizeUpdate
    {
        std::vector<Cartesian::SizeContribution> owned;
        real backgroundCap = 1;
        uint64_t version = 0;
        Cartesian::SizeUpdateSettings settings;
        /// Bind to the current epoch's Publication() and BackgroundCells().
        std::optional<Cartesian::AdaptationRequests> requests;
    };

    struct OversetUpdateCounters
    {
        uint64_t assemblies = 0, migratedForegroundCells = 0;
        std::vector<OverlayCounters> overlays;
        std::vector<AssemblyCounters> assemblyPasses;
        std::vector<PartitionCounters> partitionPasses;
        Cartesian::DistributedSizeUpdateCounters size;
        Setup::ExchangeCounters solidMigration, backgroundMigration;
    };

    /// Serialized CPU epoch owner. Native mesh/field candidates and consumer
    /// state become visible through one shared epoch pointer. This does not
    /// publish independently held external solver handles. Consumers obtain
    /// their state from the committed epoch and must drain writes before setup.
    template <int dim>
    class TreeOversetManager
    {
        using Tree = DyadicTree::DistributedDyadicTree<dim>;
        using Root = Cartesian::CartesianRoot<dim>;
        struct EpochState
        {
            uint64_t id;
            OversetSettings settings;
            std::vector<NativeForeground> foreground;
            std::vector<std::optional<ForegroundSnapshot>> snapshots;
            Assembly<dim> assembly;
            MotionInterval<dim> interval;
            Cartesian::CartesianTreeMesh<dim> cartesian;
            Cartesian::CartesianCellSpace<dim> backgroundCells;
            PlacementMetrics before, accepted;
            PartitionDecision decision;
            MigrationEstimate migration;
            std::optional<uint64_t> lastMigration;
            std::optional<Runtime::RowTransferPlan> backgroundMigration;
            std::optional<Tree> repartitionSource;
            OversetUpdateCounters counters;
            EpochState(uint64_t identity, OversetSettings config, std::vector<NativeForeground> fg,
                       std::vector<std::optional<ForegroundSnapshot>> capture, Assembly<dim> masks,
                       MotionInterval<dim> motion, Cartesian::CartesianCellSpace<dim> mesh)
                : id(identity), settings(std::move(config)), foreground(std::move(fg)), snapshots(std::move(capture)),
                  assembly(std::move(masks)), interval(std::move(motion)), cartesian(mesh.Mesh()), backgroundCells(std::move(mesh)) {}
            void Validate() const
            {
                interval.ValidateFor(assembly);
                for (size_t body = 0; body < foreground.size(); ++body)
                    if (foreground[body].mesh)
                        DNDS_check_throw_info(snapshots[body] && foreground[body].mesh->CurrentNativeState() == snapshots[body]->source,
                                              "native FG publication changed outside its overset epoch");
            }
        };
        // Geometry never owns its consumers: a consumer may retain geometry
        // views and time plans without forming a reference cycle. This outer
        // immutable bundle is the single publication swapped by Commit.
        struct PublishedEpoch
        {
            std::shared_ptr<const EpochState> geometry;
            std::shared_ptr<const void> consumer;
        };
        struct Slot
        {
            std::shared_ptr<Runtime::CommunicationContext> context;
            std::shared_ptr<const PublishedEpoch> current;
            mutable std::mutex mutex;
            explicit Slot(std::shared_ptr<Runtime::CommunicationContext> communication) : context(std::move(communication)) {}
        };
        std::shared_ptr<Slot> _slot;

    public:
        class PreparedOversetUpdate;
        class AssemblyEpoch
        {
            friend class TreeOversetManager;
            friend class PreparedOversetUpdate;
            std::shared_ptr<const EpochState> _state;
            std::shared_ptr<const void> _consumer;
            explicit AssemblyEpoch(std::shared_ptr<const EpochState> state, std::shared_ptr<const void> consumer = {})
                : _state(std::move(state)), _consumer(std::move(consumer)) {}

        public:
            uint64_t Id() const { return _state->id; }
            void Validate() const { _state->Validate(); }
            const Assembly<dim> &Masks() const { return _state->assembly; }
            const MotionInterval<dim> &Motion() const { return _state->interval; }
            const Cartesian::CartesianTreeMesh<dim> &Background() const { return _state->cartesian; }
            const Cartesian::CartesianCellSpace<dim> &BackgroundCells() const { return _state->backgroundCells; }
            const auto &Foreground() const { return _state->foreground; }
            const auto &Snapshots() const { return _state->snapshots; }
            const PlacementMetrics &BeforePlacement() const { return _state->before; }
            const PlacementMetrics &Placement() const { return _state->accepted; }
            const PartitionDecision &Decision() const { return _state->decision; }
            const MigrationEstimate &Migration() const { return _state->migration; }
            /// Optional route from the sized tree just before SFC repartition
            /// to the final tree. It does not include AMR prolongation/restriction.
            const auto &BackgroundRepartitionRoute() const { return _state->backgroundMigration; }
            const auto &BackgroundRepartitionSource() const { return _state->repartitionSource; }
            const OversetUpdateCounters &Counters() const { return _state->counters; }
            std::shared_ptr<const void> Consumer() const { return _consumer; }
            /// A dependency view retains geometry but does not retain its
            /// numerical/geometry consumers or chains of previous consumers.
            AssemblyEpoch GeometryOnly() const { return AssemblyEpoch(_state); }
            std::shared_ptr<const void> Publication() const { return _state; }
        };

        class PreparedOversetUpdate
        {
            friend class TreeOversetManager;
            std::weak_ptr<Slot> _destination;
            std::shared_ptr<Runtime::CommunicationContext> _context;
            std::shared_ptr<const EpochState> _source;
            std::shared_ptr<const void> _sourceConsumer, _consumer;
            std::shared_ptr<EpochState> _candidate;
            std::vector<std::function<void()>> _sourceGuards, _candidateGuards;
            std::function<void()> _consumerValidation;
            bool _terminal = false;
            explicit PreparedOversetUpdate(const std::shared_ptr<Slot> &slot, std::shared_ptr<const EpochState> source,
                                           std::shared_ptr<const void> sourceConsumer)
                : _destination(slot), _context(slot->context), _source(std::move(source)), _sourceConsumer(std::move(sourceConsumer)) {}

        public:
            PreparedOversetUpdate(const PreparedOversetUpdate &) = delete;
            PreparedOversetUpdate &operator=(const PreparedOversetUpdate &) = delete;
            PreparedOversetUpdate(PreparedOversetUpdate &&) noexcept = default;
            PreparedOversetUpdate &operator=(PreparedOversetUpdate &&) = delete;
            AssemblyEpoch Candidate() const
            {
                DNDS_check_throw_info(!_terminal && _candidate, "overset update is not pending");
                return AssemblyEpoch(_candidate);
            }
            std::optional<AssemblyEpoch> Source() const
            {
                if (!_source)
                    return {};
                return AssemblyEpoch(_source, _sourceConsumer);
            }
            /// The token owns every prepared consumer Array/plan. Validation is
            /// local only; do consumer communication before attaching this token.
            /// No throwing publication callback runs after the collective vote.
            void AttachConsumer(std::shared_ptr<const void> state, std::function<void()> validate)
            {
                _context->LocalStage([&]
                                     {
                    DNDS_check_throw_info(!_terminal && _candidate && state && validate && !_consumer,
                                          "invalid or duplicate prepared overset consumer");
                    validate(); });
                _consumer = std::move(state);
                _consumerValidation = std::move(validate);
            }
            /// Geometry-only applications explicitly omit consumer state.
            /// PDE applications use requireConsumer=true (the default).
            AssemblyEpoch Commit(bool requireConsumer = true)
            {
                Setup::AgreeControl(_context, std::array<uint64_t, 1>{requireConsumer});
                const auto destination = _destination.lock();
                std::unique_lock<std::mutex> lock;
                std::shared_ptr<const PublishedEpoch> publication;
                _context->LocalStage([&]
                                     {
                    DNDS_check_throw_info(!_terminal && _candidate && destination, "overset destination expired or update is terminal");
                    lock = std::unique_lock<std::mutex>(destination->mutex);
                    DNDS_check_throw_info((destination->current ? destination->current->geometry : nullptr) == _source, "overset update predates the current epoch");
                    if (_source) _source->Validate();
                    _candidate->Validate();
                    for (const auto &guard : _sourceGuards) guard();
                    for (const auto &guard : _candidateGuards) guard();
                    DNDS_check_throw_info(!requireConsumer || _consumer, "consumer state is required before overset publication");
                    if (_consumerValidation) _consumerValidation();
                    publication=std::make_shared<const PublishedEpoch>(PublishedEpoch{_candidate,_consumer}); });
                // Shared-pointer assignment cannot throw. All preparation,
                // schema/field checks and cross-rank readiness precede it.
                destination->current = std::move(publication);
                _terminal = true;
                return AssemblyEpoch(_candidate, _consumer);
            }
            void Discard()
            {
                _context->LocalStage([&]
                                     { DNDS_check_throw_info(!_terminal, "overset update is already terminal"); });
                _terminal = true;
                _candidate.reset();
                _consumer.reset();
                _consumerValidation = {};
                _sourceGuards.clear();
                _candidateGuards.clear();
            }
        };

        explicit TreeOversetManager(std::shared_ptr<Runtime::CommunicationContext> context)
        {
            DNDS_check_throw_info(context, "overset manager needs a coupling context");
            _slot = std::make_shared<Slot>(std::move(context));
        }
        TreeOversetManager(const TreeOversetManager &) = delete;
        TreeOversetManager &operator=(const TreeOversetManager &) = delete;
        TreeOversetManager(TreeOversetManager &&) noexcept = default;
        TreeOversetManager &operator=(TreeOversetManager &&) noexcept = default;
        std::optional<AssemblyEpoch> Current() const
        {
            std::lock_guard<std::mutex> lock(_slot->mutex);
            if (!_slot->current)
                return {};
            return AssemblyEpoch(_slot->current->geometry, _slot->current->consumer);
        }
        PreparedOversetUpdate PrepareInitial(Tree tree, Root root, std::vector<NativeForeground> foreground,
                                             std::vector<MaterialCell> solid, OversetSettings settings, std::vector<BodyMotion> motion,
                                             uint64_t beginTime, uint64_t endTime, std::vector<ElementsGeometry::RigidPose> poses = {},
                                             const std::optional<BackgroundSizeUpdate> &size = {}, const std::function<void(const char *)> &checkpoint = {})
        {
            _slot->context->Preflight(!Current(), "overset manager already has an initial epoch");
            return Prepare({}, std::move(tree), root, std::move(foreground), std::move(solid), std::move(settings),
                           std::move(motion), beginTime, endTime, std::move(poses), size, checkpoint);
        }
        PreparedOversetUpdate PrepareNext(std::vector<BodyMotion> motion, uint64_t endTime,
                                          const std::optional<BackgroundSizeUpdate> &size = {}, const std::optional<PartitionPolicy> &policy = {},
                                          const std::function<void(const char *)> &checkpoint = {})
        {
            const auto current = Current();
            _slot->context->Preflight(current.has_value(), "overset manager has no source interval");
            const auto source = current->_state;
            auto settings = source->settings;
            if (policy)
                settings.partition = *policy;
            std::vector<MaterialCell> solid;
            for (const auto &cell : source->assembly.Overlay().Owned())
                if (cell.role == MaterialRole::Solid)
                    solid.push_back(cell);
            return Prepare(source, source->assembly.Overlay().Tree(), source->assembly.Overlay().Root(), source->foreground,
                           std::move(solid), std::move(settings), std::move(motion), source->interval.EndTimeId(), endTime,
                           source->interval.Poses(1), size, checkpoint, current->_consumer);
        }

    private:
        static std::vector<std::function<void()>> Guards(const std::vector<NativeForeground> &foreground)
        {
            std::vector<std::function<void()>> result;
            for (const auto &body : foreground)
                if (body.mesh)
                {
                    const auto mesh = body.mesh;
                    const auto state = mesh->CurrentNativeState();
                    const auto fields = body.fields.PublicationGuard(*mesh);
                    result.push_back([mesh, state, fields]
                                     {
                        DNDS_check_throw_info(mesh->CurrentNativeState() == state, "native mesh changed during overset preparation");
                        fields(); });
                }
            return result;
        }
        PreparedOversetUpdate Prepare(std::shared_ptr<const EpochState> source, Tree tree, Root root,
                                      std::vector<NativeForeground> foreground, std::vector<MaterialCell> solid, OversetSettings settings,
                                      std::vector<BodyMotion> motion, uint64_t beginTime, uint64_t endTime,
                                      std::vector<ElementsGeometry::RigidPose> poses, const std::optional<BackgroundSizeUpdate> &size,
                                      const std::function<void(const char *)> &checkpoint, std::shared_ptr<const void> sourceConsumer = {})
        {
            const auto context = _slot->context;
            PreparedOversetUpdate prepared(_slot, source, std::move(sourceConsumer));
            const uint64_t id = source ? source->id + 1 : 0;
            std::array<int32_t, 2 * dim> zones{};
            context->LocalStage([&]
                                {
                if (!settings.backgroundZones.empty())
                {
                    DNDS_check_throw_info(settings.backgroundZones.size() == zones.size(), "expected one zone per BG root side");
                    std::copy(settings.backgroundZones.begin(), settings.backgroundZones.end(), zones.begin());
                } });
            Setup::AgreeControl(context, std::array<uint64_t, 9>{id, beginTime, endTime, foreground.size(), size.has_value(),
                                                                 uint64_t(settings.ghostLayers), bool(checkpoint), uint64_t(settings.margins.foregroundPolicy),
                                                                 size ? uint64_t(size->settings.balanceMode) : 0});
            context->LocalStage([&]
                                {
                DNDS_check_throw_info(!source || source->id < UINT64_MAX - 1, "overset epoch overflow");
                DNDS_check_throw_info(tree.Context()->SharesResource(*context), "overset tree uses another communication context");
                DNDS_check_throw_info(foreground.size() == settings.margins.displacement.size() && settings.ghostLayers > 0,
                                      "overset domain/margin/ghost contract mismatch");
                if (source) source->Validate();
                if (size && size->requests)
                {
                    DNDS_check_throw_info(source, "owned BG requests require a committed source epoch");
                    size->requests->ValidateFor(source->backgroundCells, source);
                }
                settings.margins.Validate();
                prepared._sourceGuards = Guards(foreground);
                for (const auto &cell : solid) DNDS_check_throw_info(cell.role == MaterialRole::Solid, "solid input contains FG records");
                if (poses.empty()) poses.resize(foreground.size()); });
            auto check = [&](const char *phase)
            {
                context->LocalStage([&]
                                    { if (checkpoint) checkpoint(phase); });
            };
            auto capture = [&]
            {
                std::vector<std::optional<ForegroundSnapshot>> result(foreground.size());
                for (size_t body = 0; body < foreground.size(); ++body)
                {
                    auto &fg = foreground[body];
                    (void)NativeDomainRanks(context, body, fg.mesh);
                    Setup::AgreeControl(context, std::array<uint64_t, 1>{fg.fieldVersion});
                    Setup::AgreeControl(context, fg.distanceField);
                    Setup::AgreeControl(context, fg.interpolationErrorField);
                    std::shared_ptr<EntityField<real>> distance, error;
                    context->LocalStage([&]
                                        {
                        if (fg.mesh)
                        {
                            distance = fg.fields.Get<real>(*fg.mesh, fg.distanceField);
                            error = fg.fields.Get<real>(*fg.mesh, fg.interpolationErrorField);
                        }
                        else DNDS_check_throw_info(fg.fields.Size() == 0, "absent FG domain supplied fields"); });
                    std::string failure;
                    try
                    {
                        if (fg.mesh)
                            result[body] = ForegroundSnapshot::Capture(*fg.mesh, uint32_t(body), *distance, *error, fg.fieldVersion);
                    }
                    catch (const std::exception &error)
                    {
                        failure = error.what();
                    }
                    context->Preflight(failure.empty(), failure.empty() ? "another FG domain failed capture" : failure.c_str());
                }
                return result;
            };
            auto snapshots = capture();
            check("captured");
            OversetUpdateCounters counters;
            const bool needsEdgeBalance = dim == 3 && settings.margins.foregroundPolicy != ForegroundPolicy::Staircase;
            if (size)
            {
                auto sizing = size->settings;
                if (needsEdgeBalance && sizing.balanceMode == DyadicTree::BalanceMode::Face)
                    sizing.balanceMode = DyadicTree::BalanceMode::FaceEdge;
                tree = Cartesian::PrepareDistributedSizeUpdate(tree, root, size->owned, size->backgroundCap,
                                                               size->version, sizing, &counters.size, {},
                                                               size->requests ? &*size->requests : nullptr);
            }
            // A retained publication already passed admission. Check initial
            // and adapted octrees before building material support or traces.
            if (needsEdgeBalance && (!source || size))
                context->Preflight(tree.IsBalanced(DyadicTree::BalanceMode::FaceEdge),
                                   "shared Q1 overset requires actual face-edge 2:1 balance in 3D");
            check("sized");
            auto assemble = [&]
            {
                std::vector<MaterialCell> material;
                std::vector<real> padding;
                context->LocalStage([&]
                                    {
                    material = solid;
                    for (size_t body = 0; body < foreground.size(); ++body)
                    {
                        if (snapshots[body]) material.insert(material.end(), snapshots[body]->cells.begin(), snapshots[body]->cells.end());
                        padding.push_back(settings.margins.SupportRadius(body));
                    } });
                ++counters.assemblies;
                auto overlay = SpatialOverlay<dim>::Build(tree, root, std::move(material), padding, id + 1, poses, settings.geometry);
                check("overlay");
                auto result = Assembly<dim>::Prepare(std::move(overlay), settings.margins, checkpoint, source ? &source->assembly : nullptr);
                counters.overlays.push_back(result.Overlay().Counters());
                counters.assemblyPasses.push_back(result.Counters());
                return result;
            };
            auto assembly = assemble();
            auto interval = MotionInterval<dim>::Admit(assembly, motion, beginTime, endTime);
            check("motion-admitted");
            const auto last = source ? source->lastMigration : std::optional<uint64_t>{};
            settings.partition.Agree(context);
            Setup::AgreeControl(context, std::array<uint64_t, 2>{uint64_t(settings.cutRule), settings.eagerPartition});
            const auto proposal = UnifiedPartition<dim>::Prepare(assembly, settings.weights, true, settings.cutRule,
                                                                 [&](const PlacementMetrics &current)
                                                                 {
                                                                     return settings.eagerPartition ||
                                                                            settings.partition.AssessCurrent(current, id, last).reason == PartitionReason::Requested;
                                                                 });
            counters.partitionPasses.push_back(proposal.Counters());
            const auto decision = proposal.Decide(settings.partition, id, last);
            check("placement-evaluated");
            context->Preflight(decision.action != PartitionAction::Reject, "overset proposal rejected by the configured placement policy");
            check("selected");
            auto metrics = proposal.Current();
            std::optional<Runtime::RowTransferPlan> backgroundRoute;
            const auto beforeRepartition = tree;
            if (decision.action == PartitionAction::Repartition)
            {
                for (size_t body = 0; body < foreground.size(); ++body)
                {
                    std::vector<int> targets;
                    context->LocalStage([&]
                                        { if (snapshots[body]) targets = NativeForegroundTargets(proposal, *snapshots[body]); });
                    auto next = PrepareNativeMigration(context, body, foreground[body].mesh, foreground[body].fields,
                                                       targets, {}, settings.ghostLayers);
                    foreground[body].mesh = std::move(next.mesh);
                    foreground[body].fields = std::move(next.fields);
                    counters.migratedForegroundCells += next.movedCells;
                }
                solid = proposal.MigrateSolid(&counters.solidMigration);
                tree = tree.Repartition(proposal.Cuts(), &backgroundRoute, &counters.backgroundMigration);
                snapshots = capture();
                assembly = assemble();
                interval = MotionInterval<dim>::Admit(assembly, motion, beginTime, endTime);
                check("motion-admitted");
                const auto measured = UnifiedPartition<dim>::Prepare(assembly, settings.weights, false, settings.cutRule,
                                                                     [](const PlacementMetrics &)
                                                                     { return false; });
                check("placement-evaluated");
                metrics = measured.Current();
                counters.partitionPasses.push_back(measured.Counters());
                context->LocalStage([&]
                                    {
                    DNDS_check_throw_info(!settings.partition.loadEnabled || !settings.partition.hardLoad || metrics.imbalance <= settings.partition.loadTolerance,
                                          "actual migrated work violates hard load target");
                    DNDS_check_throw_info(!settings.partition.localityEnabled || !settings.partition.hardLocality || metrics.rho <= settings.partition.localityTolerance,
                                          "actual migrated incidence violates hard locality target"); });
            }
            check("migrated");
            const bool reuseBackground = source && source->cartesian.BoundaryZones() == zones &&
                                         tree.PublicationIdentity() == source->assembly.Overlay().Tree().PublicationIdentity();
            Setup::AgreeControl(context, std::array<uint64_t, 1>{reuseBackground});
            const auto background = reuseBackground ? source->backgroundCells : Cartesian::CartesianCellSpace<dim>::Build(Cartesian::CartesianTreeMesh<dim>::Build(tree, root, nullptr, zones));
            context->LocalStage([&]
                                {
                prepared._candidateGuards = Guards(foreground);
                prepared._candidate = std::make_shared<EpochState>(id, std::move(settings), std::move(foreground), std::move(snapshots),
                                                                 std::move(assembly), std::move(interval), background);
                auto &next = *prepared._candidate;
                next.before = proposal.Current(); next.accepted = std::move(metrics); next.decision = decision;
                next.migration = decision.action == PartitionAction::Repartition ? proposal.Migration() : MigrationEstimate{};
                next.lastMigration = decision.action == PartitionAction::Repartition ? std::optional<uint64_t>(id) : last;
                next.backgroundMigration = std::move(backgroundRoute); next.counters = counters;
                if (next.backgroundMigration) next.repartitionSource = beforeRepartition;
                for (const auto &guard : prepared._sourceGuards) guard(); });
            check("prepared");
            return prepared;
        }
    };
}
