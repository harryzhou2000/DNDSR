#include "DNDS/Core/OptionalRef.hpp"
#include "Geom/Setup/PreparationBatch.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"
#include <cstdlib>
#include "BackgroundConstruction.hpp"
#include "Geom/Cartesian/MaterialSizing.hpp"
#include "Geom/Cartesian/CartesianSpaceBatch.hpp"
#include "TreeOversetRuntime.hpp"
#include "OversetResume.hpp"
#include "Cauchy/Config/SimulationConfig.hpp"
#include "Cauchy/Core/DomainPlacement.hpp"
#include "Geom/TreeOverset/OversetFaceGeometryPlan.hpp"
#include "Geom/Quadratures/Quadrature.hpp"
#include "Geom/TreeOverset/FittedWallSampling.hpp"
#include "Geom/TreeOverset/MaterialWallDistance.hpp"
#include "Geom/Unstructured/UnstructuredMesh.hpp"
#include <algorithm>

namespace DNDS::Cauchy
{
    namespace
    {
        namespace O = Geom::TreeOverset;
        namespace CT = Geom::Cartesian;
        namespace DT = Geom::DyadicTree;
        namespace R = Runtime;
        using Sources = std::vector<std::optional<PreparedDomainGeometry>>;

        std::vector<int> NumericalWalls(const DomainSettings &domain)
        {
            std::vector<int> result;
            if (domain.equation.rans.model != "none")
                for (const auto &[zone, bc] : domain.boundaries)
                    if (bc.kind == "noSlipWall" || (domain.mesh.includeSlipWallDistance && bc.kind == "slipWall"))
                        result.push_back(std::stoi(zone));
            SortUnique(result);
            return result;
        }

        // Explicit material preprocessing precedes capture, field migration
        // and all hole decisions. A legacy mesh flag is not a field key.
        DNDS_LOCAL_OPERATOR R::Array<real> AttachWallFields(ssp<Geom::UnstructuredMesh> &mesh,
                                                            std::optional<O::MaterialWallDistance> field, bool rans)
        {
            // Keep the original ingress publication immutable. The prepared
            // foreground owns its wall vectors in the same node numbering.
            auto attach = [&](R::Array<real> owned, R::Array<real> ghosts)
            {
                auto state = mesh->CurrentNativeState()->WithWallDistance({std::move(owned), std::move(ghosts)});
                mesh = Geom::UnstructuredMesh::FromNative(mesh->getMPI(), std::move(state));
            };
            if (field)
            {
                if (rans)
                    attach(std::move(field->numerical), std::move(field->numericalGhost));
                return std::move(field->nodal);
            }
            // A sole wall-free mesh cannot compete. It supplies neither
            // numerical support nor an interpolated far-wall sentinel.
            const auto nodes = mesh->Entities(Geom::EntityKind::Node);
            const auto n = nodes.NumOwned();
            R::Array<real> empty(R::RowLayout::Dense(n, 2));
            {
                auto zero = empty.Write();
                for (index i = 0; i < n; ++i)
                    zero.View()(i, 0) = zero.View()(i, 1) = 0;
            }
            if (rans)
            {
                auto far = [](index count)
                {
                    R::Array<real> far(R::RowLayout::Dense(count, 3));
                    auto write = far.Write();
                    for (index i = 0; i < count; ++i)
                    {
                        write.View()(i, 0) = std::pow(veryLargeReal, .25);
                        write.View()(i, 1) = write.View()(i, 2) = 0;
                    }
                    return far;
                };
                attach(far(n), far(nodes.NumGhost()));
            }
            return empty;
        }

        DNDS_LOCAL_OPERATOR O::NativeForeground PrepareForeground(ssp<Geom::UnstructuredMesh> mesh,
                                                                  const TreeForegroundSettings &settings,
                                                                  R::Array<real> nodal,
                                                                  std::vector<index> &counts, size_t offset, ssp<Geom::EntityField<real>> sizes)
        {
            const auto wall = [&](int zone)
            { return std::find(settings.wallZones.begin(), settings.wallZones.end(), zone) != settings.wallZones.end(); };
            const bool hasWall = !settings.wallZones.empty();
            const auto nodes = mesh->Entities(Geom::EntityKind::Node);
            const auto cells = mesh->Entities(Geom::EntityKind::Cell);
            R::Array<real> error(R::RowLayout::Dense(cells.NumOwned(), 1));
            {
                auto requirements = Geom::MeshReadRequirements::CellFlux();
                const auto lease = mesh->AcquireRead(requirements);
                const auto view = lease.HostView();
                auto e = error.Write();
                for (index cell = 0; cell < cells.NumOwned(); ++cell)
                {
                    Geom::tSmallCoords coords;
                    view.GetCoordsOnCell(cell, coords);
                    real diameter2 = 0;
                    for (index a = 0; a < coords.cols(); ++a)
                        for (index b = 0; b < a; ++b)
                        {
                            const auto chord2 = (coords.col(a) - coords.col(b)).squaredNorm();
                            diameter2 = std::max(diameter2, chord2);
                        }
                    // For nonnegative P1 weights, the weighted mean squared
                    // radius equals half the mean squared pairwise distance.
                    e.View()(cell, 0) = hasWall ? std::sqrt(.5 * diameter2) : 0;
                    const auto faces = view.CellFaces(cell);
                    for (index slot = 0; slot < index(faces.size()); ++slot)
                    {
                        const auto face = faces[slot];
                        const int zone = view.GetFaceZone(face);
                        if (wall(zone))
                            ++counts[offset + (std::find(settings.wallZones.begin(), settings.wallZones.end(), zone) - settings.wallZones.begin())];
                        const auto far = std::find(settings.farZones.begin(), settings.farZones.end(), zone);
                        if (far != settings.farZones.end())
                            ++counts[offset + settings.wallZones.size() + (far - settings.farZones.begin())];
                    }
                }
            }
            O::NativeForeground result;
            result.mesh = mesh;
            result.fields.Add(*mesh, "distance", Geom::EntityKind::Node, std::make_shared<Geom::EntityField<real>>(nodes, nodal));
            result.fields.Add(*mesh, "error", Geom::EntityKind::Cell, std::make_shared<Geom::EntityField<real>>(cells, error));
            if (sizes)
                result.fields.Add(*mesh, settings.sizeField, Geom::EntityKind::Cell, std::move(sizes));
            return result;
        }

        struct Lane
        {
            std::vector<VolumeReceiver> rows;
            std::vector<Geom::DonorPointMatch> matches;
        };

        /// Small, ordered metadata for one interval or one stage. AgreeControl
        /// prefixes the byte count. Fixed-width words preserve the full floating
        /// point representation and distinguish absent derivatives from zero.
        struct MotionControls
        {
            std::string bytes;

            void Append(uint64_t value)
            {
                for (unsigned shift = 0; shift < 64; shift += 8)
                    bytes.push_back(static_cast<char>((value >> shift) & 0xff));
            }

            void Sample(const RigidKinematics &sample)
            {
                for (const auto &v : {sample.center, sample.velocity, sample.angularVelocity})
                    for (auto x : v)
                        Append(O::RealBits(x));
                for (auto x : sample.orientation)
                    Append(O::RealBits(x));
                for (const auto &extra : {sample.acceleration, sample.angularAcceleration})
                {
                    Append(bool(extra));
                    for (auto x : extra.value_or(Vector3{}))
                        Append(O::RealBits(x));
                }
            }
        };

        template <int dim>
        struct RuntimeOwner final : TreeOversetRuntime
        {
            using Manager = O::TreeOversetManager<dim>;
            using Active = O::ActiveAssembly<dim>;
            using Background = std::optional<CartesianDomainSource<dim>>;
            struct Frame
            {
                Active active;
                Background bg;
                real begin = 0, end = 0;
                std::optional<O::FaceSamplingLayout<dim>> layout;
                uint64_t sizeVersion = 0;
                double layoutSeconds = 0, locateSeconds = 0;
                O::VolumeQueryCounters initialQueries{};
            };

            ssp<R::CommunicationContext> context;
            Manager manager;
            std::vector<index> ids;
            std::vector<int> ranks;
            std::vector<std::vector<int32_t>> farZones;
            std::shared_ptr<const Frame> current;
            bool legacySizing = false;
            int backgroundRanks = 0;
            OversetSizingLimits limits;
            ssp<const CT::PreparedMeshSizing> passive;
            std::string materialRevision;

            void AddPassive(const SimulationConfig &config, real begin, real end, O::BackgroundSizeUpdate &size) const
            {
                size.settings.construction.eligibleRanks = backgroundRanks;
                Geom::Setup::PreparationFailures passiveFailure;
                if (bool(passive))
                    try
                    {
                        const auto caps = passive->LocalContributions(ForegroundSourceMotion(config, begin, end));
                        size.owned.insert(size.owned.end(), caps.begin(), caps.end());
                    }
                    catch (...)
                    {
                        passiveFailure.Record();
                    }
                passiveFailure.Agree(context, "another BG rank rejected passive sizing");
            }
            using Coverage = Geom::WallDistanceSampling::Coverage;
            std::shared_ptr<std::optional<Coverage>> distanceCoverage = std::make_shared<std::optional<Coverage>>();

            explicit RuntimeOwner(ssp<R::CommunicationContext> coupling)
                : context(std::move(coupling)), manager(context) {}

            using Plan = O::OversetFaceGeometryPlan<dim>;
            real EndTime() const override
            {
                return current->end > current->begin ? current->end : std::numeric_limits<real>::infinity();
            }

            Json GeometryReport() const override
            {
                const auto &masks = current->active.AssemblyEpoch().Masks();
                const auto &index = masks.Overlay();
                const auto &hits = index.Counters();
                const auto &support = masks.Counters();
                const auto &wall = support.surface;
                Json result;
                result["overlay"] = {
                    {"ownedPrimitives", hits.ownedPrimitives},
                    {"admissionSeconds", hits.admissionSeconds},
                    {"incidenceSeconds", hits.incidenceSeconds},
                    {"admissionDirect", hits.admission.direct},
                    {"admissionReused", hits.admission.reused},
                    {"snappedChecks", hits.admission.snapped},
                    {"snappedReused", hits.admission.snappedReused},
                    {"mappedAdmission", hits.admission.mapped},
                    {"fillNodeVisits", hits.fillNodeVisits},
                    {"peerScratchBytes", hits.peerScratchBytes},
                    {"requestedIncidences", hits.requestedIncidences},
                    {"servedIncidences", hits.servedIncidences},
                    {"remoteRequestedIncidences", hits.remoteRequestedIncidences},
                    {"remoteServedIncidences", hits.remoteServedIncidences},
                    {"remoteGeometryReceivedRows", hits.remoteGeometryReceivedRows},
                    {"remoteGeometrySentRows", hits.remoteGeometrySentRows},
                    {"incidenceBytes", hits.incidenceBytes},
                    {"reverseBytes", hits.reverseBytes},
                    {"importedBytes", hits.importedBytes},
                    {"geometrySentBytes", hits.geometrySentBytes},
                    {"geometryReceivedBytes", hits.geometryReceivedBytes},
                    {"peakPendingRows", hits.peakPendingRows},
                    {"peakReceivedRows", hits.peakReceivedRows}};
                const auto &queries = current->initialQueries;
                result["initialDonors"] = {
                    {"layoutSeconds", current->layoutSeconds}, {"locateSeconds", current->locateSeconds}, {"queries", queries.queries}, {"candidates", queries.leafCandidates}, {"localCandidates", queries.localCandidates}, {"encoded", queries.encodedPoints}, {"sentBytes", queries.sentBytes}, {"receivedBytes", queries.receivedBytes}, {"pointTests", queries.pointTests}, {"prepared", queries.preparedPointGeometries}, {"windows", queries.windows}, {"maxEncodedBytes", queries.maxEncodedBytes}, {"peakReplyBytes", queries.traffic.peakReplyBytes}};
                result["wall"] = {
                    {"ownedFaces", wall.ownedFaces},
                    {"wallFaces", wall.wallFaces},
                    {"localContacts", wall.localContacts},
                    {"contactLeaves", wall.contactLeaves},
                    {"bodyLeafScans", wall.bodyLeafScans},
                    {"components", wall.components},
                    {"sideRecords", wall.sideRecords},
                    {"materialAnchors", wall.materialAnchors},
                    {"parityQueries", wall.parityQueries},
                    {"remoteRays", wall.remoteRays},
                    {"sentBytes", wall.sentBytes},
                    {"receivedBytes", wall.receivedBytes},
                    {"peakQueuedBytes", wall.peakQueuedBytes},
                    {"maxCandidates", wall.maxCandidates},
                    {"faceBoxTests", wall.faceBoxTests},
                    {"seamError", wall.seamError}};
                result["support"] = {
                    {"activeForeground", support.activeForeground},
                    {"activeBackground", support.activeBackground},
                    {"selectedFaces", support.selectedFaces},
                    {"solidOnlyCovers", support.solidOnlyCovers},
                    {"coverQueries", support.coverQueries},
                    {"coverProcessedCells", support.coverProcessedCells},
                    {"residualFaceTests", support.residualFaceTests},
                    {"witnessTests", support.witnessTests},
                    {"frontierRejects", support.frontierRejects},
                    {"uncertainCovers", support.uncertainCovers},
                    {"peakPredicateCache", support.peakPredicateCache},
                    {"localModeratorSeconds", support.localModeratorSeconds},
                    {"localCoverSeconds", support.localCoverSeconds}};
                result["overlay"]["boundsBytes"] = hits.boundsBytes;
                result["overlay"]["retainedTableBytes"] = hits.TableBytes();
                result["overlay"]["peakQueuedBytes"] = hits.peakQueuedBytes;
                result["overlay"]["boxScratchBytes"] = hits.boxScratchBytes;
                result["overlay"]["lengthScratchBytes"] = hits.lengthScratchBytes;
                result["overlay"]["requestScratchBytes"] = hits.requestScratchBytes;
                result["overlay"]["uniqueSupportGeometry"] = hits.uniqueSupportGeometry;
                result["overlay"]["routeNodeVisits"] = hits.treeQueries.routeNodeVisits;
                result["overlay"]["reverseSentBytes"] = hits.treeQueries.exchange.sentBytes;
                result["support"]["surfaceDepth"] = masks.Margins().surfaceDepth;
                result["overlay"]["localNodeVisits"] = hits.treeQueries.localNodeVisits;
                result["overlay"]["headerBytes"] = hits.headers.sentBytes;
                return result;
            }

            Json Checkpoint(const SimulationConfig &config, real time) const override
            {
                const auto &epoch = current->active.AssemblyEpoch();
                Json bodies = Json::array();
                for (size_t i = 0; i + 1 < ids.size(); ++i)
                {
                    const auto &settings = config.Domains()[ids[i]].settings;
                    RigidMotion provider(settings.motion, dim);
                    const auto &motion = epoch.Motion().Bodies()[i];
                    Json samples = Json::array();
                    for (real t : {current->begin, time, current->end})
                    {
                        const auto sample = provider.Sample(t);
                        samples.push_back({{"center", sample.center}, {"orientation", sample.orientation}, {"velocity", sample.velocity}, {"omega", sample.angularVelocity}});
                    }
                    bodies.push_back({{"external", bool(settings.motion.trajectory)}, {"revision", motion.revision}, {"travel", motion.travelUpper}, {"samples", std::move(samples)}});
                }
                Json header = {{"format", 1}, {"epoch", epoch.Id()}, {"time", time}, {"begin", current->begin}, {"end", current->end}, {"nextPending", time + 32 * std::numeric_limits<real>::epsilon() * std::max(real(1), std::abs(time)) >= EndTime()}, {"sizeVersion", current->sizeVersion}, {"partition", OversetPartitionRecord(epoch.Policy())}, {"lastMigration", epoch.LastMigration().value_or(UINT64_MAX)}, {"bodies", std::move(bodies)}};
                Json fields = Json::array();
                for (size_t i = 0; i + 1 < ids.size(); ++i)
                {
                    const auto &fg = config.TreeOverset()->foreground[i];
                    auto zones = fg.wallZones;
                    SortUnique(zones);
                    fields.push_back({{"domain", fg.domain}, {"competition", zones}, {"noSlip", NumericalWalls(config.Domains()[ids[i]].settings)}, {"additionalError", fg.nodalDistanceError}});
                }
                header["wallFields"] = std::move(fields);
                // A logical seam changes the closed region even when the
                // original wall coordinates and all material IDs are unchanged.
                // Old closed-body checkpoints never declared such a seam.
                for (const auto &fg : config.TreeOverset()->foreground)
                    if (fg.symmetrySide >= 0)
                        header["fittedSymmetry"].push_back({{"body", fg.domain}, {"side", fg.symmetrySide}, {"zone", fg.symmetryZone}, {"tolerance", fg.symmetryTolerance}});
                if (!legacySizing)
                {
                    const auto &group = *config.TreeOverset();
                    Json policies = Json::array();
                    for (const auto &fg : group.foreground)
                        policies.push_back({{"domain", fg.domain}, {"field", fg.sizeField}, {"averageMinPasses", fg.averageMinPasses}, {"multiplier", fg.sizeMultiplier}, {"padding", fg.sizePadding}, {"displacement", fg.displacement}});
                    header["sizing"] = {{"version", 2}, {"passive", materialRevision}, {"foregroundSizing", group.foregroundSizing}, {"sources", std::move(policies)}, {"forceIntervalCuts", group.forceIntervalCuts}};
                }
                return header;
            }

            static real StageTime(real begin, real end, real fraction)
            {
                return fraction == 1 ? end : begin + (end - begin) * fraction;
            }

            /// All coupling ranks sample every body, including ranks outside
            /// its mesh group. Admit both endpoints before any candidate search.
            std::vector<O::BodyMotion> Motion(const SimulationConfig &config, real begin, real end, real accepted,
                                              OptionalRef<std::vector<Geom::ElementsGeometry::RigidPose>> initial = {}) const
            {
                std::vector<O::BodyMotion> result;
                MotionControls controls;
                context->LocalStage([&]
                                    {
                    DNDS_check_throw_info(std::isfinite(end) && end > begin, "overset interval clock exhausted");
                    controls.Append(ids.size() - 1);
                    controls.Append(O::RealBits(begin));
                    controls.Append(O::RealBits(end));
                    controls.Append(O::RealBits(accepted));
                    result.reserve(ids.size() - 1);
                    for (size_t i = 0; i + 1 < ids.size(); ++i)
                    {
                        const auto &body = config.TreeOverset()->foreground[i];
                        const RigidMotion provider(config.Domains()[ids[i]].settings.motion, dim);
                        auto &motion = result.emplace_back();
                        motion.referenceRadius = body.motionRadius;
                        motion.preservesSymmetry = body.symmetrySide >= 0;
                        motion.path.dimension = dim;
                        const auto start = provider.Sample(begin);
                        std::copy_n(start.center.begin(), dim, motion.path.center.data());
                        motion.travelUpper = provider.TravelUpper(begin, end, body.motionRadius);
                        motion.revision = provider.Settings().trajectory ? provider.Settings().trajectory->revision : 1;
                        controls.Append(ids[i]);
                        controls.Append(bool(provider.Settings().trajectory));
                        controls.Append(motion.revision);
                        controls.Append(O::RealBits(motion.referenceRadius));
                        controls.Append(O::RealBits(motion.travelUpper));
                        controls.Append(O::RealBits(body.displacement));
                        controls.Sample(start);
                        controls.Sample(provider.Sample(end));
                        motion.absolutePose = [provider, begin, end](real fraction)
                        {
                            const real time = StageTime(begin, end, fraction);
                            return Geom::ElementsGeometry::RigidPose::FromQuaternion(
                                provider.Sample(time).orientation, provider.At(time).pose.translation);
                        };
                        if (initial)
                            initial->push_back(motion.absolutePose(0));
                    } }, "another rank rejected foreground interval motion");
                Geom::Setup::AgreeControl(context, controls.bytes);
                return result;
            }

            real StageFraction(const SimulationConfig &config, const Frame &frame, real time) const
            {
                if (frame.end == frame.begin)
                    return 0;
                real lambda = 0;
                MotionControls controls;
                context->LocalStage([&]
                                    {
                    const real eps = 32 * std::numeric_limits<real>::epsilon() * std::max(real(1), std::abs(frame.end));
                    DNDS_check_throw_info(time >= frame.begin - eps && time <= frame.end + eps,
                                          "requested stage outside the admitted overset interval");
                    lambda = std::clamp((time - frame.begin) / (frame.end - frame.begin), real(0), real(1));
                    const real sampled = StageTime(frame.begin, frame.end, lambda);
                    const auto &motion = frame.active.AssemblyEpoch().Motion();
                    controls.Append(ids.size() - 1);
                    controls.Append(O::RealBits(time));
                    controls.Append(O::RealBits(lambda));
                    controls.Append(O::RealBits(sampled));
                    for (size_t i = 0; i + 1 < ids.size(); ++i)
                    {
                        const RigidMotion provider(config.Domains()[ids[i]].settings.motion, dim);
                        const auto &body = motion.Bodies().at(i);
                        provider.ValidateTravelSample(frame.begin, sampled, body.referenceRadius, body.travelUpper);
                        controls.Append(ids[i]);
                        controls.Append(provider.Settings().trajectory ? provider.Settings().trajectory->revision : 0);
                        controls.Sample(provider.Sample(sampled));
                    } }, "another rank rejected a foreground motion sample");
                Geom::Setup::AgreeControl(context, controls.bytes);
                return lambda;
            }

            std::vector<Lane> Locate(const SimulationConfig &config, const Frame &frame, real time,
                                     ssp<Plan> &plan, std::unordered_map<index, int> &bgZones,
                                     OversetDiagnostics &diagnostics) const
            {
                const auto &group = *config.TreeOverset();
                const size_t bodies = group.foreground.size();
                const real lambda = StageFraction(config, frame, time);
                plan = std::make_shared<Plan>(Plan::Prepare(*frame.layout, lambda, O::RealBits(time), 65536, false));
                std::vector<Lane> lanes(2 * bodies);
                context->LocalStage([&]
                                    {
                    const auto &samples = plan->Layout().Samples();
                    const auto &locations = plan->Donors().Locations();
                    for (size_t i = 0; i < samples.size(); ++i)
                    {
                        const auto &sample = samples[i];
                        const auto &location = locations.at(i);
                        const auto face = sample.receiver.incidence.face;
                        if (sample.domain == bodies)
                        {
                            const int zone = location.solid ? group.exposedWallZone : 0;
                            DNDS_check_throw_info(!location.solid || zone > 0, "exposed background wall needs exposedWallZone");
                            DNDS_check_throw_info(bgZones.emplace(face, zone).first->second == zone,
                                                  "mixed fluid and solid samples at BG face "+std::to_string(face)+" sample "+std::to_string(sample.sample));
                        }
                        if (location.solid)
                        {
                            DNDS_check_throw_info(sample.domain == bodies, "foreground receiver lies inside a solid");
                            ++diagnostics.solidSamples;
                            continue;
                        }
                        auto &lane = lanes.at(sample.domain == bodies ? 2 * location.donorDomain : 2 * sample.domain + 1);
                        lane.rows.push_back({sample.receiver.cell, face, sample.sample - 1});
                        auto match = location.match;
                        match.donorRank = ranks.at(match.donorRank);
                        lane.matches.push_back(match);
                    } });
                return lanes;
            }

            std::vector<VolumeConnection> Connect(const DomainPlacement &placement, const Frame &frame, real time,
                                                  const ssp<Plan> &plan, std::vector<Lane> &lanes) const
            {
                const auto &epoch = frame.active.AssemblyEpoch();
                const size_t bodies = ids.size() - 1;
                using Route = Geom::DistributedDonorPointRoute;
                std::vector<Route::Input> inputs;
                placement.ControlContext()->LocalStage([&]
                                                       {
                for (size_t i = 0; i < lanes.size(); ++i)
                {
                    const size_t donor = i % 2 ? bodies : i / 2;
                    std::optional<Geom::EntitySpace> cells;
                    if (donor == bodies)
                    {
                        if (frame.bg)
                            cells = frame.bg->space.Cells();
                    }
                    else if (frame.active.Foreground()[donor])
                        cells = frame.active.Foreground()[donor]->Cells();
                    inputs.push_back({std::move(cells), std::move(lanes[i].matches), plan, [plan]
                                                                           { plan->Donors().Validate(); }, [epoch, donor, bodies](index cell)
                                                                           { return donor == bodies ? epoch.BackgroundCells().OwnedRouteCellId(cell)
                                                                                                    : epoch.Snapshots()[donor]->cells.at(cell).persistentId; }, {uint64_t(ids[donor]), epoch.Id(), O::RealBits(time), i + 1}, false});
                } });
                auto routes = Route::PrepareBatch(placement.ControlContext(), std::move(inputs));
                std::vector<VolumeConnection> result;
                for (size_t i = 0; i < lanes.size(); ++i)
                {
                    const size_t donor = i % 2 ? bodies : i / 2;
                    const size_t receiver = i % 2 ? i / 2 : bodies;
                    result.push_back({ids[donor], ids[receiver], std::move(lanes[i].rows), std::move(routes[i])});
                }
                return result;
            }

            std::vector<VolumeConnection> Routes(const SimulationConfig &config, const DomainPlacement &placement, real time) const override
            {
                ssp<Plan> plan;
                std::unordered_map<index, int> zones;
                OversetDiagnostics diagnostics;
                auto lanes = Locate(config, *current, time, plan, zones, diagnostics);
                return Connect(placement, *current, time, plan, lanes);
            }

            std::shared_ptr<const Geom::WallDistanceSampling> FittedWalls(
                const SimulationConfig &config, const DomainPlacement &placement, const Active &active) const
            {
                if (config.Domains()[ids.back()].settings.equation.rans.model == "none")
                    return {};
                const auto &epoch = active.AssemblyEpoch();
                const auto &group = *config.TreeOverset();
                std::vector<O::NumericalWallSet> selection;
                context->LocalStage([&]
                                    {
                    for (size_t b=0; b<group.foreground.size(); ++b)
                    {
                        const auto &settings = config.Domains()[ids[b]].settings;
                        auto competition = group.foreground[b].wallZones;
                        SortUnique(competition);
                        const auto physical = NumericalWalls(settings);
                        selection.push_back(physical.empty() || competition.empty() ? O::NumericalWallSet::Empty :
                            physical == competition ? O::NumericalWallSet::Competition : O::NumericalWallSet::Separate);
                    } });
                auto sampling = O::PrepareWallSampling(epoch.Masks().Overlay(), epoch.Snapshots(), std::move(selection));
                if (placement.Rank() == placement.Group(ids.back()).ranks.front())
                    sampling->report = [name = group.background, id = epoch.Id(), last = distanceCoverage](const Coverage &c)
                    {
                        if (*last && (*last)->total == c.total && (*last)->uncovered == c.uncovered)
                            return;
                        if (*last || c.uncovered != std::array<index, 3>{})
                            std::cerr << fmt::format("WARNING fitted BG {} epoch {} uncovered distance centers {}/{}, volume {}/{}, faces {}/{}. "
                                                     "Using the finite no-wall limit outside FG support.\n",
                                                     name, id, c.uncovered[0], c.total[0],
                                                     c.uncovered[1], c.total[1], c.uncovered[2], c.total[2]);
                        *last = c;
                    };
                return sampling;
            }

            std::vector<VolumeConnection> Project(const SimulationConfig &config, const DomainPlacement &placement,
                                                  Sources &sources, OversetDiagnostics &diagnostics,
                                                  Frame &frame, real acceptedTime) const
            {
                const auto &group = *config.TreeOverset();
                const auto bodies = group.foreground.size();
                const auto background = ids.back();
                auto &bg = frame.bg;
                const auto &active = frame.active;
                const auto &epoch = active.AssemblyEpoch();
                diagnostics.epoch = epoch.Id();
                diagnostics.deferredForeground = epoch.Masks().Counters().handoff.deferredForeground;
                const auto &mask = epoch.Masks().Counters();
                diagnostics.heldActive = mask.heldActiveBackground;
                diagnostics.atRisk = mask.handoff.atRiskBackground;
                diagnostics.suppressed = mask.handoff.suppressedBackground;
                diagnostics.unsupportedSites = mask.handoff.unsupportedSites;
                diagnostics.assemblies = epoch.Counters().assemblies;
                diagnostics.repartitioned = epoch.Decision().action == O::PartitionAction::Repartition;
                diagnostics.migrated = epoch.Migration().Total();
                diagnostics.migratedForegroundCells = epoch.Counters().migratedForegroundCells;
                diagnostics.imbalanceBefore = epoch.BeforePlacement().imbalance;
                diagnostics.imbalance = epoch.Placement().imbalance;
                diagnostics.rhoBefore = epoch.BeforePlacement().rho;
                diagnostics.rho = epoch.Placement().rho;
                diagnostics.rhoAnchorBefore = epoch.BeforePlacement().rhoAnchor;
                diagnostics.rhoAnchor = epoch.Placement().rhoAnchor;
                const auto &counters = epoch.Counters();
                const auto &size = counters.size;
                const auto &field = size.field;
                const auto &t = size.tree;
                diagnostics.sizing.sum = {uint64_t(epoch.Background().Topology().OwnedCount()), counters.backgroundMigration.sentRows,
                                          field.ownedContributions, field.routedSupports, field.localOnly, field.requests.sentRows,
                                          field.routedCandidates, field.accepted, field.acceptedLocal, field.issuedMinima,
                                          field.requests.sentBytes, field.replies.sentBytes, field.exchange.sentBytes,
                                          size.tighterCaps, size.extraRefineVotes, t.localScannedLeaves, field.queries.routeNodeVisits,
                                          field.queries.servedQueries, t.balance.queries.exchange.sentBytes, t.coarseningExchange.sentBytes,
                                          t.migration.sentBytes};
                diagnostics.sizing.peak = {counters.forced, counters.changedCuts, field.evaluations, t.refinementRounds,
                                           t.coarseningRounds, t.peakLocalLeaves, field.peakCandidates, field.peakRemoteTargets};
                diagnostics.sizing.high = {size.maxSideOverCap, size.elapsedSeconds};
                for (const auto &pass : counters.overlays)
                    diagnostics.overlayBytes += pass.headers.sentBytes + pass.geometrySentBytes;
                for (const auto &pass : counters.partitionPasses)
                    diagnostics.partitionBytes += pass.anchorWeights.sentBytes + pass.anchorCodeSentBytes;
                diagnostics.backgroundMigrationBytes = counters.backgroundMigration.sentBytes;
                for (const auto &pass : counters.assemblyPasses)
                    diagnostics.surfaceBytes += pass.surface.sentBytes;

                // A large requested overlap can make the whole-cell cover
                // certificate fail even deep inside a body. Reject an unresolved
                // wall instead of placing a fluid unknown at a solid center.
                context->LocalStage([&]
                                    {
                    const auto &overlay=epoch.Masks().Overlay();
                    const auto &repeated = epoch.Masks().RepeatedDeferralRows();
                    for (const size_t row : epoch.Masks().DeferredForegroundRows())
                    {
                        const auto &cell = overlay.Owned().at(row);
                        const bool again = std::binary_search(repeated.begin(), repeated.end(), row);
                        diagnostics.deferrals.push_back({ids.at(cell.body), cell.persistentId, again});
                        DNDS_check_throw_info(!again || !group.rejectRepeatedDeferral,
                                              "repeated FG deferral for domain " + group.foreground.at(cell.body).domain +
                                              " material cell " + std::to_string(cell.persistentId));
                    }
                    const auto cells=active.Background().AcquireRead();
                    const auto activeView=cells.HostView();
                    const O::RootGeometry<dim> world(overlay.Root(),overlay.Tree().Topology().Height());
                    const auto &regions = epoch.Masks().Regions();
                    for (index i=0;i<activeView.ownedCells;++i)
                    {
                        if (!activeView.IsActive(i) || !regions.Reserved(i)) continue;
                        DNDS_check_throw_info(group.motionInterval <= 0,
                                              "active BG leaf may intersect a swept solid. Refine the fitted overlap");
                        const auto center = world.ExactSample(overlay.Tree().OwnedNode(i), 1u << dim);
                        DNDS_check_throw_info(!regions.ContainsSolid(i, center, overlay.Poses()),
                                              "active BG center in unresolved solid at local leaf " + std::to_string(i) +
                                              ". Refine the background or reduce the overlap");
                    } });
                const auto layoutStart = MPI_Wtime();
                auto layout = O::FaceSamplingLayout<dim>::BuildByType(active, 1, [&](uint32_t d, Geom::Elem::ElemType type)
                                                                      {
                    std::vector<O::FacialSamplePoint> points(1);
                    const auto &numerics = config.Domains()[ids[d]].settings.numerics;
                    if (numerics.reconstruction == "variational")
                    {
                        const Geom::Elem::Quadrature rule(Geom::Elem::Element{type}, numerics.RHSIntegrationOrder());
                        for (int q = 0; q < rule.GetNumPoints(); ++q)
                            points.push_back({false, std::get<0>(rule.GetQuadraturePointInfo(q)), 1});
                    }
                    return points; }, true);
                frame.layoutSeconds = MPI_Wtime() - layoutStart;
                if (group.motionInterval > 0)
                    context->LocalStage([&]
                                        {
                        for (size_t b = 0; b < bodies; ++b)
                        {
                            if (!epoch.Foreground()[b].mesh)
                                continue;
                            const auto &zones = group.foreground[b].wallZones;
                            const auto read = epoch.Foreground()[b].mesh->AcquireRead(Geom::MeshReadRequirements::CellFlux());
                            const auto mesh = read.HostView();
                            const auto mask = active.Foreground()[b]->AcquireRead();
                            const auto cells = mask.HostView();
                            for (index row = 0; row < cells.ownedCells; ++row)
                                if (!cells.IsActive(row))
                                    for (auto face : mesh.CellFaces(row))
                                        DNDS_check_throw_info(std::find(zones.begin(), zones.end(), mesh.GetFaceZone(face)) == zones.end(),
                                                              "moving overset exposed a fitted wall without an immersed boundary model");
                        } });
                // The wall field belongs to the assembly interval, even on a
                // mid-interval restart. Interface routes still follow the clock.
                const auto fittedWalls = FittedWalls(config, placement, active);
                frame.layout.emplace(std::move(layout));
                std::unordered_map<index, int> bgZones;
                ssp<Plan> plan;
                const auto locateStart = MPI_Wtime();
                auto lanes = Locate(config, frame, acceptedTime, plan, bgZones, diagnostics);
                frame.locateSeconds = MPI_Wtime() - locateStart;
                frame.initialQueries = plan->Donors().Counters();
                context->LocalStage([&]
                                    {
                    for (size_t b = 0; b < bodies; ++b)
                        if (epoch.Foreground()[b].mesh)
                            sources[ids[b]] = PreparedDomainGeometry(epoch.Foreground()[b].mesh)
                                .WithActivity(*active.Foreground()[b], farZones[b].front()); });
                // The epoch already built the BG topology and published its
                // activity together with the FGs. Retain the original domain
                // context without a second contact discovery or mask exchange.
                using Numbering = CT::CartesianCellNumbering;
                std::vector<std::optional<Numbering::Input>> numerical;
                context->LocalStage([&]
                                    {
                    numerical.resize(1);
                    if (!bg) return;
                    if (diagnostics.repartitioned || counters.adapted)
                    {
                        auto space = CT::CartesianSpaceBatch::OwnerPrefix(epoch.BackgroundCells(), bg->space.Mesh().Topology().Context());
                        bg = CartesianDomainSource<dim>{space, CT::CartesianSolidMask<dim>::AllFluidLocal(space)};
                    }
                    O::InactiveBoundaryPolicy policy;
                    policy.kind = O::InactiveBoundaryPolicy::Kind::Classified;
                    policy.identity = 1;
                    policy.oversetZone = group.interfaceZone;
                    policy.physicalZone = [&](index, index face, index)
                    { return bgZones.at(face); };
                    auto projection = active.ProjectBackground(bg->space, policy);
                    sources[background] = PreparedDomainGeometry(bg->space, bg->solid, {}, fittedWalls)
                                             .WithActivity(std::move(projection), group.interfaceZone, epoch.Masks().BackgroundAge());
                    numerical[0].emplace(*sources[background]->Activity()); });
                auto numbering = Numbering::BuildBatch(MPIInfo(context->Communicator()), numerical, context);
                context->LocalStage([&]
                                    {
                    if (!bg) return;
                    sources[background] = sources[background]->WithCartesianNumbering(*numbering.front());
                    sources[background]->VisitSource([&](const auto &source)
                    {
                        if constexpr (std::is_same_v<std::decay_t<decltype(source)>, CartesianDomainSource<dim>>)
                            bg->numbering = source.numbering; }); });

                auto result = Connect(placement, frame, acceptedTime, plan, lanes);
                for (auto id : ids)
                    if (sources[id])
                    {
                        const auto &faces = *sources[id]->Activity();
                        diagnostics.owned += faces.Cells().NumOwned();
                        diagnostics.active += faces.NumActiveOwned();
                        diagnostics.receivers += faces.NumReceivers();
                    }
                return result;
            }

            void Publish(typename Manager::PreparedOversetUpdate &prepared, std::shared_ptr<Frame> next)
            {
                prepared.AttachConsumer(next, [next]
                                        { next->active.Validate(); });
                prepared.Commit();
                current = std::move(next);
            }

            void Update(const SimulationConfig &config, const DomainPlacement &placement, const OversetUpdateRequest &request,
                        OversetDiagnostics &diagnostics, real acceptedTime, const PrepareConsumer &consume) override
            {
                const auto start = MPI_Wtime();
                const auto &group = *config.TreeOverset();
                const auto &epoch = current->active.AssemblyEpoch();
                std::optional<O::BackgroundSizeUpdate> size;
                context->LocalStage([&]
                                    {
                    size = ResolveOversetSizing(config, limits, acceptedTime, epoch.Id()+2, request, legacySizing);
                    DNDS_check_throw_info(!request.partition || group.placement == "weightedSFC",
                                          "joint partition control requires weightedSFC placement"); });
                const auto begin = current->end, end = real(epoch.Id() + 2) * group.motionInterval;
                auto motion = group.motionInterval > 0 ? Motion(config, begin, end, acceptedTime) : epoch.Motion().Bodies();
                if (size && !request.replaceSizing)
                    AddPassive(config, begin, end, *size);
                auto prepared = manager.PrepareNext(std::move(motion), epoch.Motion().EndTimeId() + 1, size, request.partition);
                auto next = std::make_shared<Frame>(Frame{Active::Build(prepared.Candidate(), farZones), current->bg, begin, end, {}});
                Sources sources(config.Domains().size());
                next->sizeVersion = size ? size->version : current->sizeVersion;
                const auto projected = MPI_Wtime();
                diagnostics.assemblySeconds = projected - start;
                auto volume = Project(config, placement, sources, diagnostics, *next, acceptedTime);
                const auto planned = MPI_Wtime();
                diagnostics.projectionSeconds = planned - projected;
                const O::OversetTransition<dim> transition(prepared, current->active, next->active, false);
                std::optional<Geom::EntitySpace> bgCells, nextBgCells;
                if (current->bg)
                    bgCells = current->bg->space.Cells();
                if (next->bg)
                    nextBgCells = next->bg->space.Cells();
                const auto &numerics = config.Domains()[ids.back()].settings.numerics;
                const int degree = request.reconstruct && numerics.reconstruction == "variational" ? numerics.cfv.maxOrder : 0;
                const auto numbering = [](const auto &bg) -> OptionalRef<const Geom::Cartesian::CartesianCellNumbering>
                {
                    if (!bg || !bg->numbering)
                        return {};
                    return std::cref(*bg->numbering);
                };
                const auto transfer = CFV::CellAverageTransferPlan<dim>::Prepare(
                    transition, group.transferOrder, bgCells, nextBgCells, numbering(current->bg), numbering(next->bg), degree);
                const auto &stats = transfer.Counters();
                diagnostics.transferOrder = stats.transferOrder;
                diagnostics.prolongationOrder = stats.prolongationOrder;
                diagnostics.copies = stats.copies;
                diagnostics.prolongations = stats.prolongations;
                diagnostics.restrictions = stats.restrictions;
                diagnostics.foregroundGains = stats.foregroundGains;
                diagnostics.backgroundGains = stats.backgroundGains;
                diagnostics.backgroundGainPieces = stats.backgroundGainPieces;
                diagnostics.remoteSamples = stats.remoteSamples;
                diagnostics.samples = stats.samples;
                diagnostics.coordinateError = stats.coordinateError;
                diagnostics.foregroundLosses = stats.foregroundLosses;
                diagnostics.backgroundLossPieces = stats.backgroundLossPieces;
                diagnostics.mixedParents = stats.mixedParents;
                diagnostics.overlapSlots = stats.overlapSlots;
                diagnostics.closureError = stats.closureError;
                diagnostics.transferPlanSeconds = MPI_Wtime() - planned;
                consume(ids, transfer, std::move(sources), std::move(volume));
                transition.ValidateFor(prepared);
                Publish(prepared, std::move(next));
                diagnostics.seconds = MPI_Wtime() - start;
            }
        };

        template <int dim>
        std::vector<VolumeConnection> Assemble(const SimulationConfig &config, const DomainPlacement &placement,
                                               Sources &sources, OversetDiagnostics &diagnostics, std::unique_ptr<TreeOversetRuntime> &runtime, const OversetResume *resume)
        {
            const auto &group = *config.TreeOverset();
            const size_t bodies = group.foreground.size();
            const auto domain = [&](const std::string &name)
            {
                const auto &domains = config.Domains();
                return index(std::find_if(domains.begin(), domains.end(), [&](const auto &d)
                                          { return d.placement.name == name; }) -
                             domains.begin());
            };
            std::vector<index> ids;
            for (const auto &fg : group.foreground)
                ids.push_back(domain(fg.domain));
            const index background = domain(group.background);
            ids.push_back(background);

            // BG owners form the ordered prefix. Absent domains contribute
            // zero cells. Translate every result back to control ranks once.
            auto [ranks, context] = BackgroundOrdering(placement, background);
            using Tree = DT::DistributedDyadicTree<dim>;
            std::optional<CartesianDomainSource<dim>> bg;
            BackgroundDescription<dim> description{};
            R::Array<uint32_t> keys(R::RowLayout::Dense(0, dim + 1));
            context->LocalStage([&]
                                {
                if (sources[background])
                {
                    sources[background]->VisitSource([&](const auto &source)
                    {
                        if constexpr (std::is_same_v<std::decay_t<decltype(source)>, CartesianDomainSource<dim>>)
                            bg = source;
                    });
                    DNDS_check_throw_info(bg && bg->solid.Faces().NumActiveOwned() == bg->space.Cells().NumOwned(),
                                          "treeOverset requires an initially fluid background");
                    const auto &mesh = bg->space.Mesh();
                    description = BackgroundDescription<dim>::From(mesh);
                    keys = mesh.Topology().OwnedKeys();
                } });
            static_assert(std::is_trivially_copyable_v<BackgroundDescription<dim>>);
            MPI_Bcast(&description, sizeof(description), MPI_BYTE, 0, context->Communicator());
            const auto limits = AdmitOversetSizing(config, background, description.root.side, description.height);
            auto tree = Tree::FromOwnedArray(context, description.height, description.ordering, std::move(keys));
            std::vector<O::NativeForeground> foreground(bodies);
            std::vector<std::vector<int32_t>> farZones;
            std::vector<O::BodyMotion> stationary(bodies);
            std::vector<std::optional<CT::MaterialSizeInput>> sizing(bodies);
            std::vector<std::optional<R::Array<real>>> nodal(bodies);
            std::vector<size_t> zoneStart(bodies + 1);
            const MPIInfo control(context->Communicator());
            std::vector<ssp<Geom::UnstructuredMesh>> meshes(bodies);
            std::vector<std::optional<O::MaterialWallInput>> walls(bodies);
            MPI::LocalStage(control, [&]
                            {
            for (size_t b = 0; b < bodies; ++b)
            {
                const auto &body = group.foreground[b];
                const auto &source = sources[ids[b]];
                if (source)
                {
                    const auto &domain=config.Domains()[ids[b]].settings;
                    meshes[b]=source->UnstructuredOwner();
                    if(!body.wallZones.empty())
                        walls[b].emplace(O::MaterialWallInput{*meshes[b],
                            {body.domain,body.wallZones,NumericalWalls(domain),body.wallDistanceArchive,
                             body.wallDistanceSource=="archive",body.nodalDistanceError,domain.mesh.wallSearch,
                             domain.mesh.wallDistExecution},domain.equation.rans.model!="none"});
                }
                zoneStart[b + 1] = zoneStart[b] + body.wallZones.size() + body.farZones.size();
                farZones.emplace_back(body.farZones.begin(), body.farZones.end());
                stationary[b].path.dimension = dim;
                std::copy_n(description.root.origin.begin(), dim, stationary[b].path.center.data());
                stationary[b].referenceRadius = 2 * description.root.side;
            } });
            auto fields = O::MaterialWallDistance::PrepareBatch(context, dim, std::move(walls));
            MPI::LocalStage(control, [&]
                            {
                for(size_t b=0;b<bodies;++b)
                    if (meshes[b])
                    {
                        const auto &body=group.foreground[b];
                        nodal[b].emplace(AttachWallFields(meshes[b],std::move(fields[b]),
                                         config.Domains()[ids[b]].settings.equation.rans.model!="none"));
                        if(body.sizeField!="diameter" || body.averageMinPasses)
                            sizing[b].emplace(CT::MaterialSizeInput{*meshes[b],body.sizeField,body.averageMinPasses});
                    } });
            auto sizes = CT::PrepareMaterialSizes(context, sizing);
            std::vector<index> counts;
            MPI::LocalStage(control, [&]
                            {
                DNDS_check_throw_info(zoneStart.back() <= size_t(INT_MAX), "too many foreground zones");
                counts.resize(zoneStart.back());
                for (size_t b = 0; b < bodies; ++b)
                {
                    DNDS_check_throw_info(zoneStart[b+1] > zoneStart[b], "foreground has no wall or far zones");
                    const auto &cfg = group.foreground[b];
                    if (nodal[b])
                        foreground[b] = PrepareForeground(std::move(meshes[b]), cfg, std::move(*nodal[b]),
                                                          counts, zoneStart[b], std::move(sizes[b]));
                    foreground[b].boundary = {cfg.wallZones, {cfg.symmetrySide, cfg.symmetryZone, cfg.symmetryTolerance}};
                    if (cfg.symmetrySide >= 0)
                    {
                        const auto side = size_t(cfg.symmetrySide);
                        const auto &bc = config.Domains()[background].settings.boundaries;
                        const auto found = bc.find(std::to_string(description.zones.at(side)));
                        DNDS_check_throw_info(!description.periodic.at(side / 2) && found != bc.end() && found->second.kind == "slipWall",
                                              "fitted symmetry requires a nonperiodic BG slipWall side");
                        if (group.motionInterval > 0)
                        {
                            const auto &motion = config.Domains()[ids[b]].settings.motion;
                            bool fixed = !motion.trajectory && motion.translationVelocity[side / 2] == 0;
                            for (size_t j = 0; j < 3; ++j)
                            {
                                if (j != side / 2) fixed &= motion.angularVelocity[j] == 0;
                                if (j < dim) fixed &= description.root.axes[j][side / 2] == real(j == side / 2);
                            }
                            DNDS_check_throw_info(fixed, "fitted symmetry needs a plane-preserving constant rigid motion");
                        }
                    }
                } });
            if (!counts.empty())
                MPI::AllreduceInPlace<MPI::Reduction::Sum>(MPI::ContiguousView<index>{counts.data(), counts.size()}, control.comm);
            DNDS_check_throw_info(std::all_of(counts.begin(), counts.end(), [](index n)
                                              { return n > 0; }),
                                  "treeOverset wall or far zone is empty");
            O::OversetSettings settings;
            settings.backgroundZones.assign(description.zones.begin(), description.zones.end());
            std::copy_n(description.periodic.begin(), dim, settings.backgroundPeriodic.begin());
            settings.partition.loadEnabled = settings.partition.localityEnabled = group.placement == "weightedSFC";
            settings.partition.hardLoad = settings.partition.hardLocality = false;
            settings.partition.loadTolerance = group.loadTolerance;
            settings.partition.localityTolerance = group.localityTolerance;
            settings.forceInitialPartition = group.forceCuts;
            settings.forceIntervalPartition = group.forceIntervalCuts;
            settings.margins.displacement.assign(bodies, 0);
            settings.margins.backgroundMinActiveIntervals = uint32_t(group.backgroundMinActiveIntervals);
            settings.margins.overlap = group.overlap;
            settings.maximumOverlayBytesPerRank = uint64_t(group.maximumOverlayBytesPerRank);
            settings.margins.clearance = group.clearance;
            settings.margins.retainUncontestedTrace = false;
            settings.margins.buildErodedPermission = group.foregroundPolicy == "A";
            if (settings.margins.buildErodedPermission)
                settings.margins.foregroundPolicy = O::ForegroundPolicy::Staircase;

            if (group.foregroundPolicy == "B")
            {
                settings.margins.handoff.mode = group.suppressCompetition ? O::CompetitionMode::Suppress : O::CompetitionMode::Observe;
                settings.margins.handoff.nextGapError = group.nextGapError;
                settings.margins.handoff.additionalSites = [rule = CFV::TransferQuadrature{dim, group.transferOrder}](const auto &cell)
                { return rule.Sites(cell); };
            }
            auto owner = std::make_unique<RuntimeOwner<dim>>(context);
            owner->limits = limits;
            owner->backgroundRanks = int(placement.Group(background).ranks.size());
            const auto &cart = config.Domains()[background].settings.mesh.cartesian;
            if (!cart.meshSizeSources.empty())
            {
                Geom::Setup::PreparationFailures readFailure;
                if (bool(bg))
                    try
                    {
                        owner->passive = std::make_shared<CT::PreparedMeshSizing>(dim, cart, bg->space.Mesh().Topology().Context());
                        owner->materialRevision = owner->passive->Revision();
                    }
                    catch (...)
                    {
                        readFailure.Record();
                    }
                readFailure.Agree(context, "failed to read passive BG sizing");
                const auto comm = context->Communicator();
                uint64_t length = owner->materialRevision.size();
                MPI_Bcast(&length, 1, MPI_UINT64_T, 0, comm);
                context->LocalStage([&]
                                    {
                    DNDS_check_throw_info(length<=INT_MAX,"passive material revision too large");
                    owner->materialRevision.resize(length); });
                MPI_Bcast(owner->materialRevision.data(), int(length), MPI_CHAR, 0, comm);
            }
            owner->ids = std::move(ids);
            owner->ranks = std::move(ranks);
            owner->farZones = std::move(farZones);
            std::vector<Geom::ElementsGeometry::RigidPose> initial;
            uint64_t id = 0;
            real time = 0, begin = 0, end = group.motionInterval;
            std::optional<typename O::TreeOversetManager<dim>::AcceptedInterval> restore;
            if (resume)
                context->LocalStage([&]
                                    {
                    const auto &header=resume->header;
                    owner->legacySizing = !header.contains("sizing");
                    if(owner->legacySizing || !header.at("sizing").contains("version"))
                    {
                        DNDS_check_throw_info(cart.meshSizeSources.empty(),"historical restart cannot supply passive material identity");
                        for(const auto &fg:group.foreground)
                            DNDS_check_throw_info(fg.averageMinPasses==0 && (fg.sizeField=="diameter" || fg.sizeField=="minimumChord"),
                                                  "historical sizing has no smoothed or new metric");
                    }
                    id=header.at("epoch").get<uint64_t>();
                    time=header.at("time").get<real>();
                    begin=header.at("begin").get<real>();
                    end=header.at("end").get<real>();
                    DNDS_check_throw_info(id<UINT64_MAX-1 && begin==real(id)*group.motionInterval &&
                                          end==real(id+1)*group.motionInterval &&
                                          (!group.motionInterval || end>begin),
                                          "incompatible overset restart interval");
                    settings.partition=ReadOversetPartition(header.at("partition"));
                    DNDS_check_throw_info(group.placement=="weightedSFC" ||
                                          (!settings.partition.loadEnabled && !settings.partition.localityEnabled),
                                          "restored partition policy requires joint placement");
                    auto &history=restore.emplace();
                    history.epoch=id;
                    const auto last=header.at("lastMigration").get<uint64_t>();
                    if (last!=UINT64_MAX) history.lastMigration=last;
                    history.masks=[&](const auto &overlay)
                    {return resume->Join(owner->ids,overlay,group.backgroundMinActiveIntervals>0);}; });
            if (group.motionInterval > 0)
            {
                stationary = owner->Motion(config, begin, end, time, std::ref(initial));
                for (size_t b = 0; b < bodies; ++b)
                    settings.margins.displacement[b] = group.foreground[b].displacement;
            }
            std::optional<O::BackgroundSizeUpdate> size;
            if (!resume)
                context->LocalStage([&]
                                    { size = ResolveOversetSizing(config, limits, begin, 1); });
            if (size)
            {
                size->settings.allowCoarsening = false;
                size->settings.redistributeRefinement = true;
                owner->AddPassive(config, begin, end, *size);
            }
            auto prepared = owner->manager.PrepareInitial(std::move(tree), description.root, std::move(foreground),
                                                          settings, std::move(stationary), id, id + 1, std::move(initial), size, {}, restore);
            using Frame = typename RuntimeOwner<dim>::Frame;
            if (size && std::getenv("DNDS_CAUCHY_PROFILE_CARTESIAN_SETUP"))
                CT::ReportConstruction("fitted", cart, prepared.Candidate().Counters().size.tree, MPIInfo(context->Communicator()).rank);
            auto next = std::make_shared<Frame>(Frame{O::ActiveAssembly<dim>::Build(prepared.Candidate(), owner->farZones), std::move(bg), begin, end, {}});
            if (resume)
                next->sizeVersion = resume->header.at("sizeVersion").get<uint64_t>();
            else if (size)
                next->sizeVersion = size->version;
            auto result = owner->Project(config, placement, sources, diagnostics, *next, time);
            owner->Publish(prepared, std::move(next));
            if (resume)
                context->LocalStage([&]
                                    {
                                        auto expected = owner->Checkpoint(config, time);
                                        // A legacy input has still passed the explicit material-field
                                        // admission above. Upgrade it at the next checkpoint.
                                        if(expected.contains("sizing") && !resume->header.at("sizing").contains("version"))
                                        {
                                            auto &s=expected["sizing"];
                                            s.erase("passive");
                                            s.erase("version");
                                            for(auto &fg:s.at("sources"))fg.erase("averageMinPasses");
                                        }
                                        if (!resume->header.contains("wallFields")) expected.erase("wallFields");
                                        DNDS_check_throw_info(expected == resume->header,
                                                            "overset restart trajectory, phase or controller history differs"); });
            runtime = std::move(owner);
            return result;
        }
    }

    std::vector<VolumeConnection> PrepareStaticTreeOverset(const SimulationConfig &config, const DomainPlacement &placement,
                                                           Sources &sources, OversetDiagnostics &diagnostics, std::unique_ptr<TreeOversetRuntime> &runtime, const OversetResume *resume)
    {
        if (!config.TreeOverset())
            return {};
        const auto start = MPI_Wtime();
        const auto &name = config.TreeOverset()->background;
        const auto &domains = config.Domains();
        const auto bg = std::find_if(domains.begin(), domains.end(), [&](const auto &d)
                                     { return d.placement.name == name; });
        auto result = bg->settings.mesh.dimension == 2 ? Assemble<2>(config, placement, sources, diagnostics, runtime, resume)
                                                       : Assemble<3>(config, placement, sources, diagnostics, runtime, resume);
        diagnostics.seconds = MPI_Wtime() - start;
        return result;
    }
}
