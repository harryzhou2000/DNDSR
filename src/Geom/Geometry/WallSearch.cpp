#include "WallPointBatch.hpp"
#include "Geom/Setup/MeshGroup.hpp"
#include "Geom/Boundary/BoundaryGeometryData.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"
#include "Geom/Boundary/PreparedBoundaryQueries.hpp"
#include "Geom/Unstructured/UnstructuredMesh.hpp"
#include <numeric>

namespace DNDS::Geom
{
    namespace WallSearchDetail
    {
        bool SamePatches(const WallSelection &a, const WallSelection &b)
        {
            if (a.vertices != b.vertices || a.patches.size() != b.patches.size())
                return false;
            for (size_t k = 0; k < a.patches.size(); ++k)
            {
                const auto &x = a.patches[k], &y = b.patches[k];
                if (x.source != y.source || x.piece != y.piece || !(x.xyz == y.xyz))
                    return false;
            }
            return true;
        }

        namespace
        {
            struct PointLane : Setup::MeshMember
            {
                const PointSource &source;
                int waves;
                real extent = 0;
                std::vector<index> pending;
                NodalWallResult result;
                explicit PointLane(const PointSource &input) : MeshMember(input.mpi), source(input),
                                                               waves(input.concurrency == 1 ? mpi.size : std::min(mpi.size, std::max(1, input.concurrency))) {}

                DNDS_LOCAL_OPERATOR std::string Describe() const
                {
                    DNDS_check_throw_info(source.concurrency >= 0, "invalid wall concurrency");
                    return std::to_string(source.concurrency) + "/" + source.wall.name;
                }

                DNDS_LOCAL_OPERATOR void Fill(Runtime::Array<real>::WriteLease &coordinates,
                                              std::vector<std::pair<index, index>> &identities, std::vector<index> &groups)
                {
                    result.name = source.wall.name;
                    result.owned.resize(source.points.size());
                    for (const auto &patch : source.wall.patches)
                    {
                        const index row = index(identities.size());
                        std::copy_n(patch.xyz.data(), 3 * source.wall.vertices, coordinates.View().Row(row));
                        identities.emplace_back(patch.source, patch.piece);
                        groups.push_back(index(slot));
                        extent = std::max(extent, patch.xyz.cwiseAbs().maxCoeff());
                    }
                    for (const auto &p : source.points)
                    {
                        DNDS_check_throw_info(p.allFinite(), "nonfinite wall query coordinate");
                        extent = std::max(extent, p.cwiseAbs().maxCoeff());
                    }
                }

                DNDS_LOCAL_OPERATOR void Start(int wave)
                {
                    pending.clear();
                    if (mpi.rank % waves != wave)
                        return;
                    pending.resize(source.points.size());
                    std::iota(pending.begin(), pending.end(), index(0));
                }

                DNDS_LOCAL_OPERATOR void Append(std::vector<BoundaryNearestQuery> &queries, real radius) const
                {
                    for (auto row : pending)
                        queries.push_back({index(slot), ElementsGeometry::GeometryPoint::FromCoordinates(source.points[row]), radius});
                }

                DNDS_LOCAL_OPERATOR void Consume(const std::vector<std::optional<BoundaryNearestWitness>> &hits,
                                                 size_t &cursor)
                {
                    size_t remaining = 0;
                    for (auto row : pending)
                    {
                        const auto &reply = hits.at(cursor++);
                        if (!reply)
                        {
                            pending[remaining++] = row;
                            continue;
                        }
                        const auto &hit = *reply;
                        DNDS_check_throw_info(hit.primitive.bodyId == index(slot), "wall reply crossed query groups");
                        auto &dst = result.owned[row];
                        dst.source = hit.primitive.sourceElement;
                        dst.piece = hit.primitive.piece;
                        dst.displacement = source.points[row] - hit.closest.Point().Approximate().value;
                        dst.distance = dst.displacement.norm();
                        const auto interval = hit.closest.Distance();
                        dst.absoluteError = std::nextafter(std::max(dst.distance - interval.lower, interval.upper - dst.distance),
                                                           std::numeric_limits<real>::infinity());
                    }
                    pending.resize(remaining);
                }
            };
        }

        std::vector<NodalWallResult> PointQueryBatch(const Context &control, int dimension,
                                                     const std::vector<std::optional<PointSource>> &sources,
                                                     WallSearchCounters &counters)
        {
            const MPIInfo mpi(control->Communicator());
            Setup::MeshGroup<PointLane> batch(mpi, control, sources);
            std::vector<NodalWallResult> result;
            std::vector<real> lengths;
            std::vector<std::pair<index, index>> identities;
            std::vector<index> groups;
            Runtime::Array<real> coordinates;
            int waves = 0;
            MPI::LocalStage(mpi, [&]
                            {
                DNDS_check_throw_info(dimension==2 || dimension==3,"invalid point-query dimension");
                result.resize(sources.size());
                lengths.resize(sources.size());
                size_t count=0;
                for(PointLane &lane : batch.members)
                {
                    DNDS_check_throw_info(lane.source.wall.vertices==dimension,"inconsistent wall geometry dimension");
                    count=CheckedSize::Add(count,lane.source.wall.patches.size());
                    waves=std::max(waves,lane.waves);
                }
                identities.reserve(count);
                groups.reserve(count);
                coordinates=Runtime::Array<real>(Runtime::RowLayout::Dense(count,3*dimension));
                auto write=coordinates.Write();
                for(PointLane &lane : batch.members)
                {
                    lane.Fill(write,identities,groups);
                    lengths[lane.slot]=4*lane.extent;
                } });
            waves = MPI::AllreduceValue<MPI::Reduction::Max>(waves, mpi.comm);
            if (!waves)
                return result;
            MPI::AllreduceInPlace<MPI::Reduction::Max>(MPI::ContiguousView<real>{lengths.data(), lengths.size()}, mpi.comm);
            auto source = Detail::BoundaryGeometryBuilder::PatchGroups(dimension, std::move(coordinates), control,
                                                                       identities, sources.size(), groups);
            if (source.GlobalPrimitiveCount())
            {
                std::vector<std::reference_wrapper<PointLane>> active;
                MPI::LocalStage(mpi, [&]
                                {
                    for (PointLane &lane : batch.members)
                        if (source.Bodies().at(lane.slot).primitives)
                        {
                            const real length=lengths[lane.slot];
                            DNDS_check_throw_info(std::isfinite(length) && length>0,"invalid wall query extent");
                            active.push_back(lane);
                        } });
                const auto service = PreparedBoundaryQueries::Prepare(std::move(source), control);
                for (int wave = 0; wave < waves; ++wave)
                {
                    MPI::LocalStage(mpi, [&]
                                    { for (PointLane &lane : active) lane.Start(wave); });
                    for (int pass = 0;; ++pass)
                    {
                        int pending = 0;
                        for (const PointLane &lane : active)
                            pending |= !lane.pending.empty();
                        if (!MPI::AllreduceValue<MPI::Reduction::Max>(pending, mpi.comm))
                            break;
                        DNDS_check_throw_info(pass <= 9, "wall search did not cover the mesh");
                        std::vector<BoundaryNearestQuery> queries;
                        MPI::LocalStage(mpi, [&]
                                        {
                            for (const PointLane &lane : active)
                                lane.Append(queries,std::ldexp(lengths[lane.slot],pass-8)); });
                        BoundaryQueryCounters measured;
                        const auto hits = service.NearestWithin(queries, &measured);
                        counters.localTests += measured.exactPrimitiveTests;
                        counters.requestBytes += measured.pointSentBytes;
                        counters.controlBytes += measured.headers.sentBytes + measured.controls.sentBytes +
                                                 measured.controls.countMetadataBytes + measured.headers.countMetadataBytes;
                        counters.replyBytes += measured.winnerReceivedBytes;
                        counters.rounds += measured.rounds;
                        MPI::LocalStage(mpi, [&]
                                        {
                            size_t cursor=0;
                            for (PointLane &lane : active) lane.Consume(hits,cursor);
                            DNDS_check_throw_info(cursor==hits.size(),"unexpected wall query reply count"); });
                    }
                }
            }
            for (PointLane &lane : batch.members)
                result[lane.slot] = std::move(lane.result);
            return result;
        }

        NodalWallResult PointQuery(const Context &context, const WallSelection &selected,
                                   const std::vector<tPoint> &points, int concurrency)
        {
            WallSearchCounters counters;
            auto result = PointQueryBatch(context, selected.vertices,
                                          {PointSource{MPIInfo(context->Communicator()), selected, points, concurrency}}, counters);
            result.front().counters = counters;
            return std::move(result.front());
        }
    }

    std::vector<NodalWallResult> SearchWallDistance(const std::shared_ptr<Runtime::CommunicationContext> &context,
                                                    const std::vector<WallSelection> &selections,
                                                    const std::vector<tPoint> &points,
                                                    const WallSearchOptions &search, int execution, index pointBatchSize)
    {
        const MPIInfo mpi(context->Communicator());
        Setup::AgreeControl(context, search.backend);
        Setup::AgreeControl(context, std::array<uint64_t, 3>{selections.size(), uint64_t(execution), uint64_t(pointBatchSize)});
        context->Preflight(execution >= 0 && pointBatchSize >= 0 && (!pointBatchSize || search.backend == "distributedBVH") &&
                               (search.backend == "automatic" || search.backend == "legacyReplicated" ||
                                search.backend == "pointQuery" || search.backend == "distributedBVH"),
                           "invalid wall search settings");
        std::vector<NodalWallResult> results;
        context->LocalStage([&]
                            {
            for (const auto &point : points)
                DNDS_check_throw_info(point.allFinite(), "nonfinite wall query coordinate");
            results.reserve(selections.size()); });
        for (size_t i = 0; i < selections.size(); ++i)
        {
            const auto &source = selections[i];
            Setup::AgreeControl(context, source.name);
            Setup::AgreeControl(context, std::array<uint64_t, 1>{uint64_t(source.vertices)});
            context->Preflight(source.vertices == 2 || source.vertices == 3, "invalid wall patch dimension");
            // Within this call frame, units, representation and generation are
            // fixed. Share only identical persistent sources on every rank.
            bool reused = false;
            for (size_t j = 0; j < i; ++j)
            {
                const auto equal = WallSearchDetail::SamePatches(source, selections[j]);
                if (!MPI::AllreduceValue<MPI::Reduction::Min>(int(equal), mpi.comm))
                    continue;
                context->LocalStage([&]
                                    {results.push_back(results[j]);results.back().name=source.name;results.back().counters={}; });
                reused = true;
                break;
            }
            if (reused)
                continue;
            if (search.backend == "distributedBVH")
                results.push_back(WallSearchDetail::Distributed(context, source, points, search, execution, pointBatchSize));
            else if (search.backend == "pointQuery")
                results.push_back(WallSearchDetail::PointQuery(context, source, points, execution));
            else
                results.push_back(WallSearchDetail::Replicated(context, source, points, execution));
        }
        return results;
    }

    std::vector<NodalWallResult> UnstructuredMesh::SearchNodeWallDistance(const std::vector<WallSelection> &selections,
                                                                          const WallSearchOptions &search, int execution) const
    {
        auto context = Runtime::CommunicationContext::Duplicate(mpi.comm);
        std::vector<tPoint> points;
        context->LocalStage([&]
                            {
            const auto state=CurrentNativeState();
            DNDS_check_throw_info(state,"unpublished mesh in wall search");
            const auto &view=state->BorrowHostView();
            points.resize(NumNode());
            for(index i=0;i<NumNode();++i) points[i]=view.Coord(i); });
        return SearchWallDistance(context, selections, points, search, execution);
    }
}
