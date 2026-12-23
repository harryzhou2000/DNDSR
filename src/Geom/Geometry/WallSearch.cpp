#include "WallSearch.hpp"
#include "Geom/Boundary/PreparedBoundaryQueries.hpp"
#include "Geom/Unstructured/UnstructuredMesh.hpp"
#include <numeric>

namespace DNDS::Geom
{
    namespace WallSearchDetail
    {
        /// Point-query reference transport retained for fitted wall profiles.
        /// Only unresolved radii advance. Idle ranks serve all execution batches.
        NodalWallResult PointQuery(const Context &context, const WallSelection &selected,
                                   const std::vector<tPoint> &points, int concurrency)
        {
            const MPIInfo mpi(context->Communicator());
            NodalWallResult result;
            Runtime::Array<real> coordinates;
            std::vector<std::pair<index, index>> identities;
            real extent = 0;
            context->LocalStage([&]
                                {
                result.name=selected.name;
                result.owned.resize(points.size());
                const auto width=3*selected.vertices;
                coordinates=Runtime::Array<real>(Runtime::RowLayout::Dense(selected.patches.size(),width));
                auto write=coordinates.Write();
                for(size_t i=0;i<selected.patches.size();++i)
                {
                    const auto &f=selected.patches[i];
                    std::copy_n(f.xyz.data(),width,write.View().Row(i));
                    identities.emplace_back(f.source,f.piece);
                    extent=std::max(extent,f.xyz.cwiseAbs().maxCoeff());
                }
                for(const auto &p:points)extent=std::max(extent,p.cwiseAbs().maxCoeff()); });
            auto source = BoundaryGeometry::FromOwnedPatchUnion(selected.vertices, std::move(coordinates), context, identities);
            if (!source.GlobalPrimitiveCount())
                return result;
            const real length = 4 * MPI::AllreduceValue<MPI::Reduction::Max>(extent, mpi.comm);
            context->Preflight(std::isfinite(length) && length > 0, "invalid wall query extent");
            const auto service = PreparedBoundaryQueries::Prepare(std::move(source), context);
            const int batches = concurrency == 1 ? mpi.size : std::min(mpi.size, std::max(1, concurrency));
            for (int batch = 0; batch < batches; ++batch)
            {
                std::vector<index> pending;
                context->LocalStage([&]
                                    {
                    if(mpi.rank%batches!=batch)return;
                    pending.resize(points.size());
                    std::iota(pending.begin(),pending.end(),index(0)); });
                for (int pass = 0; MPI::AllreduceValue<MPI::Reduction::Max>(index(pending.size()), mpi.comm); ++pass)
                {
                    context->Preflight(pass <= 9, "wall search did not cover the mesh");
                    const auto radius = std::ldexp(length, pass - 8);
                    std::vector<BoundaryNearestQuery> requests;
                    context->LocalStage([&]
                                        {
                        requests.reserve(pending.size());
                        for(const auto row:pending) requests.push_back({0,ElementsGeometry::GeometryPoint::FromCoordinates(points[row]),radius}); });
                    BoundaryQueryCounters counters;
                    const auto hits = service.NearestWithin(requests, &counters);
                    result.counters.localTests += counters.exactPrimitiveTests;
                    result.counters.requestBytes += counters.pointSentBytes;
                    // Headers include both request descriptors and hit/miss
                    // records. Keep them separate from points and winners.
                    result.counters.controlBytes += counters.headers.sentBytes + counters.controls.sentBytes +
                                                    counters.controls.countMetadataBytes + counters.headers.countMetadataBytes;
                    result.counters.replyBytes += counters.winnerReceivedBytes;
                    result.counters.rounds += counters.rounds;
                    context->LocalStage([&]
                                        {
                        size_t remaining=0;
                        for(size_t j=0;j<hits.size();++j)
                        {
                            const auto row=pending[j];
                            if(!hits[j]) {pending[remaining++]=row;continue;}
                            auto &dst=result.owned[row];
                            const auto &hit=*hits[j];
                            dst.source=hit.primitive.sourceElement;
                            dst.piece=hit.primitive.piece;
                            dst.displacement=points[row]-hit.closest.Point().Approximate().value;
                            dst.distance=dst.displacement.norm();
                            const auto interval=hit.closest.Distance();
                            dst.absoluteError=std::nextafter(std::max(dst.distance-interval.lower,interval.upper-dst.distance),
                                                             std::numeric_limits<real>::infinity());
                        }
                        pending.resize(remaining); });
                }
            }
            return result;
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
                const auto &other = selections[j];
                bool equal = source.vertices == other.vertices && source.patches.size() == other.patches.size();
                for (size_t k = 0; equal && k < source.patches.size(); ++k)
                {
                    const auto &a = source.patches[k], &b = other.patches[k];
                    equal = a.source == b.source && a.piece == b.piece && a.xyz == b.xyz;
                }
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
