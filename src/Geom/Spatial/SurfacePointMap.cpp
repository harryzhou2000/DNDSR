#include "Geom/Spatial/SurfacePointMap.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"
#include "DNDS/Runtime/Communication/SparseBatchExchange.hpp"
#include "DNDS/Core/OMP.hpp"
#include "Geom/Setup/QueryRound.hpp"
#include <cstring>

namespace DNDS::Geom
{
    namespace R = Runtime;
    namespace Detail
    {
        struct SurfacePatchData
        {
            std::vector<SurfaceElementRecord> elements;
            R::Array<real> coordinates;
            std::shared_ptr<const R::Array<real>::ReadLease> read;
            RigidPose pose;
            std::shared_ptr<const BoundingBoxTree> tree;
            real diameter = 0;
            ElementGeometryView Geometry(index iElement) const
            {
                DNDS_check_throw_info(iElement >= 0 && iElement < index(elements.size()), "surface element outside snapshot");
                const auto row = read->BorrowRow(iElement);
                return {elements[size_t(iElement)].type, row.data(), row.size() / 3};
            }
            void BuildIndex(BoundingBoxBackend backend)
            {
                std::vector<SpatialBox> boxes(elements.size());
                diameter = 0;
                OMP::ForSetupRows(0, index(elements.size()), [&](index iElement)
                                  { boxes[size_t(iElement)] = Geometry(iElement).Bounds(); });
                for (const auto &box : boxes)
                    diameter = std::max(diameter, (box.upper - box.lower).norm());
                tree = std::make_shared<BoundingBoxTree>(boxes, backend);
            }
        };
        struct SurfacePointMapData
        {
            SurfacePatch surface;
            std::vector<SurfacePointMatch> matches;
            explicit SurfacePointMapData(SurfacePatch s) : surface(std::move(s)) {}
        };
        struct DistributedSurfacePointMapData : SurfacePointMapData
        {
            MPIInfo mpi;
            std::shared_ptr<R::CommunicationContext> context;
            DistributedSurfacePointMapData(SurfacePatch s, MPIInfo m, std::shared_ptr<R::CommunicationContext> c)
                : SurfacePointMapData(std::move(s)), mpi(m), context(std::move(c)) {}
        };
    }
    namespace
    {
        void CheckQueries(const R::Array<real> &points, const R::Array<index> &ids)
        {
            DNDS_check_throw_info(points.GetDevice() == R::Device::Host() && ids.GetDevice() == R::Device::Host() &&
                                      points.Layout().Kind() == R::RowLayoutKind::Table && points.Layout().Width() == 3 &&
                                      ids.Layout().Kind() == R::RowLayoutKind::Table && ids.Layout().Width() == 1 &&
                                      points.RowCount() == ids.RowCount(),
                                  "surface queries require host points[N,3] and IDs[N,1]");
            auto p = points.Read();
            auto k = ids.Read();
            const auto coordinates = p.View<R::FixedRows<3>>();
            const auto queryKeys = k.View<R::FixedRows<1>>();
            std::vector<index> keys(size_t(ids.RowCount()));
            OMP::ForSetupRows(0, points.RowCount(), [&](index iQuery)
                              {
                DNDS_check_throw_info(tPoint(coordinates(iQuery, 0), coordinates(iQuery, 1), coordinates(iQuery, 2)).allFinite(), "nonfinite surface query");
                keys[size_t(iQuery)] = queryKeys(iQuery, 0); });
            std::sort(keys.begin(), keys.end());
            DNDS_check_throw_info(std::adjacent_find(keys.begin(), keys.end()) == keys.end(), "duplicate local surface query ID");
        }
    }
    void SurfaceSearchSettings::Validate() const
    {
        PointProjectionSettings::Validate();
        DNDS_check_throw_info(requestBytes >= 5 * sizeof(uint64_t) && replyBytes >= 17 * sizeof(uint64_t),
                              "surface search cannot fit one query or proposal");
        DNDS_check_throw_info(coarseBoxesPerRank >= 1 && coarseBoxesPerRank <= 10, "invalid surface coarse-box count");
    }
    SurfacePatch SurfacePatch::Create(std::vector<SurfaceElementRecord> elements, R::Array<real> coordinates, RigidPose pose, BoundingBoxBackend backend)
    {
        pose.Validate();
        DNDS_check_throw_info(coordinates.GetDevice() == R::Device::Host() && coordinates.RowCount() == index(elements.size()), "surface coordinate row count or placement differs");
        auto data = std::make_shared<Detail::SurfacePatchData>();
        data->elements = std::move(elements);
        data->coordinates = std::move(coordinates);
        data->pose = pose;
        data->read = std::make_shared<const R::Array<real>::ReadLease>(data->coordinates.Read());
        std::vector<index> keys(data->elements.size());
        OMP::ForSetupRows(0, index(data->elements.size()), [&](index iElement)
                          {
            const auto row = data->read->BorrowRow(iElement);
            DNDS_check_throw_info(row.size() % 3 == 0, "surface coordinate row is not a node triple sequence");
            data->Geometry(iElement).Validate();
            keys[size_t(iElement)] = data->elements[size_t(iElement)].id; });
        std::sort(keys.begin(), keys.end());
        DNDS_check_throw_info(std::adjacent_find(keys.begin(), keys.end()) == keys.end(), "duplicate local surface element ID");
        data->BuildIndex(backend);
        return SurfacePatch(std::move(data));
    }
    SurfacePatch SurfacePatch::WithPose(RigidPose pose) const
    {
        pose.Validate();
        auto data = std::make_shared<Detail::SurfacePatchData>(*_data);
        data->pose = pose;
        // Rigid placement preserves reference geometry and point distances.
        // Keep its immutable local BVH; transform queries instead of rebuilding.
        return SurfacePatch(std::move(data));
    }
    SurfacePatch SurfacePatch::WithBackend(BoundingBoxBackend backend) const
    {
        auto data = std::make_shared<Detail::SurfacePatchData>(*_data);
        data->BuildIndex(backend);
        return SurfacePatch(std::move(data));
    }
    BoundingBoxBackend SurfacePatch::Backend() const { return _data->tree->Backend(); }
    index SurfacePatch::Size() const { return index(_data->elements.size()); }
    SurfaceElementRecord SurfacePatch::Element(index iElement) const
    {
        DNDS_check_throw_info(iElement >= 0 && iElement < Size(), "surface element outside snapshot");
        return _data->elements[size_t(iElement)];
    }
    ElementGeometryView SurfacePatch::Geometry(index iElement) const { return _data->Geometry(iElement); }
    RigidPose SurfacePatch::Pose() const { return _data->pose; }

    std::optional<SurfacePointMatch> ResolveSurfaceMatches(const std::vector<SurfaceMatchProposal> &proposals, real distanceTolerance)
    {
        DNDS_check_throw_info(std::isfinite(distanceTolerance) && distanceTolerance >= 0, "invalid donor arbitration tolerance");
        real closest = std::numeric_limits<real>::infinity();
        for (const auto &proposal : proposals)
        {
            DNDS_check_throw_info(std::isfinite(proposal.match.distance) && proposal.match.distance >= 0, "invalid donor proposal distance");
            closest = std::min(closest, proposal.match.distance);
        }
        std::optional<SurfacePointMatch> best;
        index interiors = 0;
        for (const auto &[candidate, interior] : proposals)
        {
            if (candidate.distance > closest + distanceTolerance)
                continue;
            interiors += interior;
            DNDS_check_throw_info(interiors <= 1, "ambiguous surface element interiors");
            if (!best || candidate.elementId < best->elementId)
                best = candidate;
        }
        return best;
    }
    SurfacePointMap SurfacePointMap::Match(SurfacePatch surface, const R::Array<real> &points, const R::Array<index> &queryIds, SurfaceSearchSettings settings)
    {
        settings.Validate();
        CheckQueries(points, queryIds);
        auto pointRead = points.Read();
        auto idRead = queryIds.Read();
        const auto p = pointRead.View<R::FixedRows<3>>();
        const auto ids = idRead.View<R::FixedRows<1>>();
        auto data = std::make_shared<Detail::SurfacePointMapData>(surface);
        data->matches.resize(size_t(points.RowCount()));
        // The spatial index is eagerly built; each query owns its proposal
        // scratch and output row. No lazy BVH mutation or shared append occurs.
        OMP::ForSetupRows(0, points.RowCount(), [&](index iQuery)
                          {
            const tPoint world{p(iQuery, 0), p(iQuery, 1), p(iQuery, 2)};
            const tPoint referenceQuery = surface.Pose().Inverse(world);
            std::vector<SurfaceMatchProposal> proposals;
            surface._data->tree->Query(referenceQuery, settings.maxGap + ElementGeometryView::ReferencePadding(surface._data->diameter, settings.referenceTolerance), [&](index iElement)
                                       {
                const auto geometry = surface.Geometry(iElement);
                const auto projection = geometry.Project(referenceQuery,settings);
                if (!projection.Accepted())
                    return;
                proposals.push_back({{ids(iQuery,0),iElement,surface.Element(iElement).id,0,projection.reference,
                                      surface.Pose().Apply(projection.point),projection.point,surface.Pose().rotation * projection.normal,projection.distance},
                                     geometry.ContainsReference(projection.reference,-std::max(settings.referenceTolerance,32*std::numeric_limits<real>::epsilon()))}); });
            const auto match = ResolveSurfaceMatches(proposals, settings.projectionTolerance);
            DNDS_check_throw_info(match, "uncovered surface query " + std::to_string(ids(iQuery, 0)));
            data->matches[size_t(iQuery)] = *match; });
        return SurfacePointMap(std::move(data));
    }
    index SurfacePointMap::Size() const { return index(_data->matches.size()); }
    SurfacePointMatch SurfacePointMap::Get(index iQuery) const
    {
        DNDS_check_throw_info(iQuery >= 0 && iQuery < Size(), "surface query outside map");
        return _data->matches[size_t(iQuery)];
    }
    void SurfacePointMap::ValidateFor(const SurfacePatch &active) const { DNDS_check_throw_info(active.Same(_data->surface), "active surface snapshot or pose differs from map"); }

    DistributedSurfacePointMap DistributedSurfacePointMap::Match(MPIInfo mpi, SurfacePatch surface, const R::Array<real> &points,
                                                                 const R::Array<index> &queryIds, SurfaceRoutingMode mode, SurfaceSearchSettings settings,
                                                                 std::shared_ptr<R::CommunicationContext> communication)
    {
        const bool checks = !communication || communication->ChecksCollectivePreflight();
        // Search owns a distinct tag namespace: the caller may retain bindings
        // on its coupling context. Construction agrees policy before local
        // stages; inherit the mode, never borrow occupied tags.
        auto context = std::make_shared<R::CommunicationContext>(mpi.comm, checks);
        context->LocalStage([&]
                            {
            int relation = MPI_UNEQUAL;
            DNDS_check_throw_info(MPI_Comm_compare(mpi.comm, communication ? communication->Communicator() : context->Communicator(), &relation) == MPI_SUCCESS &&
                                      (relation == MPI_IDENT || relation == MPI_CONGRUENT),
                                  "surface communication context has different ranks/order"); });
        std::optional<R::Array<real>::ReadLease> pointRead;
        std::optional<R::Array<index>::ReadLease> idRead;
        context->LocalStage([&]
                            {
            settings.Validate();
            CheckQueries(points, queryIds);
            DNDS_check_throw_info(mode == SurfaceRoutingMode::CoarseBoxes || mode == SurfaceRoutingMode::AllGatherSurface,"unknown surface routing mode");
            pointRead.emplace(points.Read());
            idRead.emplace(queryIds.Read()); });
        real controls[]{real(int(mode)), settings.maxGap, settings.referenceTolerance, settings.projectionTolerance, real(settings.maxIterations), real(settings.coarseBoxesPerRank)};
        real low[6], high[6];
        MPI_Allreduce(controls, low, 6, DNDS_MPI_REAL, MPI_MIN, mpi.comm);
        MPI_Allreduce(controls, high, 6, DNDS_MPI_REAL, MPI_MAX, mpi.comm);
        for (int i = 0; i < 6; ++i)
            DNDS_check_throw_info(low[i] == high[i], "distributed surface settings differ across ranks");
        const auto queries = pointRead->View<R::FixedRows<3>>();
        const auto ids = idRead->View<R::FixedRows<1>>();
        R::Array<index> elements;
        R::Array<real> geometry;
        std::vector<SpatialBox> localBounds;
        SpatialBox coarse;
        context->LocalStage([&]
                            {
            if (mode == SurfaceRoutingMode::CoarseBoxes)
            {
                // Sparse search keeps geometry and its reference BVH on the
                // owning rank. Only coarse world boxes need updating for pose.
                localBounds.resize(size_t(surface.Size()));
                for (index iElement = 0; iElement < surface.Size(); ++iElement)
                {
                    localBounds[size_t(iElement)] = surface.Geometry(iElement).Bounds(surface.Pose(), settings.referenceTolerance);
                    coarse.Add(localBounds[size_t(iElement)]);
                }
                return;
            }
            // Phase 1: fixed records for the current <=4-node family.
            // Integer columns: owner element row, persistent ID, type, nodes,
            // geometry rank. Real columns: coordinates[12], rotation[9],
            // translation[3]. These contain no volume-cell or equation state.
            elements = R::Array<index>(R::RowLayout::Dense(surface.Size(),5));
            geometry = R::Array<real>(R::RowLayout::Dense(surface.Size(),24));
            auto e = elements.Write();
            auto g = geometry.Write();
            for (index iElement = 0; iElement < surface.Size(); ++iElement)
            {
                const auto shape = surface.Geometry(iElement);
                const auto coords = shape.Coordinates();
                const auto pose = surface.Pose();
                const index key[]{iElement,surface.Element(iElement).id,index(shape.Type()),coords.cols(),mpi.rank};
                std::copy_n(key,5,e.View()[iElement].data());
                std::fill(g.View()[iElement].begin(),g.View()[iElement].end(),0);
                std::copy_n(coords.data(),3*coords.cols(),g.View()[iElement].data());
                for (int row = 0; row < 3; ++row)
                {
                    g.View()(iElement,21+row) = pose.translation[row];
                    for (int col = 0; col < 3; ++col) g.View()(iElement,12+3*row+col) = pose.rotation(row,col);
                }
            } });
        // Phase 2: route geometry to query owners for the dense baseline, or
        // route only candidate queries to geometry owners for coarse routing.
        std::vector<std::vector<SurfaceMatchProposal>> byQuery;
        context->LocalStage([&]
                            { byQuery.resize(points.RowCount()); });
        auto project = [&](const ElementGeometryView &shape, const RigidPose &pose, index element, index id,
                           int owner, const tPoint &reference) -> std::optional<SurfaceMatchProposal>
        {
            const auto p = shape.Project(reference, settings);
            if (!p.Accepted())
                return {};
            return SurfaceMatchProposal{{0, element, id, owner, p.reference, pose.Apply(p.point), p.point, pose.rotation * p.normal, p.distance},
                                        shape.ContainsReference(p.reference, -std::max(settings.referenceTolerance, 32 * std::numeric_limits<real>::epsilon()))};
        };
        if (mode == SurfaceRoutingMode::AllGatherSurface)
        {
            std::vector<std::vector<index>> all;
            context->LocalStage([&]
                                {
                all.resize(size_t(mpi.size));
                for (auto &peer : all)
                {
                    peer.resize(size_t(surface.Size()));
                    std::iota(peer.begin(), peer.end(), index(0));
                } });
            const auto route = R::SparseBatchExchange::Build(context, surface.Size(), std::move(all));
            elements = route.Exchange(elements);
            geometry = route.Exchange(geometry);
            context->LocalStage([&]
                                {
            // Dense baseline geometry is replicated in different owner poses;
            // use one temporary world-space index over those received rows.
            auto er = elements.Read();
            auto gr = geometry.Read();
            const auto e = er.View<R::FixedRows<5>>();
            const auto g = gr.View<R::FixedRows<24>>();
            std::vector<SpatialBox> bounds(size_t(elements.RowCount()));
            auto poseAt = [&](index iElement)
            {
                RigidPose pose;
                for (int row = 0; row < 3; ++row)
                {
                    pose.translation[row] = g(iElement,21+row);
                    for (int col = 0; col < 3; ++col)
                        pose.rotation(row,col) = g(iElement,12+3*row+col);
                }
                return pose;
            };
            for (index iElement = 0; iElement < elements.RowCount(); ++iElement)
                bounds[size_t(iElement)] = ElementGeometryView(Elem::ElemType(e(iElement,2)),g[iElement].data(),e(iElement,3)).Bounds(poseAt(iElement),settings.referenceTolerance);
            BoundingBoxTree tree(bounds, surface.Backend());
            for (index iQuery = 0; iQuery < points.RowCount(); ++iQuery)
            {
                const tPoint world{queries(iQuery,0),queries(iQuery,1),queries(iQuery,2)};
                tree.Query(world,settings.maxGap,[&](index iElement)
                {
                    const auto pose = poseAt(iElement);
                    const ElementGeometryView shape(Elem::ElemType(e(iElement,2)),g[iElement].data(),e(iElement,3));
                    if(auto proposal=project(shape,pose,e(iElement,0),e(iElement,1),int(e(iElement,4)),pose.Inverse(world)))
                    {
                        proposal->match.queryId=ids(iQuery,0);
                        byQuery[iQuery].push_back(*proposal);
                    }
                });
            } });
        }
        else
        {
            const int count = settings.coarseBoxesPerRank;
            std::vector<real> boxes, local;
            context->LocalStage([&]
                                {
                boxes.resize(size_t(mpi.size)*6*count);
                local.resize(size_t(6*count));
                std::vector<index> order(size_t(surface.Size()));
                std::iota(order.begin(),order.end(),index(0));
                int axis = 0;
                (coarse.upper-coarse.lower).maxCoeff(&axis);
                std::sort(order.begin(),order.end(),[&](index a,index b)
                {
                    const real x = localBounds[size_t(a)].lower[axis]+localBounds[size_t(a)].upper[axis],y = localBounds[size_t(b)].lower[axis]+localBounds[size_t(b)].upper[axis];
                    return x == y ? a < b : x < y;
                });
                for (int iBox = 0; iBox < count; ++iBox)
                {
                    SpatialBox box;
                    const auto [begin,end] = EvenSplitRange(iBox,count,surface.Size());
                    for (index i = begin; i < end; ++i)
                        box.Add(localBounds[size_t(order[size_t(i)])]);
                    for (int d = 0; d < 3; ++d)
                    {
                        local[6*iBox+d] = box.lower[d];
                        local[6*iBox+d+3] = box.upper[d];
                    }
                } });
            MPI_Allgather(local.data(), 6 * count, DNDS_MPI_REAL, boxes.data(), 6 * count, DNDS_MPI_REAL, mpi.comm);
            // Keep every accepted proposal until global arbitration. A
            // nearest-per-peer shortcut can hide two ambiguous interiors.
            using Packet = std::pair<int, std::array<uint64_t, 5>>;
            constexpr size_t words = 16;
            const size_t chunk = std::min<size_t>(16, (settings.replyBytes / 8 - 1) / words);
            auto encode = [](real v)
            {uint64_t x;std::memcpy(&x,&v,sizeof(v));return x; };
            auto decode = [](uint64_t v)
            {real x;std::memcpy(&x,&v,sizeof(v));return x; };
            index query = 0;
            int peer = 0;
            std::vector<Packet> resume;
            Setup::RoundCounters traffic;
            const auto pose = surface.Pose();
            const real gap = settings.maxGap + ElementGeometryView::ReferencePadding(surface._data->diameter, settings.referenceTolerance);
            Setup::PullRows<5>(context, settings.requestBytes, settings.replyBytes, 1 + words * chunk, [&]() -> std::optional<Packet>
                               {
                    if(!resume.empty())
                    {
                        auto request=resume.back();
                        resume.pop_back();
                        return request;
                    }
                    while(query<points.RowCount())
                    {
                        const tPoint point{queries(query,0),queries(query,1),queries(query,2)};
                        while(peer<mpi.size)
                        {
                            const int target=peer++;
                            for(int iBox=0;iBox<count;++iBox)
                            {
                                SpatialBox box;
                                const int offset=6*(target*count+iBox);
                                for(int d=0;d<3;++d)
                                {
                                    box.lower[d]=boxes[offset+d];
                                    box.upper[d]=boxes[offset+d+3];
                                }
                                if((box.lower.array()<=box.upper.array()).all() && box.SquaredDistance(point)<=sqr(settings.maxGap))
                                    return Packet{target,{uint64_t(query),encode(point[0]),encode(point[1]),encode(point[2]),0}};
                            }
                        }
                        ++query;peer=0;
                    }
                    return {}; }, [&](const uint64_t *request, std::vector<uint64_t> &reply)
                               {
                    const auto reference=pose.Inverse({decode(request[1]),decode(request[2]),decode(request[3])});
                    uint64_t ordinal=0;
                    reply.push_back(0);
                    surface._data->tree->Query(reference,gap,[&](index element){
                        if(reply[0] || ordinal++<request[4])return;
                        if(reply.size()==1+words*chunk){reply[0]=ordinal-1;return;}
                        auto proposal=project(surface.Geometry(element),pose,element,surface.Element(element).id,mpi.rank,reference);
                        if(!proposal)return;
                        const auto &m=proposal->match;
                        reply.push_back(uint64_t(m.element));
                        reply.push_back(uint64_t(m.elementId));
                        reply.push_back(proposal->interior);
                        for(const auto &vector:{m.reference,m.projectedPoint,m.surfacePoint,m.normal})
                            for(int d=0;d<3;++d)reply.push_back(encode(vector[d]));
                        reply.push_back(encode(m.distance));
                    }); }, [&](int owner, const auto &request, auto reply)
                               {
                    DNDS_check_throw_info(reply.size() && (reply.size()-1)%words==0,"invalid surface proposal chunk");
                    const index row=index(request[0]);
                    for(size_t i=1;i<reply.size();i+=words)
                    {
                        auto point=[&](size_t j){return tPoint{decode(reply[i+j]),decode(reply[i+j+1]),decode(reply[i+j+2])};};
                        byQuery.at(row).push_back({{ids(row,0),index(reply[i]),index(reply[i+1]),owner,
                            point(3),point(6),point(9),point(12),decode(reply[i+15])},bool(reply[i+2])});
                    }
                    if(reply[0])
                    {
                        DNDS_check_throw_info(reply[0]>request[4],"nonadvancing surface proposal cursor");
                        resume.push_back({owner,request});
                        resume.back().second[4]=reply[0];
                    } }, traffic);
        }
        std::shared_ptr<Detail::DistributedSurfacePointMapData> data;
        context->LocalStage([&]
                            {
            data=std::make_shared<Detail::DistributedSurfacePointMapData>(surface,mpi,context);
            data->matches.resize(size_t(points.RowCount()));
            OMP::ForSetupRows(0, points.RowCount(), [&](index iQuery)
            {
                const auto match = ResolveSurfaceMatches(byQuery[size_t(iQuery)],settings.projectionTolerance);
                DNDS_check_throw_info(match,"uncovered distributed surface query " + std::to_string(ids(iQuery,0)));
                data->matches[size_t(iQuery)] = *match;
            }); });
        return DistributedSurfacePointMap(std::move(data));
    }
    index DistributedSurfacePointMap::Size() const { return index(_data->matches.size()); }
    SurfacePointMatch DistributedSurfacePointMap::Get(index iQuery) const
    {
        DNDS_check_throw_info(iQuery >= 0 && iQuery < Size(), "distributed surface query outside map");
        return _data->matches[size_t(iQuery)];
    }
    void DistributedSurfacePointMap::ValidateFor(const SurfacePatch &active) const { DNDS_check_throw_info(active.Same(_data->surface), "active surface snapshot or pose differs from map"); }
    R::RowTransferPlan DistributedSurfacePointMap::BuildElementDataRoute() const
    {
        std::vector<R::RowRequest> requests;
        _data->context->LocalStage([&]
                                   {
            requests.reserve(size_t(Size()));
            for (index iQuery = 0; iQuery < Size(); ++iQuery)
            {
                const auto &match = _data->matches[size_t(iQuery)];
                requests.push_back({match.geometryRank,match.element,iQuery});
            } });
        return R::RowTransferPlan(_data->context, _data->surface.Size(), Size(), requests);
    }
}
