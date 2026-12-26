#include "PreparedBoundaryQueries.hpp"
#include "NearestCandidates.hpp"
#include "DNDS/Core/OMP.hpp"
#include "Geom/Setup/QueryRound.hpp"
#include "DNDS/Runtime/Communication/RowTransfer.hpp"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <tuple>

namespace DNDS::Geom
{
    namespace R = Runtime;
    namespace Q = ElementsGeometry;
    namespace
    {
        enum class QueryKind : uint64_t
        {
            Parity,
            Nearest
        };
        struct QueryRef
        {
            index body;
            const Q::GeometryPoint *point;
            unsigned axis;
            real radius;
        };
        struct Packet
        {
            index query;
            std::shared_ptr<const std::string> encoded;
        };
        struct RankBodyBounds
        {
            bool present = false;
            SpatialBox bounds;
        };
        uint64_t Bits(real value)
        {
            uint64_t result;
            static_assert(sizeof(result) == sizeof(value));
            std::memcpy(&result, &value, sizeof(result));
            return result;
        }
        real Value(uint64_t bits)
        {
            real result;
            std::memcpy(&result, &bits, sizeof(result));
            return result;
        }
        bool Intersects(const SpatialBox &a, const SpatialBox &b)
        {
            return (a.lower.array() <= b.upper.array()).all() && (b.lower.array() <= a.upper.array()).all();
        }
        auto Tie(const BoundaryPrimitive &primitive, bool catalog)
        {
            return std::make_tuple(primitive.boundaryLabel >= 0 ? primitive.boundaryLabel : primitive.sectionLabel,
                                   catalog ? primitive.id : primitive.sourceElement, primitive.piece);
        }
        using Setup::Transfer;
    }

    struct PreparedBoundaryQueries::Data
    {
        BoundaryGeometry source;
        std::shared_ptr<R::CommunicationContext> context;
        BoundaryQuerySettings settings;
        MPIInfo mpi;
        std::map<index, size_t> bodySlots;
        std::vector<index> sourceCounts, ownedRows;
        std::vector<Q::PreparedBoundarySimplex> simplices;
        std::vector<Q::PreparedBoundarySimplex> paritySimplices;
        std::unique_ptr<const BoundingBoxTree> localIndex;
        std::vector<RankBodyBounds> rankBounds;

        Data(BoundaryGeometry geometry, std::shared_ptr<R::CommunicationContext> communication, BoundaryQuerySettings options)
            : source(std::move(geometry)), context(std::move(communication)), settings(options), mpi(context->Communicator()) {}
        size_t BodySlot(index body) const
        {
            const auto found = bodySlots.find(body);
            DNDS_check_throw_info(found != bodySlots.end(), "boundary query names an unselected body");
            return found->second;
        }
        SpatialBox QueryBounds(const QueryRef &query, QueryKind kind) const
        {
            auto box = query.point->Bounds();
            if (kind == QueryKind::Nearest)
                box = box.Expanded(query.radius);
            else if (query.axis < unsigned(source.PhysicalDimension()))
                box.upper[query.axis] = std::max(box.upper[query.axis], source.Bodies()[BodySlot(query.body)].upper[query.axis]);
            else
            {
                const auto axis = query.axis - unsigned(source.PhysicalDimension());
                box.lower[axis] = std::min(box.lower[axis], source.Bodies()[BodySlot(query.body)].lower[axis]);
            }
            return {box.lower, box.upper};
        }
        std::vector<int> CandidatePeers(const QueryRef &query, QueryKind kind) const
        {
            const auto body = BodySlot(query.body);
            const auto point = query.point->Bounds();
            const auto &definition = source.Bodies()[body];
            if (kind == QueryKind::Parity)
                for (unsigned axis = 0; axis < unsigned(source.PhysicalDimension()); ++axis)
                    if (axis != query.axis % unsigned(source.PhysicalDimension()) &&
                        (point.upper[axis] < definition.lower[axis] || definition.upper[axis] < point.lower[axis]))
                        return {};
            const auto box = QueryBounds(query, kind);
            std::vector<int> peers;
            for (int rank = 0; rank < mpi.size; ++rank)
            {
                const auto &candidate = rankBounds[size_t(rank) * source.Bodies().size() + body];
                if (candidate.present && Intersects(box, candidate.bounds))
                    peers.push_back(rank);
            }
            return peers;
        }
        void Run(const std::vector<QueryRef> &queries, QueryKind kind,
                 std::vector<BoundaryPointRelation> &pointResults,
                 std::vector<std::optional<BoundaryNearestWitness>> &nearestResults,
                 BoundaryQueryCounters &measured) const;
    };

    PreparedBoundaryQueries PreparedBoundaryQueries::Prepare(BoundaryGeometry source,
                                                             std::shared_ptr<R::CommunicationContext> context,
                                                             BoundaryQuerySettings settings)
    {
        DNDS_check_throw_info(context, "boundary query preparation requires an explicit common context");
        context->LocalStage([&]
                            {
            source.ValidateDistributedFor(*context);
            DNDS_check_throw_info(settings.maximumRequestsPerRound > 0 && settings.maximumPointBytes > 0 &&
                settings.maximumRequestsPerRound <= size_t(INT64_MAX) && settings.maximumPointBytes <= size_t(INT64_MAX) &&
                settings.maximumRequestsPerRound <= size_t(INT64_MAX) / settings.maximumPointBytes &&
                (settings.localIndex == BoundingBoxBackend::Native || settings.localIndex == BoundingBoxBackend::CGAL),
                "invalid bounded boundary query settings"); });
        Setup::AgreeControl(context, std::array<uint64_t, 7>{uint64_t(source.PhysicalDimension()), uint64_t(source.GlobalPrimitiveCount()),
                                                             source.Bodies().size(), settings.maximumRequestsPerRound, settings.maximumPointBytes, uint64_t(settings.localIndex), uint64_t(source.SupportsClassification())});
        // Check the complete ordered body inventory in one agreement.
        // Body count has already been agreed, including empty patch groups.
        std::vector<uint64_t> description, minimum;
        context->LocalStage([&]
                            {
            DNDS_check_throw_info(source.Bodies().size() <= size_t(INT_MAX/9), "too many boundary groups");
            description.reserve(source.Bodies().size()*9);
            for (const auto &body : source.Bodies())
                description.insert(description.end(), {uint64_t(body.id),uint64_t(body.primitives),uint64_t(body.components),
                    Bits(body.lower[0]),Bits(body.lower[1]),Bits(body.lower[2]),
                    Bits(body.upper[0]),Bits(body.upper[1]),Bits(body.upper[2])});
            minimum=description; });
        if (!minimum.empty())
        {
            MPI::AllreduceInPlace<MPI::Reduction::Min>(MPI::ContiguousView<uint64_t>{minimum.data(), minimum.size()}, context->Communicator());
            context->Preflight(minimum == description, "boundary body metadata differs");
        }
        auto protocol = R::CommunicationContext::Duplicate(context->Communicator(), context->ChecksCollectivePreflight());
        std::shared_ptr<Data> data;
        std::vector<RankBodyBounds> localBounds;
        protocol->LocalStage([&]
                             {
            data = std::make_shared<Data>(std::move(source), protocol, settings);
            const auto &bodies = data->source.Bodies();
            localBounds.resize(bodies.size());
            DNDS_check_throw_info(bodies.size() <= std::numeric_limits<size_t>::max() / size_t(data->mpi.size), "boundary rank/body metadata overflow");
            data->rankBounds.resize(bodies.size() * size_t(data->mpi.size));
            for (size_t body = 0; body < bodies.size(); ++body)
                DNDS_check_throw_info(data->bodySlots.emplace(bodies[body].id, body).second, "duplicate boundary body identity");
            for (index row = 0; row < data->source.Size(); ++row)
                if (data->source.Primitive(row).bodyId >= 0) data->ownedRows.push_back(row);
            const size_t count = data->ownedRows.size();
            std::vector<SpatialBox> boxes(count);
            std::vector<std::optional<Q::PreparedBoundarySimplex>> prepared(count);
            const bool hasSymmetry = bool(data->source.Symmetry());
            std::vector<std::optional<Q::PreparedBoundarySimplex>> parityPrepared(hasSymmetry ? count : 0);
            OMP::ForSetupRows(0, index(count), [&](index item)
                              {
                const auto geometry = data->source.Geometry(data->ownedRows[size_t(item)]);
                auto &exact = prepared[size_t(item)].emplace(Q::PreparedBoundarySimplex::Prepare(
                    Q::P1GeometryView(geometry.Type(), geometry.Coordinates().data(), geometry.Coordinates().cols())));
                const auto bounds = exact.Bounds();
                auto &box = boxes[size_t(item)];
                box = {bounds.lower, bounds.upper};
                if (hasSymmetry)
                {
                    const auto logical = data->source.PredicateGeometry(data->ownedRows[size_t(item)]);
                    const auto &parity = parityPrepared[size_t(item)].emplace(Q::PreparedBoundarySimplex::Prepare(
                        Q::P1GeometryView(logical.Type(), logical.Coordinates().data(), logical.Coordinates().cols())));
                    const auto logicalBounds = parity.Bounds();
                    box.Add(SpatialBox{logicalBounds.lower, logicalBounds.upper});
                }
            });
            data->simplices.reserve(count);
            if (hasSymmetry)
                data->paritySimplices.reserve(count);
            for (size_t item = 0; item < count; ++item)
            {
                const auto primitive = data->source.Primitive(data->ownedRows[item]);
                auto &body = localBounds[data->BodySlot(primitive.bodyId)];
                body.present = true;
                body.bounds.Add(boxes[item]);
                data->simplices.push_back(std::move(*prepared[item]));
                if (hasSymmetry)
                    data->paritySimplices.push_back(std::move(*parityPrepared[item]));
            }
            data->localIndex = std::make_unique<const BoundingBoxTree>(boxes, settings.localIndex); });
        const auto counts = Setup::GatherRankMetadata(protocol, std::array<uint64_t, 1>{uint64_t(data->source.Size())});
        protocol->LocalStage([&]
                             {
            uint64_t total = 0;
            for (const auto &count : counts)
            {
                DNDS_check_throw_info(count[0] <= uint64_t(INT64_MAX) - total, "boundary owned count overflow");
                total += count[0];
                data->sourceCounts.push_back(index(count[0]));
            }
            DNDS_check_throw_info(total == uint64_t(data->source.GlobalPrimitiveCount()), "boundary owned rows do not cover the source count"); });
        // Rank-major, then body. Publish the rank directory once, however
        // many independent walls share this nearest-query service.
        if (!localBounds.empty())
        {
            std::vector<uint64_t> encoded, gathered;
            protocol->LocalStage([&]
                                 {
                encoded.resize(localBounds.size()*7);
                gathered.resize(CheckedSize::Multiply(data->rankBounds.size(),size_t(7)));
                for (size_t i=0;i<localBounds.size();++i)
                {
                    const auto &body=localBounds[i];
                    encoded[7*i]=uint64_t(body.present);
                    if (body.present)
                        for(int axis=0;axis<3;++axis)
                        {
                            encoded[7*i+1+axis]=Bits(body.bounds.lower[axis]);
                            encoded[7*i+4+axis]=Bits(body.bounds.upper[axis]);
                        }
                } });
            DNDS_check_throw_info(MPI::Allgather(encoded.data(), int(encoded.size()), MPI_UINT64_T,
                                                 gathered.data(), int(encoded.size()), MPI_UINT64_T, protocol->Communicator()) == MPI_SUCCESS,
                                  "boundary group directory exchange failed");
            for (size_t i = 0; i < data->rankBounds.size(); ++i)
            {
                auto &target = data->rankBounds[i];
                target.present = gathered[7 * i] != 0;
                if (target.present)
                    for (int axis = 0; axis < 3; ++axis)
                    {
                        target.bounds.lower[axis] = Value(gathered[7 * i + 1 + axis]);
                        target.bounds.upper[axis] = Value(gathered[7 * i + 4 + axis]);
                    }
            }
        }
        return PreparedBoundaryQueries(std::move(data));
    }

    void PreparedBoundaryQueries::Data::Run(const std::vector<QueryRef> &queries, QueryKind kind,
                                            std::vector<BoundaryPointRelation> &pointResults,
                                            std::vector<std::optional<BoundaryNearestWitness>> &nearestResults,
                                            BoundaryQueryCounters &measured) const
    {
        Setup::AgreeControl(context, std::array<uint64_t, 1>{uint64_t(kind)});
        const size_t budget = settings.maximumRequestsPerRound;
        std::vector<std::array<uint8_t, 2>> parity;
        auto validate = [&](const QueryRef &query)
        {
            BodySlot(query.body);
            const auto box = query.point->Bounds();
            box.Validate();
            DNDS_check_throw_info(source.PhysicalDimension() != 2 || (box.lower[2] == 0 && box.upper[2] == 0),
                                  "2D boundary query requires the XY plane");
            DNDS_check_throw_info(kind != QueryKind::Parity || query.axis < 2 * unsigned(source.PhysicalDimension()),
                                  "boundary parity axis outside dimension");
            DNDS_check_throw_info(kind != QueryKind::Nearest || (std::isfinite(query.radius) && query.radius >= 0),
                                  "boundary nearest radius must be finite and nonnegative");
            QueryBounds(query, kind);
        };
        context->LocalStage([&]
                            {
            DNDS_check_throw_info(queries.size() <= size_t(INT64_MAX), "boundary query count overflow");
            for (const auto &query : queries)
            {
                validate(query);
                DNDS_check_throw_info(query.point->CanonicalEncoding().size() <= settings.maximumPointBytes,
                                      "boundary exact point exceeds configured payload cap");
            }
            if (kind == QueryKind::Parity)
            {
                parity.resize(queries.size());
                pointResults.assign(queries.size(), BoundaryPointRelation::Outside);
            }
            else
                nearestResults.resize(queries.size());
            measured.localQueries = queries.size(); });
        size_t nextQuery = 0, nextPeer = 0;
        std::vector<int> peers;
        std::shared_ptr<const std::string> encoded;
        using Routed = std::pair<int, Packet>;
        Setup::RoundCounters traffic;
        Setup::ForBatches<Routed>(context, budget, [&]() -> std::optional<Routed>
                                  {
            while(nextPeer==peers.size())
            {
                if(nextQuery==queries.size())return {};
                peers=CandidatePeers(queries[nextQuery],kind);
                nextPeer=0;
                encoded=std::make_shared<const std::string>(queries[nextQuery].point->CanonicalEncoding());
                ++nextQuery;
            }
            ++measured.candidateRankRequests;
            return Routed{peers[nextPeer++],{index(nextQuery-1),encoded}}; }, [&](const auto &outgoing, const auto &route)
                                  {
            R::Array<index> headers;
            R::Array<real> radii;
            R::Array<uint8_t> points;
            context->LocalStage([&]{
                headers = R::BuildArrayRows<index>(outgoing.size(), [](size_t) { return 3; }, [&](size_t row, auto out)
                {
                    const auto &packet = outgoing[row];
                    out[0] = packet.second.query;
                    out[1] = queries[size_t(packet.second.query)].body;
                    out[2] = index(queries[size_t(packet.second.query)].axis);
                }, 3);
                radii = R::BuildArrayRows<real>(outgoing.size(), [](size_t) { return 1; },
                    [&](size_t row, auto out) { out[0] = queries[size_t(outgoing[row].second.query)].radius; }, 1);
                uint64_t bytes = 0;
                points = R::BuildArrayRows<uint8_t>(outgoing.size(), [&](size_t row) { return outgoing[row].second.encoded->size(); },
                    [&](size_t row, auto out)
                    {
                        const auto &packet = outgoing[row];
                        std::copy(packet.second.encoded->begin(), packet.second.encoded->end(), out.begin());
                        bytes += packet.second.encoded->size();
                        if (packet.first != mpi.rank)
                            measured.pointSentBytes += packet.second.encoded->size();
                    });
                measured.peakPointBytes = std::max(measured.peakPointBytes, bytes);
                measured.headers.issuedRows += outgoing.size();
                measured.headers.countMetadataBytes += 2 * uint64_t(mpi.size) * sizeof(index);
                for (const auto &packet : outgoing)
                    if (packet.first != mpi.rank)
                    {
                        ++measured.headers.sentRows;
                        measured.headers.sentBytes += 3 * sizeof(index) + sizeof(real);
                    } });
            context->LocalStage([&]
                                {
                DNDS_check_throw_info(route.Route().DestinationRows() >= 0 && uint64_t(route.Route().DestinationRows()) <= budget,
                                      "boundary receiver credit bound violated");
                measured.peakReceivedRequests = std::max(measured.peakReceivedRequests, uint64_t(route.Route().DestinationRows()));
                measured.servedRequests += uint64_t(route.Route().DestinationRows()); });
            const auto incomingHeaders = route.Exchange(headers);
            const auto incomingRadii = route.Exchange(radii);
            const auto incomingPoints = Transfer(route.Route(), points);
            R::Array<index> responses;
            context->LocalStage([&]
                                {
                const auto h = incomingHeaders.Read();
                const auto r = incomingRadii.Read();
                const auto p = incomingPoints.Read();
                uint64_t bytes = 0;
                const auto &offsets = route.ReceiveOffsets();
                for (int peer = 0; peer < mpi.size; ++peer)
                    for (index row = offsets[size_t(peer)]; row < offsets[size_t(peer) + 1]; ++row)
                    {
                        bytes += uint64_t(incomingPoints.RowSize(row));
                        if (peer != mpi.rank)
                        {
                            measured.pointReceivedBytes += uint64_t(incomingPoints.RowSize(row));
                            ++measured.headers.receivedRows;
                            measured.headers.receivedBytes += 3 * sizeof(index) + sizeof(real);
                        }
                    }
                measured.peakPointBytes = std::max(measured.peakPointBytes, bytes);
                // All MPI traffic stays outside this local pass. Each bounded
                // request owns its answer and counters. Reduce in request order.
                struct Work { uint64_t candidates = 0, tests = 0; };
                const index count = incomingHeaders.RowCount();
                std::vector<Work> work(static_cast<size_t>(count));
                responses = R::Array<index>(R::RowLayout::Dense(count, 4));
                auto write = responses.Write();
                const auto answers = write.View();
                const auto header = h.View();
                const auto radius = r.View();
                const auto pointsView = p.View();
                const int workers = int(std::min<index>(OMP::DistributedThreads(), 1 + count / 32));
                OMP::ForSetupRowsWithThreads(0, count, workers, [&](index row)
                    {
                        auto out = answers[row];
                        auto &stats = work[size_t(row)];
                        const auto payload = pointsView[row];
                        DNDS_check_throw_info(payload.size() <= settings.maximumPointBytes, "received exact point exceeds cap");
                        const auto point = Q::GeometryPoint::FromCanonicalEncoding(std::string(payload.begin(), payload.end()), settings.maximumPointBytes);
                        DNDS_check_throw_info(header(row, 0) >= 0 && header(row, 2) >= 0 && header(row, 2) <= UINT_MAX,
                                              "invalid boundary request identity/axis");
                        const QueryRef query{header(row, 1), &point, unsigned(header(row, 2)), radius(row, 0)};
                        validate(query);
                        out[0] = header(row, 0);
                        out[1] = query.body;
                        out[2] = kind == QueryKind::Parity ? 0 : -1;
                        out[3] = kind == QueryKind::Parity ? 0 : -1;
                        std::optional<NearestCandidates> candidates;
                        if (kind == QueryKind::Nearest)
                            candidates.emplace(point, query.radius);
                        localIndex->QueryBox(QueryBounds(query, kind), [&](index item)
                        {
                            ++stats.candidates;
                            const auto primitive = source.Primitive(ownedRows[size_t(item)]);
                            if (primitive.bodyId != query.body)
                                return;
                            if (kind == QueryKind::Parity)
                            {
                                ++stats.tests;
                                const auto dimension = unsigned(source.PhysicalDimension());
                                const auto &parity = paritySimplices.empty() ? simplices : paritySimplices;
                                const auto ray = parity[size_t(item)].RayParity(point, int(dimension), query.axis % dimension,
                                                                                   query.axis < dimension ? 1 : -1);
                                out[2] ^= index(ray.crosses);
                                out[3] |= index(ray.originOnSurface);
                            }
                            else
                                candidates->Add(item, simplices[size_t(item)]);
                        });
                        if (candidates)
                        {
                            const auto ties = candidates->Closest([&](index i) -> const auto & { return simplices[size_t(i)]; },
                                                                   stats.tests);
                            for (const auto &entry : ties)
                            {
                                const index local = ownedRows[entry.first];
                                const auto primitive = source.Primitive(local);
                                if (out[2] < 0 || Tie(primitive,source.SupportsClassification()) < Tie(source.Primitive(out[2]),source.SupportsClassification()))
                                {
                                    out[2] = local;
                                    out[3] = primitive.id;
                                }
                            }
                        }
                    });
                for (const auto &stats : work)
                {
                    measured.localCandidates += stats.candidates;
                    measured.exactPrimitiveTests += stats.tests;
                } });
            const auto replies = Transfer(route.Route().Reverse(), responses);
            std::vector<R::RowRequest> requests;
            std::vector<index> replyToFetch;
            context->LocalStage([&]
                                {
                std::map<std::pair<int, index>, index> unique;
                replyToFetch.assign(outgoing.size(), -1);
                const auto read = replies.Read();
                for (size_t row = 0; row < outgoing.size(); ++row)
                {
                    const auto &packet = outgoing[row];
                    DNDS_check_throw_info(read.View()(index(row), 0) == packet.second.query &&
                        read.View()(index(row), 1) == queries[size_t(packet.second.query)].body, "boundary reply identity mismatch");
                    const index first = read.View()(index(row), 2), second = read.View()(index(row), 3);
                    if (packet.first != mpi.rank)
                    {
                        ++measured.headers.receivedRows;
                        measured.headers.receivedBytes += 4 * sizeof(index);
                    }
                    if (kind == QueryKind::Parity)
                    {
                        DNDS_check_throw_info((first == 0 || first == 1) && (second == 0 || second == 1), "invalid boundary parity reply");
                        parity[size_t(packet.second.query)][0] ^= uint8_t(first);
                        parity[size_t(packet.second.query)][1] |= uint8_t(second);
                    }
                    else if (first >= 0)
                    {
                        DNDS_check_throw_info(first < sourceCounts[size_t(packet.first)] && second >= 0, "invalid boundary winner reference");
                        ++measured.winnerReferences;
                        const auto inserted = unique.emplace(std::make_pair(packet.first, first), index(unique.size()));
                        const index destination = inserted.first->second;
                        if (inserted.second)
                            requests.push_back({packet.first, first, destination});
                        replyToFetch[row] = destination;
                    }
                    else
                        DNDS_check_throw_info(first == -1 && second == -1, "invalid boundary nearest miss reply");
                }
                const auto &offsets = route.ReceiveOffsets();
                for (int peer = 0; peer < mpi.size; ++peer)
                    if (peer != mpi.rank)
                    {
                        measured.headers.sentRows += uint64_t(offsets[size_t(peer) + 1] - offsets[size_t(peer)]);
                        measured.headers.sentBytes += uint64_t(offsets[size_t(peer) + 1] - offsets[size_t(peer)]) * 4 * sizeof(index);
                    } });
            if (kind == QueryKind::Nearest)
            {
                // Fetch before starting another credited request batch: a
                // source can serve at most one unique winner per request it
                // just accepted, hence no P*budget receive/fetch accumulation.
                const R::RowTransferPlan fetch(context, source.Size(), index(requests.size()), requests);
                context->LocalStage([&]
                                    {
                    uint64_t served = 0;
                    for (const auto &rows : fetch.SendRows())
                        served += rows.size();
                    DNDS_check_throw_info(served <= uint64_t(route.Route().DestinationRows()) && requests.size() <= budget,
                                          "boundary winner fetch escaped its credited batch");
                    measured.uniqueWinnerFetches += requests.size();
                    measured.peakWinnerFetchRows = std::max(measured.peakWinnerFetchRows, uint64_t(requests.size()));
                    measured.peakServedWinnerRows = std::max(measured.peakServedWinnerRows, served);
                    const uint64_t rowBytes = 7 * sizeof(index) + uint64_t(3 * source.PhysicalDimension() + 1) * sizeof(real);
                    for (int peer = 0; peer < mpi.size; ++peer)
                        if (peer != mpi.rank)
                        {
                            measured.winnerSentBytes += fetch.SendRows()[size_t(peer)].size() * rowBytes;
                            measured.winnerReceivedBytes += fetch.ReceiveRows()[size_t(peer)].size() * rowBytes;
                        } });
                const auto records = Transfer(fetch, source.Records());
                const auto coordinates = source.ExchangeCoordinates(fetch);
                const auto errors = Transfer(fetch, source.RepresentationErrors());
                context->LocalStage([&]
                                    {
                    const auto rec = records.Read();
                    const auto xyz = coordinates.Read();
                    const auto err = errors.Read();
                    const auto reply = replies.Read();
                    for (size_t row = 0; row < outgoing.size(); ++row)
                    {
                        const index fetched = replyToFetch[row];
                        if (fetched < 0)
                            continue;
                        const auto &packet = outgoing[row];
                        const auto &query = queries[size_t(packet.second.query)];
                        const auto values = rec.BorrowRow(fetched);
                        const BoundaryPrimitive primitive{values[0], values[1], values[2], values[3], values[4], Elem::ElemType(values[5]), values[6]};
                        DNDS_check_throw_info(primitive.bodyId == query.body && primitive.id == reply.View()(index(row), 3),
                                              "fetched boundary winner identity mismatch");
                        const int dimension = source.PhysicalDimension();
                        const auto simplex = Q::PreparedBoundarySimplex::Prepare(Q::P1GeometryView(dimension == 2 ? Elem::Line2 : Elem::Tri3,
                            xyz.View()[fetched].data(), dimension));
                        auto closest = simplex.ClosestPoint(*query.point);
                        DNDS_check_throw_info(closest.WithinDistance(query.radius), "fetched boundary winner exceeds requested radius");
                        auto &winner = nearestResults[size_t(packet.second.query)];
                        const int comparison = winner ? closest.CompareDistance(winner->closest) : -1;
                        if (comparison < 0 || (comparison == 0 && Tie(primitive,source.SupportsClassification()) < Tie(winner->primitive,source.SupportsClassification())))
                            winner.emplace(BoundaryNearestWitness{primitive, packet.first, requests[size_t(fetched)].sourceRow,
                                std::move(closest), err.View()(fetched, 0)});
                    } });
            } }, traffic);
        measured.rounds += traffic.rounds;
        measured.controls += traffic.controls;
        measured.peakPendingRequests = std::max(measured.peakPendingRequests, traffic.peakQueuedBytes / sizeof(Routed));
        context->LocalStage([&]
                            {
            if (kind == QueryKind::Parity)
                for (size_t row = 0; row < queries.size(); ++row)
                    pointResults[row] = parity[row][1] ? BoundaryPointRelation::Boundary : parity[row][0] ? BoundaryPointRelation::Inside : BoundaryPointRelation::Outside; });
    }

    const BoundaryGeometry &PreparedBoundaryQueries::Source() const
    {
        DNDS_check_throw_info(_data, "empty prepared boundary queries");
        return _data->source;
    }
    const BoundaryQuerySettings &PreparedBoundaryQueries::Settings() const
    {
        DNDS_check_throw_info(_data, "empty prepared boundary queries");
        return _data->settings;
    }
    void PreparedBoundaryQueries::ValidateFor(const BoundaryGeometry &source) const
    {
        DNDS_check_throw_info(Source().Publication() == source.Publication(), "prepared boundary source publication changed");
    }
    std::vector<BoundaryPointRelation> PreparedBoundaryQueries::ClassifyPoints(const std::vector<BoundaryPointQuery> &queries,
                                                                               BoundaryQueryCounters *counters) const
    {
        DNDS_check_throw_info(_data, "empty prepared boundary queries");
        std::vector<QueryRef> refs;
        _data->context->LocalStage([&]
                                   {
            DNDS_check_throw_info(_data->source.SupportsClassification(), "nearest-only boundary patch union has no inside/outside classification");
            refs.reserve(queries.size());
            for (const auto &query : queries)
            {
                DNDS_check_throw_info(query.axis < unsigned(_data->source.PhysicalDimension()) &&
                                          (query.direction == 1 || query.direction == -1), "invalid boundary parity direction");
                refs.push_back({query.body, &query.point, query.axis + (query.direction < 0 ? unsigned(_data->source.PhysicalDimension()) : 0), 0});
            } });
        std::vector<BoundaryPointRelation> result;
        std::vector<std::optional<BoundaryNearestWitness>> unused;
        BoundaryQueryCounters measured;
        _data->Run(refs, QueryKind::Parity, result, unused, measured);
        if (counters)
            *counters = measured;
        return result;
    }
    std::vector<std::optional<BoundaryNearestWitness>> PreparedBoundaryQueries::NearestWithin(
        const std::vector<BoundaryNearestQuery> &queries, BoundaryQueryCounters *counters) const
    {
        DNDS_check_throw_info(_data, "empty prepared boundary queries");
        std::vector<QueryRef> refs;
        _data->context->LocalStage([&]
                                   {
            refs.reserve(queries.size());
            for (const auto &query : queries)
                refs.push_back({query.body, &query.point, 0, query.maximumDistance}); });
        std::vector<std::optional<BoundaryNearestWitness>> result;
        std::vector<BoundaryPointRelation> unused;
        BoundaryQueryCounters measured;
        _data->Run(refs, QueryKind::Nearest, unused, result, measured);
        if (counters)
            *counters = measured;
        return result;
    }
}
