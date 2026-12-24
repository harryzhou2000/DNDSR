#pragma once

#include "RootQueryGeometry.hpp"
#include "Geom/Boundary/BoundaryGeometry.hpp"
#include "Geom/Setup/ReceiverCredits.hpp"

namespace DNDS::Geom::Cartesian::WallDetail
{
    struct ContactCounters
    {
        uint64_t routedFacets = 0, servedFacets = 0, rounds = 0;
        uint64_t peakPending = 0, peakReceived = 0, exactTests = 0;
        /// Bytes in the gathered one-count-per-rank request directory,
        /// including the local record; not an MPI wire-traffic estimate.
        uint64_t rankRequestMetadataBytes = 0;
        DyadicTree::TreePredicateQueryCounters tree;
        Setup::ExchangeCounters credits, facets;
    };
    using Setup::Transfer;

    /// Shared bounded contact pass, independent of mask/size controllers. The
    /// immutable exact facet table is source-owned. padding(body,error) returns
    /// the explicit box inflation, or nullopt for an unused body. emit receives
    /// an owned leaf row and its tested leaf/parent key; callers immediately
    /// reduce to their requested rows. A support visitor receives geometry
    /// once per facet and rank as soon as one owned leaf needs the facet.
    /// A support caller can supply conservative per-rank envelopes instead.
    /// A facet inside an envelope is retained directly, without leaf queries.
    ///
    /// Parent(node) boxes conservatively contain every descendant's queried
    /// parent box. Root uses itself. Starting at the full logical root preserves
    /// the overhanging world-AABB contacts of rotated affine cells.
    template <int dim, class Padding, class Emit>
    ContactCounters VisitBoundaryTreeContacts(
        const DyadicTree::DistributedDyadicTree<dim> &tree, const CartesianRoot<dim> &root,
        const BoundaryGeometry &source, const std::vector<std::optional<ElementsGeometry::PreparedSimplex>> &facets,
        bool parents, size_t budget, size_t requestedKeys, bool computeNominal, Padding &&padding, Emit &&emit,
        unsigned supportSides = 0,
        const std::vector<std::optional<ElementsGeometry::QueryBox>> *supportEnvelopes = nullptr)
    {
        const auto context = tree.Context();
        const MPIInfo mpi(context->Communicator());
        context->LocalStage([&]
                            {
            DNDS_check_throw_info(budget > 0 && budget <= size_t(INT64_MAX) && facets.size() == size_t(source.Size()),
                                  "invalid bounded wall contact source or budget");
            DNDS_check_throw_info(!supportEnvelopes || (supportSides && supportEnvelopes->size() == size_t(mpi.size) &&
                                      !std::is_invocable_v<Emit, index, DyadicTree::DyadicNodeKey<dim>, index, bool, real>),
                                  "wall envelopes require a facet support visitor and one box per rank"); });
        Setup::AgreeControl(context, std::array<uint64_t, 6>{tree.Generation(), parents, budget, computeNominal, supportSides, bool(supportEnvelopes)});
        const auto requests = Setup::GatherRankMetadata(context, std::array<uint64_t, 1>{requestedKeys});
        ContactCounters measured;
        measured.rankRequestMetadataBytes = uint64_t(requests.size()) * sizeof(uint64_t);
        if (std::none_of(requests.begin(), requests.end(), [](const auto &value)
                         { return value[0] != 0; }))
            return measured;
        const RootQueryGeometry<dim> geometry(root, tree.Topology().Height());
        const auto latticeRoot = tree.Bounds(tree.Topology().Root());
        const auto queryKey = [&](const auto &node)
        {
            if (parents)
                if (const auto parent = tree.Topology().Parent(node))
                    return *parent;
            return node;
        };
        // Both ancestor pruning and leaf checks use the same side-dependent
        // extension. A descendant cannot have a larger support radius.
        const auto supportBox = [&](const auto &node, real gap)
        {
            const auto key = queryKey(node);
            if (supportSides)
                gap = ElementsGeometry::NonnegativeSumUpper(gap, supportSides * std::ldexp(root.side, -int(key.level)));
            return RootQueryGeometry<dim>::Expand(geometry.CellBounds(key), gap);
        };
        struct Packet
        {
            index row;
            int peer;
        };
        size_t nextFacet = 0, nextPeer = 0;
        std::vector<int> peers;
        std::vector<Packet> pending;
        for (;;)
        {
            context->LocalStage([&]
                                {
                while (pending.size() < budget)
                {
                    if (nextPeer == peers.size())
                    {
                        std::optional<real> gap;
                        while (nextFacet < facets.size())
                        {
                            if (facets[nextFacet])
                                gap = padding(source.Primitive(index(nextFacet)).bodyId, source.RepresentationError(index(nextFacet)));
                            if (gap) break;
                            ++nextFacet;
                        }
                        if (nextFacet == facets.size()) break;
                        peers.clear();
                        nextPeer = 0;
                        const auto &facet = *facets[nextFacet];
                        const auto bounds = facet.Bounds();
                        if (supportEnvelopes)
                        {
                            for (int rank = 0; rank < mpi.size; ++rank)
                            {
                                const auto &box = (*supportEnvelopes)[size_t(rank)];
                                if (box && geometry.Intersects(bounds, *box)) peers.push_back(rank);
                            }
                        }
                        else
                            tree.VisitIntersectingRanks(latticeRoot, [&](const auto &node)
                            {
                                const auto box = supportBox(node, *gap);
                                if (!geometry.Intersects(bounds, box)) return false;
                                ++measured.exactTests;
                                return facet.HasBoxContact(box);
                            }, [&](int rank)
                            {
                                if (requests[size_t(rank)][0]) peers.push_back(rank);
                            }, &measured.tree);
                        ++nextFacet;
                    }
                    if (nextPeer < peers.size())
                    {
                        pending.push_back({index(nextFacet - 1), peers[nextPeer++]});
                        ++measured.routedFacets;
                    }
                }
                measured.peakPending = std::max(measured.peakPending, uint64_t(pending.size())); });
            if (!MPI::AllreduceValue<MPI::Reduction::Max>(uint64_t(!pending.empty()), mpi.comm))
                break;
            std::vector<size_t> proposals;
            context->LocalStage([&]
                                {
                proposals.assign(size_t(mpi.size), 0);
                for (const auto &packet : pending) ++proposals[size_t(packet.peer)]; });
            auto credits = Setup::AllocateReceiverCredits(context, proposals, budget, measured.rounds++, measured.credits);
            std::vector<std::vector<index>> destinations;
            context->LocalStage([&]
                                {
                destinations.resize(size_t(mpi.size));
                std::vector<Packet> waiting;
                for (const auto &packet : pending)
                    if (credits[size_t(packet.peer)])
                    {
                        --credits[size_t(packet.peer)];
                        destinations[size_t(packet.peer)].push_back(packet.row);
                        measured.facets.sentRows += packet.peer != mpi.rank;
                        ++measured.facets.issuedRows;
                    }
                    else waiting.push_back(packet);
                pending = std::move(waiting);
                measured.facets.countMetadataBytes += 2 * uint64_t(mpi.size) * sizeof(index); });
            const auto route = Runtime::SparseBatchExchange::Build(context, source.Size(), std::move(destinations));
            context->LocalStage([&]
                                {
                const uint64_t count = uint64_t(route.Route().DestinationRows());
                DNDS_check_throw_info(count <= budget, "wall facet receiver credit bound failed");
                measured.peakReceived = std::max(measured.peakReceived, count);
                measured.servedFacets += count;
                const auto &offsets = route.ReceiveOffsets();
                measured.facets.receivedRows += count - uint64_t(offsets[size_t(mpi.rank) + 1] - offsets[size_t(mpi.rank)]); });
            const auto records = Transfer(route.Route(), source.Records());
            const auto coordinates = source.ExchangeCoordinates(route.Route());
            const auto errors = Transfer(route.Route(), source.RepresentationErrors());
            context->LocalStage([&]
                                {
                const auto rec = records.Read();
                const auto xyz = coordinates.Read();
                const auto err = errors.Read();
                const auto recordRows = ReadGeometryRows<7>(rec);
                const auto coordinateRows = ReadGeometryRows<3 * dim>(xyz);
                const auto errorRows = ReadGeometryRows<1>(err);
                for (index row = 0; row < records.RowCount(); ++row)
                {
                    if constexpr (!std::is_invocable_v<Emit, index, DyadicTree::DyadicNodeKey<dim>, index, bool, real>)
                        if (supportEnvelopes)
                        {
                            emit(rec.BorrowRow(row), xyz.BorrowRow(row), errorRows(row, 0));
                            continue;
                        }
                    const index body = recordRows(row, 4);
                    const auto gap = padding(body, errorRows(row, 0));
                    DNDS_check_throw_info(gap, "wall facet receiver has no matching body padding");
                    const auto facet = ElementsGeometry::PreparedSimplex::Prepare(ElementsGeometry::P1GeometryView(
                        dim == 2 ? Elem::Line2 : Elem::Tri3, coordinateRows[row].data(), dim));
                    const auto bounds = facet.Bounds();
                    bool retained = false;
                    tree.VisitOwnedLeaves(latticeRoot, [&](const auto &node)
                    {
                        if (retained) return false;
                        const auto box = supportBox(node, *gap);
                        if (!geometry.Intersects(bounds, box)) return false;
                        // Prune long oblique facets on coarse nodes. Small
                        // facets need exact clipping only on actual leaves.
                        if (supportSides || (bounds.upper - bounds.lower).maxCoeff() <=
                                            2 * std::ldexp(root.side, -int(node.level))) return true;
                        ++measured.exactTests;
                        return facet.HasBoxContact(box);
                    }, [&](index leaf)
                    {
                        const auto key = queryKey(tree.OwnedNode(leaf));
                        ++measured.exactTests;
                        if (!facet.HasBoxContact(supportBox(tree.OwnedNode(leaf), *gap))) return;
                        bool nominal = computeNominal;
                        if (computeNominal && (*gap || supportSides))
                        {
                            ++measured.exactTests;
                            nominal = facet.HasBoxContact(geometry.CellBounds(key));
                        }
                        if constexpr (std::is_invocable_v<Emit, index, decltype(key), index, bool, real>)
                            emit(leaf, key, body, nominal, *gap);
                        else
                        {
                            emit(rec.BorrowRow(row), xyz.BorrowRow(row), errorRows(row, 0));
                            retained = true;
                        }
                    }, &measured.tree);
                } });
        }
        const uint64_t rowBytes = 7 * sizeof(index) + uint64_t(3 * dim + 1) * sizeof(real);
        measured.facets.sentBytes = measured.facets.sentRows * rowBytes;
        measured.facets.receivedBytes = measured.facets.receivedRows * rowBytes;
        return measured;
    }
}
