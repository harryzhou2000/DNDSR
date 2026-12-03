#pragma once

#include "CartesianGeometry.hpp"
#include "Geom/DyadicTree/DistributedDyadicTree.hpp"
#include "Geom/Access/MeshView.hpp"
#include "DNDS/Serializer/SerializerBase.hpp"
#include "Geom/IO/VTKHDFTypes.hpp"
#include <numeric>
#include <tuple>

namespace DNDS::Geom::Cartesian
{
    /// Borrowed CPU descriptor. The read scope owns storage and every pointer.
    /// CellFaces is complete for owned cells; ghost keys/metrics are available
    /// for face neighbors. Wider reconstruction closure is a separate request.
    template <int dim>
    struct CartesianMeshView
    {
        Runtime::ArrayView<const uint32_t> cellKeys{}, faceKeys{};
        Runtime::ArrayView<const index> cellFaces{}, faceCells{}, cellOwners{};
        Runtime::ArrayView<const uint8_t> sideOffsets{}, parentMaps{};
        Runtime::ArrayView<const int32_t> faceOwners{};
        Runtime::ArrayView<const int8_t> normalSigns{};
        Runtime::ArrayView<const ElemInfo> faceInfo{};
        CartesianRoot<dim> root;
        unsigned height = 0;
        index ownedCells = 0, localCells = 0, ownedFaces = 0, localFaces = 0;
        uint64_t generation = 0;
        const void *publicationIdentity = nullptr;

        /// Canonical FV incidence projection. Root faces carry configured BC
        /// zones; periodic bits are absent. The parent-map extension remains
        /// available through FaceInCell for integration/reference geometry.
        CellFaceIncidenceView Incidence() const
        {
            CellFaceIncidenceView result;
            result.cellFaces.owned = cellFaces;
            result.faceCells = SplitFaces(faceCells);
            result.faceInfo = SplitFaces(faceInfo);
            return result;
        }

        auto CellFaces(index cell) const { return cellFaces[cell]; }
        auto FaceCells(index face) const { return faceCells[face]; }
        Runtime::RowSpan<const index> FacesOnBoxSide(index cell, unsigned side) const
        {
            DNDS_check_throw_info(side < 2u * dim, "Cartesian box side out of range");
            const auto row = cellFaces[cell];
            const auto first = sideOffsets(cell, side), end = sideOffsets(cell, side + 1);
            return {row.data() + first, index(end - first), row.ElementStride()};
        }
        index OtherCell(index cell, index face) const
        {
            const auto parents = faceCells[face];
            DNDS_check_throw_info(parents[0] == cell || parents[1] == cell, "cell is not a parent of this Cartesian face");
            return parents[parents[0] == cell ? 1 : 0];
        }
        FaceParentMap FaceInCell(index cell, index face) const
        {
            const auto parents = faceCells[face];
            DNDS_check_throw_info(parents[0] == cell || parents[1] == cell, "cell is not a Cartesian face parent");
            const int slot = parents[0] == cell ? 0 : 1;
            return {parentMaps(face, 2 * slot), parentMaps(face, 2 * slot + 1), int8_t(slot ? -1 : 1)};
        }
        DyadicTree::DyadicNodeKey<dim> CellKey(index cell) const
        {
            DyadicTree::DyadicNodeKey<dim> key;
            for (int axis = 0; axis < dim; ++axis)
                key.anchor[axis] = cellKeys(cell, axis);
            key.level = uint8_t(cellKeys(cell, dim));
            return key;
        }
        FaceKey<dim> IntegrationFaceKey(index face) const
        {
            FaceKey<dim> key;
            for (int axis = 0; axis < dim; ++axis)
                key.anchor[axis] = faceKeys(face, axis);
            key.level = uint8_t(faceKeys(face, dim));
            key.axis = uint8_t(faceKeys(face, dim + 1));
            return key;
        }
        double CellSide(index cell) const { return std::ldexp(root.side, -int(CellKey(cell).level)); }
        double CellJacobian(index cell) const { return std::ldexp(CellVolume(cell), -dim); }
        double FaceSide(index face) const { return std::ldexp(root.side, -int(IntegrationFaceKey(face).level)); }
        double FaceJacobian(index face) const
        {
            const double half = .5 * FaceSide(face);
            return dim == 2 ? half : half * half;
        }
        Point<dim> CellPoint(index cell, const Point<dim> &reference) const
        {
            const auto key = CellKey(cell);
            const double half = std::ldexp(.5, -int(key.level));
            Point<dim> point;
            for (int axis = 0; axis < dim; ++axis)
                point[axis] = std::ldexp(double(key.anchor[axis]), -int(height)) + half * (1 + reference[axis]);
            return root.World(point);
        }
        Point<dim> CellReference(index cell, const Point<dim> &world) const
        {
            const auto key = CellKey(cell);
            auto reference = root.Normalized(world);
            for (int axis = 0; axis < dim; ++axis)
                reference[axis] = std::ldexp(reference[axis] - std::ldexp(double(key.anchor[axis]), -int(height)), key.level + 1) - 1;
            return reference;
        }
        Box<dim> CellBounds(index cell) const { return root.WorldBounds(CellKey(cell), height); }

        /// Increasing root axes define the patch coordinates, independently
        /// of the outward normal sign and of the SFC orientation.
        std::array<Point<dim>, dim - 1> FaceTangents(index face) const
        {
            const auto normal = IntegrationFaceKey(face).axis;
            std::array<Point<dim>, dim - 1> tangents;
            int tangent = 0;
            for (int axis = 0; axis < dim; ++axis)
                if (axis != normal)
                {
                    for (int i = 0; i < dim; ++i)
                        tangents[tangent][i] = root.axes[i][axis];
                    ++tangent;
                }
            return tangents;
        }
        Point<dim> FacePoint(index face, const Point<dim - 1> &reference) const
        {
            const auto key = IntegrationFaceKey(face);
            const double half = std::ldexp(.5, -int(key.level));
            Point<dim> point;
            int tangent = 0;
            for (int axis = 0; axis < dim; ++axis)
            {
                point[axis] = std::ldexp(double(key.anchor[axis]), -int(height));
                if (axis != key.axis)
                    point[axis] += half * (1 + reference[tangent++]);
            }
            return root.World(point);
        }
        Point<dim> FaceReferenceInCell(index cell, index face, const Point<dim - 1> &reference) const
        {
            const auto map = FaceInCell(cell, face);
            Point<dim> result;
            int tangent = 0;
            for (int axis = 0; axis < dim; ++axis)
                if (axis == map.boxSide / 2)
                    result[axis] = map.boxSide % 2 ? 1 : -1;
                else
                {
                    double value = reference[tangent];
                    if (map.subface)
                        value = .5 * (value + (((map.subface - 1) >> tangent) & 1 ? 1 : -1));
                    result[axis] = value;
                    ++tangent;
                }
            return result;
        }
        Point<dim> OutwardNormal(index cell, index face) const
        {
            const auto map = FaceInCell(cell, face);
            Point<dim> result;
            for (int i = 0; i < dim; ++i)
                result[i] = (map.boxSide % 2 ? 1 : -1) * root.axes[i][map.boxSide / 2];
            return result;
        }
        Point<dim> CenterDisplacement(index from, index to) const
        {
            const auto a = CellKey(from), b = CellKey(to);
            const double halfDifference = std::ldexp(.5, -int(b.level)) - std::ldexp(.5, -int(a.level));
            Point<dim> result{};
            for (int axis = 0; axis < dim; ++axis)
            {
                const int64_t delta = int64_t(b.anchor[axis]) - int64_t(a.anchor[axis]);
                const double length = root.side * (std::ldexp(double(delta), -int(height)) + halfDifference);
                for (int i = 0; i < dim; ++i)
                    result[i] += root.axes[i][axis] * length;
            }
            return result;
        }
        double NormalDistance(index cell, index face) const
        {
            const auto other = OtherCell(cell, face);
            return .5 * (CellSide(cell) + (other == UnInitIndex ? 0 : CellSide(other)));
        }
        double CellVolume(index cell) const
        {
            const double side = CellSide(cell);
            double measure = 1;
            for (int axis = 0; axis < dim; ++axis)
                measure *= side;
            return measure;
        }
        Point<dim> CellCenter(index cell) const
        {
            const auto key = CellKey(cell);
            const double scale = std::ldexp(1., -int(height)), half = std::ldexp(.5, -int(key.level));
            Point<dim> point;
            for (int axis = 0; axis < dim; ++axis)
                point[axis] = key.anchor[axis] * scale + half;
            return root.World(point);
        }
        FaceMetric<dim> FaceGeometry(index face) const
        {
            const auto key = IntegrationFaceKey(face);
            return Metric(key, normalSigns(face, 0));
        }
        FaceMetric<dim> BoxSideGeometry(index cell, unsigned side) const
        {
            DNDS_check_throw_info(side < 2u * dim, "Cartesian box side out of range");
            const auto cellKey = CellKey(cell);
            FaceKey<dim> key{cellKey.anchor, cellKey.level, uint8_t(side / 2)};
            if (side % 2)
                key.anchor[side / 2] += uint32_t(uint64_t(1) << (height - key.level));
            return Metric(key, side % 2 ? 1 : -1);
        }

    private:
        template <class T>
        Runtime::PairReadView<T> SplitFaces(Runtime::ArrayView<const T> full) const
        {
            // Face publications use dense row-major tables. No metadata or
            // values are copied; the read scope retains both subviews.
            auto owned = full, ghost = full;
            owned.rows = ownedFaces;
            ghost.rows = localFaces - ownedFaces;
            if (ghost.data)
                ghost.data += ownedFaces * ghost.stride;
            return {owned, ghost};
        }
        FaceMetric<dim> Metric(const FaceKey<dim> &key, int sign) const
        {
            FaceMetric<dim> metric;
            Point<dim> point;
            const double scale = std::ldexp(1., -int(height)), width = std::ldexp(1., -int(key.level));
            for (int axis = 0; axis < dim; ++axis)
            {
                point[axis] = key.anchor[axis] * scale + (axis == key.axis ? 0 : .5 * width);
                metric.normal[axis] = sign * root.axes[axis][key.axis];
            }
            metric.center = root.World(point);
            metric.measure = 1;
            for (int axis = 1; axis < dim; ++axis)
                metric.measure *= root.side * width;
            return metric;
        }
    };

    template <int dim>
    class CartesianTreeMesh
    {
        using Tree = DyadicTree::DistributedDyadicTree<dim>;
        using Key = DyadicTree::DyadicNodeKey<dim>;
        struct State
        {
            Tree tree;
            CartesianRoot<dim> root;
            std::array<int32_t, 2 * dim> boundaryZones{};
            index ownedFaces = 0;
            Runtime::Array<uint32_t> cells, faces;
            Runtime::Array<index> cellFaces, faceCells, cellOwners;
            Runtime::Array<uint8_t> sideOffsets, parentMaps;
            Runtime::Array<int32_t> faceOwners;
            Runtime::Array<int8_t> normalSigns;
            Runtime::Array<ElemInfo> faceInfo;
            explicit State(Tree input, CartesianRoot<dim> placement) : tree(std::move(input)), root(placement) {}
        };
        std::shared_ptr<const State> _state;
        explicit CartesianTreeMesh(std::shared_ptr<const State> state) : _state(std::move(state)) {}

    public:
        class Read
        {
            friend class CartesianTreeMesh;
            std::shared_ptr<const State> _state;
            Runtime::Array<uint32_t>::ReadLease _cells, _faces;
            Runtime::Array<index>::ReadLease _cellFaces, _faceCells, _cellOwners;
            Runtime::Array<uint8_t>::ReadLease _sideOffsets, _parentMaps;
            Runtime::Array<int32_t>::ReadLease _faceOwners;
            Runtime::Array<int8_t>::ReadLease _normalSigns;
            Runtime::Array<ElemInfo>::ReadLease _faceInfo;
            explicit Read(std::shared_ptr<const State> state)
                : _state(std::move(state)), _cells(_state->cells.Read()), _faces(_state->faces.Read()),
                  _cellFaces(_state->cellFaces.Read()), _faceCells(_state->faceCells.Read()), _cellOwners(_state->cellOwners.Read()),
                  _sideOffsets(_state->sideOffsets.Read()), _parentMaps(_state->parentMaps.Read()),
                  _faceOwners(_state->faceOwners.Read()), _normalSigns(_state->normalSigns.Read()), _faceInfo(_state->faceInfo.Read()) {}

        public:
            CartesianMeshView<dim> HostView() const
            {
                return {_cells.View(), _faces.View(), _cellFaces.View(), _faceCells.View(), _cellOwners.View(),
                        _sideOffsets.View(), _parentMaps.View(), _faceOwners.View(), _normalSigns.View(), _faceInfo.View(),
                        _state->root, _state->tree.Topology().Height(), _state->tree.OwnedCount(),
                        _state->cells.RowCount(), _state->ownedFaces, _state->faces.RowCount(), _state->tree.Generation(), _state.get()};
            }
        };

        static CartesianTreeMesh Build(Tree tree, CartesianRoot<dim> root,
                                       DyadicTree::TreeQueryCounters *queries = nullptr,
                                       std::array<int32_t, 2 * dim> boundaryZones = {})
        {
            const auto context = tree.Context();
            std::array<double, dim * dim + dim + 1> rootData{};
            context->LocalStage([&]
                                {
                root.Validate(); size_t slot = 0;
                for (auto coordinate : root.origin) rootData[slot++] = coordinate;
                for (const auto &row : root.axes) for (auto value : row) rootData[slot++] = value;
                rootData[slot] = root.side;
                for (auto zone : boundaryZones) DNDS_check_throw_info(zone >= 0, "Cartesian root boundary zones must be nonnegative"); });
            auto lower = rootData, upper = rootData;
            MPI::AllreduceInPlace<MPI::Reduction::Min>(lower, context->Communicator());
            MPI::AllreduceInPlace<MPI::Reduction::Max>(upper, context->Communicator());
            context->Preflight(lower == upper, "Cartesian root differs between ranks");
            auto zoneLower = boundaryZones, zoneUpper = boundaryZones;
            MPI::AllreduceInPlace<MPI::Reduction::Min>(zoneLower, context->Communicator());
            MPI::AllreduceInPlace<MPI::Reduction::Max>(zoneUpper, context->Communicator());
            context->Preflight(zoneLower == zoneUpper, "Cartesian boundary zones differ between ranks");
            std::vector<DyadicTree::FaceNeighborQuery<dim>> faces;
            context->LocalStage([&]
                                {
                faces.reserve(CheckedSize::Multiply(size_t(tree.OwnedCount()), size_t(2 * dim)));
                for (index row = 0; row < tree.OwnedCount(); ++row)
                    for (unsigned side = 0; side < 2u * dim; ++side)
                        faces.push_back({tree.OwnedNode(row), side / 2, bool(side % 2)}); });
            const auto adjacent = tree.FaceLeafNeighbors(faces);
            std::shared_ptr<State> state;
            context->LocalStage([&]
                                {
                state = std::make_shared<State>(tree, root);
                state->boundaryZones = boundaryZones;
                const auto neighbors = adjacent.leaves.Read();
                std::map<Key, index> cellIndex;
                std::vector<DyadicTree::LeafLocation<dim>> cells;
                cells.reserve(size_t(tree.OwnedCount()));
                for (index row = 0; row < tree.OwnedCount(); ++row)
                {
                    const auto key = tree.OwnedNode(row);
                    cellIndex.emplace(key, row); cells.push_back({key, tree.Rank(), row});
                }
                for (index row = 0; row < adjacent.leaves.RowCount(); ++row)
                    for (const auto &neighbor : neighbors.View()[row])
                    {
                        const auto inserted = cellIndex.emplace(neighbor.key, index(cells.size()));
                        if (inserted.second) cells.push_back(neighbor);
                        else DNDS_check_throw_info(cells[size_t(inserted.first->second)].owner == neighbor.owner &&
                            cells[size_t(inserted.first->second)].local == neighbor.local, "inconsistent Cartesian ghost identity");
                    }
                // Canonical ghost order agrees with EntitySpace's ascending
                // rank-offset IDs. Owned rows remain the tree's curve order.
                std::sort(cells.begin() + tree.OwnedCount(), cells.end(), [](const auto &a, const auto &b)
                          { return std::tie(a.owner,a.local) < std::tie(b.owner,b.local); });
                for (size_t row = size_t(tree.OwnedCount()); row < cells.size(); ++row)
                    cellIndex[cells[row].key] = index(row);
                struct DraftFace
                {
                    FaceKey<dim> key;
                    std::array<index, 2> cells{UnInitIndex, UnInitIndex};
                    std::array<uint8_t, 4> maps{};
                    int32_t owner = -1;
                    int8_t sign = 1;
                };
                std::map<FaceKey<dim>, index> faceIndex;
                std::vector<DraftFace> patches;
                std::vector<std::vector<index>> incidence(size_t(tree.OwnedCount()));
                std::vector<std::array<uint8_t, 2 * dim + 1>> offsets(size_t(tree.OwnedCount()));
                auto parentMap = [&](const Key &cell, unsigned side, const FaceKey<dim> &patch)
                {
                    DNDS_check_throw_info(patch.level == cell.level || patch.level == cell.level + 1, "Cartesian face requires face 2:1 balance");
                    uint8_t code = 0;
                    if (patch.level > cell.level)
                    {
                        code = 1; unsigned bit = 0;
                        for (unsigned axis = 0; axis < unsigned(dim); ++axis)
                            if (axis != patch.axis)
                            {
                                if (patch.anchor[axis] != cell.anchor[axis]) code += uint8_t(1u << bit);
                                ++bit;
                            }
                    }
                    return std::array<uint8_t, 2>{uint8_t(side), code};
                };
                for (size_t query = 0; query < faces.size(); ++query)
                {
                    const auto &request = faces[query];
                    const index cell = index(query / (2 * dim));
                    const unsigned side = unsigned(query % (2 * dim));
                    const auto box = tree.Bounds(request.node);
                    const bool boundary = request.upper ? box.upper[request.axis] == tree.Topology().LatticeSize() : box.lower[request.axis] == 0;
                    const auto row = neighbors.View()[index(query)];
                    DNDS_check_throw_info(boundary ? row.size() == 0 : (row.size() == 1 || row.size() == (1u << (dim - 1))),
                        "Cartesian face has missing or unbalanced neighbors");
                    offsets[size_t(cell)][side] = uint8_t(incidence[size_t(cell)].size());
                    const size_t count = boundary ? 1 : row.size();
                    for (size_t slot = 0; slot < count; ++slot)
                    {
                        DraftFace patch;
                        patch.key.anchor = request.node.anchor;
                        patch.key.axis = uint8_t(request.axis);
                        patch.key.level = request.node.level;
                        patch.key.anchor[request.axis] = uint32_t(request.upper ? box.upper[request.axis] : box.lower[request.axis]);
                        if (boundary)
                        {
                            patch.cells[0] = cell;
                            patch.sign = request.upper ? 1 : -1;
                            patch.owner = tree.Rank();
                            const auto mapping = parentMap(request.node, side, patch.key);
                            patch.maps[0] = mapping[0]; patch.maps[1] = mapping[1];
                        }
                        else
                        {
                            const auto &other = row[index(slot)];
                            DNDS_check_throw_info(std::abs(int(other.key.level) - int(request.node.level)) <= 1, "unbalanced Cartesian face");
                            patch.key.level = std::max(request.node.level, other.key.level);
                            for (unsigned axis = 0; axis < unsigned(dim); ++axis)
                                if (axis != request.axis) patch.key.anchor[axis] = std::max(request.node.anchor[axis], other.key.anchor[axis]);
                            patch.cells[request.upper ? 0 : 1] = cell;
                            patch.cells[request.upper ? 1 : 0] = cellIndex.at(other.key);
                            patch.owner = tree.Codec().Interval(request.node).begin < tree.Codec().Interval(other.key).begin ? tree.Rank() : other.owner;
                            for (unsigned parent = 0; parent < 2; ++parent)
                            {
                                const auto mapping = parentMap(cells[size_t(patch.cells[parent])].key, 2 * request.axis + (parent == 0), patch.key);
                                patch.maps[2 * parent] = mapping[0]; patch.maps[2 * parent + 1] = mapping[1];
                            }
                        }
                        const auto inserted = faceIndex.emplace(patch.key, index(patches.size()));
                        if (inserted.second) patches.push_back(patch);
                        else
                        {
                            const auto &previous = patches[size_t(inserted.first->second)];
                            DNDS_check_throw_info(previous.cells == patch.cells && previous.maps == patch.maps && previous.owner == patch.owner && previous.sign == patch.sign,
                                "nonreciprocal Cartesian face publication");
                        }
                        incidence[size_t(cell)].push_back(inserted.first->second);
                    }
                    DNDS_check_throw_info(incidence[size_t(cell)].size() <= 2 * dim * (1u << (dim - 1)), "Cartesian face incidence exceeds 2:1 bound");
                    offsets[size_t(cell)][side + 1] = uint8_t(incidence[size_t(cell)].size());
                }
                std::vector<index> permutation(patches.size()), inverse(patches.size());
                std::iota(permutation.begin(), permutation.end(), index(0));
                std::sort(permutation.begin(), permutation.end(), [&](index a, index b)
                    {
                        const bool ownA = patches[size_t(a)].owner == tree.Rank(), ownB = patches[size_t(b)].owner == tree.Rank();
                        return ownA != ownB ? ownA : patches[size_t(a)].key < patches[size_t(b)].key;
                    });
                for (size_t row = 0; row < permutation.size(); ++row)
                {
                    inverse[size_t(permutation[row])] = index(row);
                    state->ownedFaces += patches[size_t(permutation[row])].owner == tree.Rank();
                }
                state->cells = Runtime::BuildArrayRows<uint32_t>(cells.size(), [](size_t) { return dim + 1; },
                    [&](size_t row, auto out) { std::copy(cells[row].key.anchor.begin(), cells[row].key.anchor.end(), out.begin()); out[dim] = cells[row].key.level; }, dim + 1);
                state->cellOwners = Runtime::BuildArrayRows<index>(cells.size(), [](size_t) { return 2; },
                    [&](size_t row, auto out) { out[0] = cells[row].owner; out[1] = cells[row].local; }, 2);
                state->cellFaces = Runtime::BuildArrayRows<index>(incidence.size(), [&](size_t row) { return incidence[row].size(); },
                    [&](size_t row, auto out) { for (size_t slot = 0; slot < incidence[row].size(); ++slot) out[index(slot)] = inverse[size_t(incidence[row][slot])]; });
                state->sideOffsets = Runtime::BuildArrayRows<uint8_t>(offsets.size(), [](size_t) { return 2 * dim + 1; },
                    [&](size_t row, auto out) { std::copy(offsets[row].begin(), offsets[row].end(), out.begin()); }, 2 * dim + 1);
                state->faces = Runtime::BuildArrayRows<uint32_t>(patches.size(), [](size_t) { return dim + 2; },
                    [&](size_t row, auto out)
                    {
                        const auto &key = patches[size_t(permutation[row])].key;
                        std::copy(key.anchor.begin(), key.anchor.end(), out.begin()); out[dim] = key.level; out[dim + 1] = key.axis;
                    }, dim + 2);
                state->faceCells = Runtime::BuildArrayRows<index>(patches.size(), [](size_t) { return 2; },
                    [&](size_t row, auto out) { const auto &pair = patches[size_t(permutation[row])].cells; std::copy(pair.begin(), pair.end(), out.begin()); }, 2);
                state->parentMaps = Runtime::BuildArrayRows<uint8_t>(patches.size(), [](size_t) { return 4; },
                    [&](size_t row, auto out) { const auto &maps = patches[size_t(permutation[row])].maps; std::copy(maps.begin(), maps.end(), out.begin()); }, 4);
                state->faceOwners = Runtime::BuildArrayRows<int32_t>(patches.size(), [](size_t) { return 1; },
                    [&](size_t row, auto out) { out[0] = patches[size_t(permutation[row])].owner; }, 1);
                state->normalSigns = Runtime::BuildArrayRows<int8_t>(patches.size(), [](size_t) { return 1; },
                    [&](size_t row, auto out) { out[0] = patches[size_t(permutation[row])].sign; }, 1);
                state->faceInfo = Runtime::BuildArrayRows<ElemInfo>(patches.size(), [](size_t) { return 1; },
                    [&](size_t row, auto out)
                    {
                        const auto &patch = patches[size_t(permutation[row])];
                        ElemInfo info;
                        info.setElemType(dim == 2 ? Elem::Line2 : Elem::Quad4);
                        info.zone = patch.cells[1] == UnInitIndex ? boundaryZones[patch.maps[0]] : INTERNAL_ZONE;
                        out[0] = info;
                    }, 1); });
            if (queries)
                *queries = adjacent.counters;
            return CartesianTreeMesh(std::move(state));
        }
        Read AcquireRead() const { return Read(_state); }
        const Tree &Topology() const { return _state->tree; }
        const CartesianRoot<dim> &Root() const { return _state->root; }
        const auto &BoundaryZones() const { return _state->boundaryZones; }
        /// Collective compact owned-leaf checkpoint; holes are 0 active / 1 hole.
        /// Ghosts and conforming faces are reconstructed on read. No geometry is expanded.
        void WriteArchive(Serializer::SerializerBaseSSP serializer, const std::string &name,
                          const Runtime::Array<uint8_t> &holes,
                          DyadicTree::BalanceMode balance = DyadicTree::BalanceMode::Face) const;
        static CartesianTreeMesh ReadArchive(std::shared_ptr<Runtime::CommunicationContext> context,
                                             Serializer::SerializerBaseSSP serializer, const std::string &name, Runtime::Array<uint8_t> &holes,
                                             Serializer::ArrayGlobalOffset partition = Serializer::ArrayGlobalOffset_Unknown,
                                             DyadicTree::BalanceMode *balance = nullptr);
        /// Output-only Quad4/Hex8 cells; cell arrays follow owned leaf order.
        /// Hole=1 is retained as data; includeHoles=false additionally sets the
        /// standard VTK hidden-cell ghost flag without changing array ordering.
        void WriteVTKHDF(std::string filename, std::string series, double time,
                         const VTKHDFArrayList &cellArrays, const Runtime::Array<uint8_t> &holes,
                         bool includeHoles = true, const VTKHDFSettings &settings = {}) const;
        /// Axis-aligned roots (including signed axis permutations). Writes one
        /// VTKHDF 2.4 tree with leaf Hole and OwnerRank arrays in VTK node order.
        void WriteHyperTreeGridVTKHDF(std::string filename, std::string series, double time,
                                      const VTKHDFArrayList &cellArrays, const Runtime::Array<uint8_t> &holes,
                                      bool includeHoles = true, const VTKHDFSettings &settings = {}) const;
        std::shared_ptr<const void> Publication() const { return _state; }
    };
}

#include "CartesianTreeArchive.tpp"
#include "CartesianTreeOutput.tpp"
