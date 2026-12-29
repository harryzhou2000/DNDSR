#include "ForegroundSnapshot.hpp"
#include "Geom/Unstructured/UnstructuredMeshState.hpp"
#include "Geom/Setup/EntityHaloBatch.hpp"
#include <cmath>

namespace DNDS::Geom::TreeOverset
{
    void MaterialCell::Validate(int dimension) const
    {
        DNDS_check_throw_info(persistentId >= 0, "material geometry needs a persistent nonnegative cell ID");
        const auto geometry = Geometry(); // also rejects every P2 type
        DNDS_check_throw_info(geometry.GetCapabilities().dimension == dimension, "material geometry dimension mismatch");
        DNDS_check_throw_info(std::isfinite(interpolationError) && interpolationError >= 0, "invalid cell interpolation error");
        const auto valid = unsigned(1u << Elem::Element{type}.GetNumFaces()) - 1;
        DNDS_check_throw_info(((faces.wall | faces.exterior | faces.symmetry) & ~valid) == 0 &&
                                  !(faces.wall & faces.exterior) && !(faces.wall & faces.symmetry) && !(faces.exterior & faces.symmetry),
                              "overlapping or invalid fitted face slots");
        for (int node = 0; node < geometry.GetCapabilities().nodes; ++node)
            DNDS_check_throw_info(std::isfinite(distance[node]) && std::isfinite(nodalError[node]) && nodalError[node] >= 0,
                                  "finite material distance and nonnegative error are required; tags are not infinities");
    }

    struct MaterialRows::Native
    {
        std::shared_ptr<const UnstructuredMeshState> source;
        EntitySpace cells;
        std::shared_ptr<const Runtime::Array<index>::ReadLease> ids;
        DNDS_RAW_POINTER(abi, "borrowed FG member communicator during assembly")
        MPI_Comm domain;
        uint32_t body;
        bool declaresWall;
        std::vector<std::array<real, 2>> nodal, numerical;
        std::vector<real> errors;
        std::vector<MaterialFaces> faces;
    };

    MaterialRows::MaterialRows(std::vector<MaterialCell> rows) : _size(rows.size())
    {
        _blocks.push_back({0, _size, {}, std::make_shared<const std::vector<MaterialCell>>(std::move(rows))});
    }
    const MaterialRows::Block &MaterialRows::At(size_t row) const
    {
        DNDS_check_throw_info(row < _size, "material row outside publication");
        return *std::upper_bound(_blocks.begin(), _blocks.end(), row, [](size_t r, const auto &block)
                                 { return r < block.end; });
    }
    void MaterialRows::Append(const MaterialRows &body)
    {
        DNDS_check_throw_info(&body != this && body.size() <= size_t(INT64_MAX) - _size, "invalid material block concatenation");
        for (const auto &block : body._blocks)
            _blocks.push_back({block.begin + _size, block.end + _size, block.native, block.rows});
        _size += body.size();
    }

    size_t MaterialRows::Offset(uint32_t body, const MaterialRows &capture) const
    {
        DNDS_check_throw_info(capture._blocks.size() == 1 && capture._blocks.front().native &&
                                  capture._blocks.front().native->body == body,
                              "expected one native foreground publication");
        for (const auto &block : _blocks)
            if (block.native == capture._blocks.front().native)
                return block.begin;
        throw std::runtime_error("foreground capture differs from the overlay publication");
    }

    MaterialFaces MaterialRows::Faces(size_t row) const
    {
        const auto &block = At(row);
        row -= block.begin;
        return block.native ? block.native->faces[row] : block.rows->at(row).faces;
    }

    uint32_t MaterialRows::Body(size_t row) const
    {
        const auto &block = At(row);
        return block.native ? block.native->body : block.rows->at(row - block.begin).body;
    }

    MaterialCell MaterialRows::operator[](size_t row) const
    {
        const auto &block = At(row);
        row -= block.begin;
        if (!block.native)
            return block.rows->at(row);
        const auto &n = *block.native;
        // The native publication pins its immutable host read and combined
        // ID allocation. Never reacquire through a possibly replaced facade.
        const auto &view = n.source->BorrowHostView();
        MaterialCell result;
        result.body = n.body;
        result.faces = n.faces[row];
        result.persistentId = n.ids->View()(row, 0);
        result.type = view.GetCellInfo(index(row)).getElemType();
        result.interpolationError = n.errors[row];
        const auto cone = view.CellNodes(index(row));
        for (size_t slot = 0; slot < cone.size(); ++slot)
        {
            const auto &value = n.nodal[size_t(cone[slot])];
            result.distance[slot] = value[0];
            result.nodalError[slot] = value[1];
            const auto point = view.GetCoordNodeOnCell(index(row), rowsize(slot));
            std::copy_n(point.data(), 3, result.coordinates.begin() + 3 * slot);
        }
        return result;
    }

    std::array<real, 16> MaterialRows::NumericalDistance(size_t row) const
    {
        const auto &block = At(row);
        DNDS_check_throw_info(block.native && !block.native->numerical.empty(), "missing distinct no-slip field");
        const auto &n = *block.native;
        const auto cone = n.source->BorrowHostView().CellNodes(index(row - block.begin));
        std::array<real, 16> result{};
        for (size_t i = 0; i < cone.size(); ++i)
        {
            const auto &value = n.numerical.at(size_t(cone[i]));
            result[i] = value[0];
            result[i + 8] = value[1];
        }
        return result;
    }

    bool MaterialRows::DeclaresWall(uint32_t body) const
    {
        return std::any_of(_blocks.begin(), _blocks.end(), [&](const Block &block)
                           { return block.native && block.native->body == body && block.native->declaresWall; });
    }

    bool MaterialRows::NativeTopology() const
    {
        return std::all_of(_blocks.begin(), _blocks.end(), [](const Block &block)
                           { return bool(block.native); });
    }

    std::vector<uint8_t> MaterialRows::SelectedFaces(const std::shared_ptr<Runtime::CommunicationContext> &context,
                                                     size_t bodies, const Runtime::Array<uint8_t> &active) const
    {
        using Rows = Setup::EntityHaloRows<uint8_t, 1>;
        std::vector<std::optional<Rows>> slots;
        std::vector<uint8_t> result;
        context->LocalStage([&]
                            {
            const auto &layout = active.Layout();
            DNDS_check_throw_info(NativeTopology() && layout.RowCount() == index(size()) &&
                                      !layout.IsVariable() && layout.Width() == 1,
                                  "selected fitted faces require one activity flag per native parent");
            slots.resize(bodies);
            result.resize(size());
            const auto flags = active.Read();
            for (const auto &block : _blocks)
            {
                const auto &n = *block.native;
                DNDS_check_throw_info(n.body < slots.size() && !slots[n.body],
                                      "expected one native parent block per fitted body");
                auto &slot = slots[n.body].emplace(Rows{n.cells, n.domain, 1, {}});
                slot.values.reserve(block.end - block.begin);
                for (size_t i = block.begin; i < block.end; ++i)
                    slot.values.push_back({flags.View()(i, 0)});
            } });
        Setup::EntityHaloBatch::Exchange(context, slots);
        context->LocalStage([&]
                            {
            for (const auto &block : _blocks)
            {
                const auto &n = *block.native;
                const auto &view = n.source->BorrowHostView();
                const auto &flags = slots[n.body]->values;
                for (size_t i = 0; i < block.end - block.begin; ++i)
                {
                    if (!flags[i][0])
                    {
                        result[block.begin + i] = n.faces[i].wall;
                        continue;
                    }
                    uint8_t bits = n.faces[i].exterior;
                    const auto faces = view.CellFaces(index(i));
                    for (size_t f = 0; f < faces.size(); ++f)
                    {
                        const index other = view.CellFaceOther(index(i), faces[f], rowsize(f));
                        if (other != UnInitIndex && !flags.at(size_t(other))[0])
                            bits |= MaterialFaces::Bit(f);
                    }
                    result[block.begin + i] = bits;
                }
            } });
        return result;
    }

    ForegroundSnapshot ForegroundSnapshot::Capture(UnstructuredMesh &mesh, uint32_t body,
                                                   EntityField<real> &nodalDistanceAndError,
                                                   const EntityField<real> &cellInterpolationError,
                                                   uint64_t fieldVersion)
    {
        auto context = mesh.CurrentNativeState()->PreparationCommunication();
        if (!context)
            context = Runtime::CommunicationContext::Duplicate(mesh.mpi.comm);
        auto result = CaptureBatch(context, {{std::ref(mesh), body, std::cref(nodalDistanceAndError), std::cref(cellInterpolationError), fieldVersion, {}, {}, {}}});
        return std::move(*result.front());
    }

    std::vector<std::optional<ForegroundSnapshot>> ForegroundSnapshot::CaptureBatch(
        const std::shared_ptr<Runtime::CommunicationContext> &context, const std::vector<Input> &inputs)
    {
        using Rows = Setup::EntityHaloRows<real, 4>;
        DNDS_check_throw_info(context, "missing foreground snapshot context");
        std::vector<std::optional<ForegroundSnapshot>> snapshots(inputs.size());
        std::vector<std::optional<EntitySpace>> nodes(inputs.size());
        std::vector<std::optional<Rows>> fields(inputs.size());
        std::string signature;
        context->LocalStage([&]
                            {
            for(size_t i=0;i<inputs.size();++i)
            {
                const auto &slot = inputs[i];
                signature += std::to_string(slot.body) + "/" + std::to_string(slot.version) + "/";
                for (const auto &name : {std::cref(slot.distanceName), std::cref(slot.errorName)})
                    signature += std::to_string(name.get().size()) + "/" + name.get();
                const auto &boundary = slot.boundary;
                signature += "/" + std::to_string(boundary.wallZones.size());
                for (const auto zone : boundary.wallZones)
                    signature += "/" + std::to_string(zone);
                signature += "/" + std::to_string(boundary.symmetry.side) + "/" + std::to_string(boundary.symmetry.zone) + "/";
                signature.append(reinterpret_cast<const char *>(&boundary.symmetry.tolerance), sizeof(real));
                if (!slot.mesh) continue;
                auto &mesh = *slot.mesh;
                DNDS_check_throw_info(slot.distance && slot.error, "missing foreground fields");
                nodes[i].emplace(mesh.Entities(EntityKind::Node));
                const auto cells = mesh.Entities(EntityKind::Cell);
                slot.distance->Validate(*nodes[i]);
                slot.error->Validate(cells);
                const auto nodal = slot.distance->Read(*nodes[i]);
                const auto errors = slot.error->Read(cells);
                for(index row = 0; row < cells.NumOwned(); ++row)
                    DNDS_check_throw_info(errors.View()[size_t(row)].size() == 1, "cell interpolation error needs one column");
                auto &values = fields[i].emplace(Rows{*nodes[i], mesh.getMPI().comm, 0, {}});
                values.values.resize(nodes[i]->NumOwned());
                for(index row=0;row<nodes[i]->NumOwned();++row)
                {
                    const auto data = nodal.View()[size_t(row)];
                    DNDS_check_throw_info((data.size()==2 || data.size()==4) && (!values.columns || values.columns==size_t(data.size())),
                                          "distance descriptor needs consistent pairs of values and errors");
                    values.columns = data.size();
                    for (size_t j = 0; j < values.columns; ++j)
                        values.values[row][j] = data[j];
                }
                snapshots[i].emplace(ForegroundSnapshot{mesh.CurrentNativeState(),cells,slot.body,slot.version,{}});
            } });
        Setup::AgreeControl(context, signature);
        if (inputs.empty())
            return snapshots;
        Setup::EntityHaloBatch::Exchange(context, fields);
        context->LocalStage([&]
                            {
        for(size_t i=0;i<inputs.size();++i)
        {
            if(!fields[i]) continue;
            const auto &slotInput = inputs[i];
            auto &mesh = *slotInput.mesh;
            auto &result = *snapshots[i];
            const auto &source = result.source;
            const auto &cells = result.cellSpace;
            const auto &field = *fields[i];
            cells.Validate();
            field.space.Validate();
            DNDS_check_throw_info(source == mesh.CurrentNativeState(), "foreground changed during capture");
            const uint32_t body = slotInput.body;
            const auto errors = slotInput.error->Read(cells);
            const auto read = mesh.AcquireRead(MeshReadRequirements::CellFlux());
            const auto view = read.HostView();
            auto native = std::make_shared<MaterialRows::Native>(MaterialRows::Native{
                source, cells, source->ReadOriginalEntityIds(EntityKind::Cell), mesh.getMPI().comm, body,
                !slotInput.boundary.wallZones.empty(), {}, {}, {}, {}});
            native->nodal.resize(field.values.size());
            if (field.columns == 4)
                native->numerical.resize(field.values.size());
            for (size_t node = 0; node < field.values.size(); ++node)
            {
                const auto &value = field.values[node];
                native->nodal[node] = {value[0], value[1]};
                if (field.columns == 4)
                {
                    DNDS_check_throw_info(std::isfinite(value[2]) && value[2] >= 0 && std::isfinite(value[3]) && value[3] >= 0,
                                          "invalid numerical wall field");
                    native->numerical[node] = {value[2], value[3]};
                }
            }
            auto &rows = result.cells;
            rows._size = size_t(cells.NumOwned());
            rows._blocks.push_back({0, rows._size, native, {}});
            native->errors.resize(rows.size());
            native->faces.resize(rows.size());
            const auto &boundary = slotInput.boundary;
            const auto localFaces = mesh.Entities(EntityKind::Face).NumLocal();
            for (index row = 0; row < cells.NumOwned(); ++row)
            {
                const auto type = view.GetCellInfo(row).getElemType();
                const auto capability = ElementsGeometry::Capabilities(type);
                const auto cone = view.CellNodes(row);
                DNDS_check_throw_info(capability.firstOrder && capability.nodes <= 8 && cone.size() == size_t(capability.nodes),
                                      "foreground capture requires a complete P1 cell");
                native->errors[row] = errors.View()(size_t(row), 0);
                const auto faces = view.CellFaces(row);
                DNDS_check_throw_info(faces.size() == size_t(Elem::Element{type}.GetNumFaces()), "incomplete native FG face incidence");
                for (size_t slot = 0; slot < faces.size(); ++slot)
                {
                    const auto face = faces[slot];
                    DNDS_check_throw_info(face >= 0 && face < localFaces, "missing fitted face");
                    const auto zone = view.GetFaceZone(face);
                    const auto other = view.CellFaceOther(row, face, rowsize(slot));
                    const bool wall = std::find(boundary.wallZones.begin(), boundary.wallZones.end(), zone) != boundary.wallZones.end();
                    const bool seam = boundary.symmetry.Enabled() && zone == boundary.symmetry.zone;
                    if (other != UnInitIndex)
                    {
                        DNDS_check_throw_info(!wall && !seam && other >= 0 && other < cells.NumLocal(), "invalid interior fitted face");
                        continue;
                    }
                    DNDS_check_throw_info(!(wall && seam), "symmetry and physical wall zones overlap");
                    auto &bits = native->faces[row];
                    (wall ? bits.wall : seam ? bits.symmetry : bits.exterior) |= MaterialFaces::Bit(slot);
                }
                rows[size_t(row)].Validate(mesh.dim);
            }
        } });
        return snapshots;
    }
}
