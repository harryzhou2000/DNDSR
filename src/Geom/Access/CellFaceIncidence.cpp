#include "Geom/Access/CellFaceIncidence.hpp"
#include "Geom/Unstructured/UnstructuredMesh.hpp"
#include "Geom/Unstructured/UnstructuredMeshSnapshot.hpp"

namespace DNDS::Geom
{
    namespace
    {
        template <class T>
        struct FrozenPair
        {
            Runtime::ArrayPair<T> values;
            typename Runtime::ArrayPair<T>::ReadLease read;
            FrozenPair(Runtime::ArrayPair<T> source, Runtime::Device device)
                : values(std::move(source)), read(values.ReadCombined({device, nullptr})) {}
            Runtime::PairReadView<T> View() const { return read.View(); }
            Runtime::ArrayPair<T> Placed(Runtime::Device device, Runtime::ExecutionContext context, const char *name) const
            {
                Runtime::ArrayPair<T> result{values.owned.To(device, context), values.ghost.To(device, context)};
                result.owned.SetName(std::string("Geom/cellFaceIncidences/") + name + "/owned", DNDS_ALLOCATION_SITE());
                result.ghost.SetName(std::string("Geom/cellFaceIncidences/") + name + "/ghost", DNDS_ALLOCATION_SITE());
                return result;
            }
            void Visit(const std::function<void(uint64_t, size_t, Runtime::Device)> &visitor) const
            {
                values.owned.SharedStorage()->VisitAllocations(visitor);
                values.ghost.SharedStorage()->VisitAllocations(visitor);
            }
        };
    }

    struct CellFaceIncidenceRead::Data
    {
        std::shared_ptr<UnstructuredMesh> source;
        Runtime::VersionStamp stamp;
        Runtime::Device device;
        FrozenPair<index> cellFaces, faceCells;
        FrozenPair<ElemInfo> faceInfo;
        std::optional<FrozenPair<NodePeriodicBits>> bits;
        std::optional<FrozenPair<index>> neighbors;
        CellFaceIncidenceView view;

        Data(std::shared_ptr<UnstructuredMesh> mesh, Runtime::VersionStamp generation, Runtime::Device where,
             Runtime::ArrayPair<index> cells, Runtime::ArrayPair<index> faces, Runtime::ArrayPair<ElemInfo> info,
             std::optional<Runtime::ArrayPair<NodePeriodicBits>> images,
             std::optional<Runtime::ArrayPair<index>> neighborRows)
            : source(std::move(mesh)), stamp(std::move(generation)), device(where),
              cellFaces(std::move(cells), where), faceCells(std::move(faces), where), faceInfo(std::move(info), where)
        {
            if (images)
                bits.emplace(std::move(*images), where);
            if (neighborRows)
                neighbors.emplace(std::move(*neighborRows), where);
            view = {cellFaces.View(), faceCells.View(), bits ? bits->View() : Runtime::PairReadView<NodePeriodicBits>{},
                    faceInfo.View(), bool(bits), neighbors ? neighbors->View() : Runtime::PairReadView<index>{}};
            view.ValidateDevice(device);
        }
    };

    CellFaceIncidenceStorage CellFaceIncidenceStorage::Capture(std::shared_ptr<UnstructuredMesh> source)
    {
        DNDS_check_throw_info(source, "cell-face incidence capture requires a live mesh");
        // Normal semantic validation establishes ordered local incidences and
        // periodic side bits. This setup guard also excludes publication while
        // selecting shared handles from the authoritative host snapshot.
        const auto guard = source->AcquireRead(MeshReadRequirements::CellFlux());
        const auto native = source->CurrentNativeState();
        const auto &snapshot = native->Snapshot(Runtime::Device::Host());
        const auto &state = snapshot.Live();
        const auto &cells = state.relations[size_t(MeshRelation::CellFaces)];
        const auto &faces = state.relations[size_t(MeshRelation::FaceCells)];
        DNDS_check_throw_info(cells && faces && state.faceInfo &&
                                  (!state.semantics.isPeriodic || state.cellFacesPbi),
                              "canonical cell-face incidence publication is incomplete");
        auto data = std::make_shared<CellFaceIncidenceRead::Data>(source,
                                                                  source->versions.Stamp(Runtime::Change::Topology | Runtime::Change::Distribution | Runtime::Change::Layout | Runtime::Change::Interface),
                                                                  Runtime::Device::Host(), *cells, *faces, *state.faceInfo,
                                                                  state.semantics.isPeriodic ? state.cellFacesPbi : std::nullopt,
                                                                  state.relations[size_t(MeshRelation::CellFaceCells)]);
        return CellFaceIncidenceStorage(std::move(data));
    }

    CellFaceIncidenceStorage CellFaceIncidenceStorage::Placed(Runtime::Device device, Runtime::ExecutionContext context) const
    {
        DNDS_check_throw_info(_data && context.device == (device == Runtime::Device::Host() ? _data->device : device),
                              "cell-face incidence placement context differs");
        const auto guard = _data->source->versions.Read();
        _data->stamp.Validate();
        if (device == _data->device)
            return *this;
        std::optional<Runtime::ArrayPair<NodePeriodicBits>> images;
        if (_data->bits)
            images = _data->bits->Placed(device, context, "cellFaceBits");
        std::optional<Runtime::ArrayPair<index>> neighbors;
        if (_data->neighbors)
            neighbors = _data->neighbors->Placed(device, context, "cellFaceNeighbors");
        auto data = std::make_shared<CellFaceIncidenceRead::Data>(_data->source, _data->stamp, device,
                                                                  _data->cellFaces.Placed(device, context, "cellFaces"), _data->faceCells.Placed(device, context, "faceCells"),
                                                                  _data->faceInfo.Placed(device, context, "faceInfo"), std::move(images), std::move(neighbors));
        return CellFaceIncidenceStorage(std::move(data));
    }

    struct CellFaceIncidenceRead::Scope
    {
        Runtime::ArrayPair<index>::ReadLease cellFaces, faceCells;
        Runtime::ArrayPair<ElemInfo>::ReadLease faceInfo;
        std::optional<Runtime::ArrayPair<NodePeriodicBits>::ReadLease> bits;
        std::optional<Runtime::ArrayPair<index>::ReadLease> neighbors;
        Scope(const CellFaceIncidenceRead::Data &data, Runtime::ExecutionContext context)
            : cellFaces(data.cellFaces.values.ReadCombined(context)),
              faceCells(data.faceCells.values.ReadCombined(context)),
              faceInfo(data.faceInfo.values.ReadCombined(context))
        {
            if (data.bits)
                bits.emplace(data.bits->values.ReadCombined(context));
            if (data.neighbors)
                neighbors.emplace(data.neighbors->values.ReadCombined(context));
        }
    };

    CellFaceIncidenceRead::CellFaceIncidenceRead(std::shared_ptr<const Data> data, Runtime::ExecutionContext context)
        : _data(std::move(data)), _generation(_data->source->versions.Read())
    {
        DNDS_check_throw_info(context.device == _data->device, "cell-face incidence read context device differs");
        _data->stamp.Validate();
        if (context.stream)
            _scope = std::make_unique<Scope>(*_data, context);
    }
    CellFaceIncidenceRead::CellFaceIncidenceRead(CellFaceIncidenceRead &&) noexcept = default;
    CellFaceIncidenceRead::~CellFaceIncidenceRead() = default;
    CellFaceIncidenceView CellFaceIncidenceRead::View() const { return _data->view; }
    CellFaceIncidenceRead CellFaceIncidenceStorage::AcquireRead() const
    {
        DNDS_check_throw_info(_data, "cell-face incidence publication is empty");
        return CellFaceIncidenceRead(_data, {_data->device, nullptr});
    }
    CellFaceIncidenceRead CellFaceIncidenceStorage::AcquireRead(Runtime::ExecutionContext context) const
    {
        DNDS_check_throw_info(_data, "cell-face incidence publication is empty");
        return CellFaceIncidenceRead(_data, context);
    }
    Runtime::Device CellFaceIncidenceStorage::GetDevice() const
    {
        DNDS_check_throw_info(_data, "cell-face incidence publication is empty");
        return _data->device;
    }
    std::optional<Runtime::Array<index>> CellFaceIncidenceStorage::SharedOwnedNeighbors() const
    {
        DNDS_check_throw_info(_data, "cell-face incidence publication is empty");
        _data->stamp.Validate();
        if (!_data->neighbors)
            return std::nullopt;
        const auto &array = _data->neighbors->values.owned;
        const auto &layout = array.Layout();
        if (!layout.IsRagged() && !(layout.Kind() == Runtime::RowLayoutKind::Table && layout.Stride() == layout.Width()))
            return std::nullopt;
        return Runtime::Array<index>::FromStorage(Runtime::RowLayout::Dense(layout.Elements(), 1),
                                                  array.SharedStorage()->Values());
    }
    void CellFaceIncidenceStorage::VisitAllocations(const std::function<void(uint64_t, size_t, Runtime::Device)> &visitor) const
    {
        DNDS_check_throw_info(_data, "cell-face incidence publication is empty");
        _data->cellFaces.Visit(visitor);
        _data->faceCells.Visit(visitor);
        _data->faceInfo.Visit(visitor);
        if (_data->bits)
            _data->bits->Visit(visitor);
        if (_data->neighbors)
            _data->neighbors->Visit(visitor);
    }
}
