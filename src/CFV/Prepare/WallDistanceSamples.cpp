#include "CFV/Plans/WallDistanceSamples.hpp"
#include "CFV/Transition/DerivedDataTransfer.hpp"
#include "DNDS/Core/IndexBounds.hpp"
#include "Geom/Unstructured/UnstructuredMesh.hpp"
#include "Geom/Quadratures/Quadrature.hpp"
#include "DNDS/Runtime/Communication/RowTransfer.hpp"
#include <limits>

namespace DNDS::CFV
{
    namespace R = Runtime;
    namespace Detail
    {
        struct WallDistanceData
        {
            ssp<Geom::UnstructuredMesh> mesh;
            R::VersionStamp stamp;
            int intOrder;
            real localMinimumCellCenter = std::numeric_limits<real>::infinity();
            real localMinimumFirstLayer = std::numeric_limits<real>::infinity();
            R::Array<real> cells, faces, mean;
            QuadratureLayout cellLayout, faceLayout;
            std::optional<R::Array<WallCellDistance>> firstLayerCells;
        };
    }
    namespace
    {
        Geom::MeshReadRequirements Requirements()
        {
            auto requirements = Geom::MeshReadRequirements::CellFlux();
            requirements.wallDistance = true;
            return requirements;
        }
    }
    R::ArrayPair<uint8_t> WallDistanceSamples::BuildFirstLayerMask(
        Geom::UnstructuredMesh &mesh, std::shared_ptr<R::CommunicationContext> communication,
        const std::function<bool(int)> &isWallZone)
    {
        R::ArrayPair<uint8_t> flags;
        communication->LocalStage([&]
                                  {
            auto access = mesh.AcquireRead(Geom::MeshReadRequirements::CellFlux());
            const auto view = access.HostView();
            flags.owned = R::Array<uint8_t>(R::RowLayout::Dense(view.NumCell(), 1));
            flags.ghost = R::Array<uint8_t>(R::RowLayout::Dense(view.NumCellGhost(), 1));
            auto write = flags.owned.Write();
            const auto marked = write.View<R::FixedRows<1>>();
            for (index iCell = 0; iCell < view.NumCell(); ++iCell)
            {
                const auto faces = view.CellFaces(iCell);
                marked(iCell, 0) = std::any_of(faces.begin(), faces.end(), [&](index iFace)
                                              {
                    const auto zone = view.GetFaceZone(iFace);
                    return Geom::FaceIDIsExternalBC(zone) && isWallZone(zone); });
            } });
        const auto route = mesh.Entities(Geom::EntityKind::Cell).BuildRowTransferPlan(communication);
        R::PayloadPlan(route, flags.owned.Layout(), flags.ghost.Layout(), R::ElementSchema::For<uint8_t>())
            .Bind(flags.owned, flags.ghost, R::TransferTransport::Direct,
                  {R::TransferMode::Transient, communication})
            .Begin()
            .Wait();
        return flags;
    }
    WallDistanceSamples WallDistanceSamples::Construct(ssp<Geom::UnstructuredMesh> mesh, int intOrder,
                                                       real minimumDistance,
                                                       OptionalRef<const R::ArrayPair<uint8_t>> firstLayer,
                                                       FirstLayerWallDistance method, bool retainFirstLayer, bool replaceSamples,
                                                       bool centerQuadratureSamples, const QuadratureLayout *cellLayout,
                                                       const QuadratureLayout *faceLayout,
                                                       const WallDistanceSamples *source, DerivedDataTransfer *transfer)
    {
        const auto build = [&]()
        {
            DNDS_check_throw_info(mesh && intOrder >= 1 && intOrder <= Geom::Elem::INT_ORDER_MAX &&
                                      std::isfinite(minimumDistance) && minimumDistance >= 0,
                                  "invalid wall-distance sampling setup");
            auto read = mesh->AcquireRead(Requirements());
            const auto view = read.HostView();
            std::optional<R::ArrayPair<uint8_t>::ReadLease> firstLayerRead;
            if (firstLayer)
            {
                DNDS_check_throw_info(firstLayer->owned.RowCount() == view.NumCell() &&
                                          firstLayer->ghost.RowCount() == view.NumCellGhost(),
                                      "wall-distance first-layer mask is not aligned to cell rows");
                firstLayerRead.emplace(firstLayer->Read());
            }
            using MaskView = R::PairReadView<uint8_t, R::AccessBoundsChecks, R::FixedRows<1>>;
            const MaskView selected = firstLayerRead ? firstLayerRead->View<R::FixedRows<1>>() : MaskView{};
            auto data = std::make_shared<Detail::WallDistanceData>();
            data->mesh = std::move(mesh);
            data->stamp = data->mesh->versions.Stamp(R::Change::All);
            data->intOrder = intOrder;
            std::vector<size_t> cellSizes(size_t(view.NumCellProc())), faceSizes(size_t(view.NumFaceProc()));
            for (index iCell = 0; iCell < view.NumCellProc(); ++iCell)
                cellSizes[size_t(iCell)] = Geom::Elem::Quadrature(view.GetCellElement(iCell), intOrder).GetNumPoints();
            for (index iFace = 0; iFace < view.NumFaceProc(); ++iFace)
                faceSizes[size_t(iFace)] = Geom::Elem::Quadrature(view.GetFaceElement(iFace), intOrder).GetNumPoints();
            const auto prepareLayout = [](const std::vector<size_t> &sizes, const QuadratureLayout *shared, const char *name)
            {
                if (shared)
                    return *shared;
                QuadratureLayout result(R::Array<LocalIndex>(R::RowLayout::Dense(sizes.size() + 1, 1)));
                auto write = result.Write();
                const auto offsets = write.View();
                offsets(0, 0) = 0;
                for (size_t i = 0; i < sizes.size(); ++i)
                    offsets(i + 1, 0) = IndexBounds::Add<LocalIndex>(offsets(i, 0), sizes[i], "wall quadrature prefix");
                result.SetName(name, DNDS_ALLOCATION_SITE());
                return result;
            };
            data->cellLayout = prepareLayout(cellSizes, cellLayout, "CFV/wallDistance/cellOffsets");
            data->faceLayout = prepareLayout(faceSizes, faceLayout, "CFV/wallDistance/faceOffsets");
            const auto cellOffsetsRead = data->cellLayout.Read(), faceOffsetsRead = data->faceLayout.Read();
            const auto cellOffsets = cellOffsetsRead.View(), faceOffsets = faceOffsetsRead.View();
            DNDS_check_throw_info(cellOffsets.RowCount() == view.NumCellProc() + 1 && faceOffsets.RowCount() == view.NumFaceProc() + 1,
                                  "wall sampling prefix must cover the full local parent range");
            data->cells = R::Array<real>(R::RowLayout::Dense(cellOffsets(view.NumCellProc(), 0), 1));
            data->faces = R::Array<real>(R::RowLayout::Dense(faceOffsets(view.NumFaceProc(), 0), 1));
            data->mean = R::Array<real>(R::RowLayout::Dense(view.NumCellProc(), 1));
            data->cells.SetName("CFV/wallDistance/cellQuadrature", DNDS_ALLOCATION_SITE());
            data->faces.SetName("CFV/wallDistance/faceQuadrature", DNDS_ALLOCATION_SITE());
            data->mean.SetName("CFV/wallDistance/cellMean", DNDS_ALLOCATION_SITE());
            auto cellWrite = data->cells.Write(), faceWrite = data->faces.Write(), meanWrite = data->mean.Write();
            const SampledScalarRows<real> cells{cellWrite.View().data, cellOffsets.data, view.NumCellProc(), R::Device::Host()};
            const SampledScalarRows<real> faces{faceWrite.View().data, faceOffsets.data, view.NumFaceProc(), R::Device::Host()};
            const auto mean = meanWrite.View<R::FixedRows<1>>();
            std::vector<WallCellDistance> marked;
            const auto fill = [&](const auto &nodes, Geom::Elem::Element element, auto row, OptionalRef<real> center, OptionalRef<real> firstDistance, bool evaluate = true)
            {
                // At most one element's nodal scratch; reuse the shared reference
                // shape cache rather than caching shape matrices per mesh entity.
                std::array<real, Geom::Elem::CellNumNodeMax> distances{};
                for (index iNode = 0; iNode < index(nodes.size()); ++iNode)
                {
                    const real distance = view.NodeWallDist(nodes[iNode]).norm();
                    DNDS_check_throw_info(std::isfinite(distance), "nonfinite nodal wall distance");
                    distances[size_t(iNode)] = distance;
                }
                const auto sample = [&](int order, index iPoint)
                {
                    const auto &shape = Geom::Elem::GetCachedShapeAtQuadrature(element.type, order, iPoint);
                    real distance = 0;
                    for (index iNode = 0; iNode < index(nodes.size()); ++iNode)
                        distance += shape(0, iNode) * distances[size_t(iNode)];
                    DNDS_check_throw_info(std::isfinite(distance), "nonfinite sampled wall distance");
                    return distance;
                };
                // Order-one volume quadrature uses the same reference center as
                // FiniteVolumePlan::GetCellCent, including higher-order geometry.
                if (center)
                    *center = sample(1, 0);
                const bool uniformVolume = center && centerQuadratureSamples;
                if (firstDistance)
                {
                    const real rawDistance = method == FirstLayerWallDistance::HalfMaxNodal
                                                 ? .5 * *std::max_element(distances.begin(), distances.end())
                                                 : *center;
                    const real distance = std::max(minimumDistance, rawDistance);
                    *firstDistance = distance;
                    if (replaceSamples)
                    {
                        std::fill(row.begin(), row.end(), uniformVolume ? std::max(minimumDistance, *center) : distance);
                        return distance;
                    }
                }
                if (!evaluate)
                    return real(0);
                if (uniformVolume)
                {
                    const real distance = std::max(minimumDistance, *center);
                    std::fill(row.begin(), row.end(), distance);
                    return distance;
                }
                real sum = 0;
                for (index iPoint = 0; iPoint < index(row.size()); ++iPoint)
                {
                    const real distance = center && intOrder == 1 && iPoint == 0 ? *center : sample(intOrder, iPoint);
                    row[iPoint] = std::max(minimumDistance, distance);
                    sum += row[iPoint];
                }
                return std::max(minimumDistance, sum / real(row.size()));
            };
            for (index iCell = 0; iCell < view.NumCellProc(); ++iCell)
            {
                real center = 0, firstDistance = 0;
                const bool replace = firstLayerRead && selected(iCell, 0);
                mean(iCell, 0) = fill(view.CellNodes(iCell), view.GetCellElement(iCell), cells[iCell], std::ref(center), replace ? OptionalRef<real>(firstDistance) : OptionalRef<real>{}, !source || iCell >= view.NumCell());
                if (iCell < view.NumCell())
                {
                    data->localMinimumCellCenter = std::min(data->localMinimumCellCenter, center);
                    if (replace)
                    {
                        data->localMinimumFirstLayer = std::min(data->localMinimumFirstLayer, firstDistance);
                        if (retainFirstLayer)
                        {
                            DNDS_check_throw_info(firstDistance > 0, "resolved cell omega requires positive first-layer wall distance");
                            marked.push_back({IndexBounds::Cast<LocalIndex>(iCell, "CFV first wall-layer cell", data->mesh->mpi.rank), firstDistance});
                        }
                    }
                }
            }
            for (index iFace = 0; iFace < view.NumFaceProc(); ++iFace)
            {
                auto row = faces[iFace];
                if (centerQuadratureSamples)
                {
                    const auto parents = view.FaceCells(iFace);
                    const index left = parents[0], right = parents[1];
                    // CellFlux guarantees local parents on all flux faces. Extra
                    // outer ghost faces may have a parent beyond the cell halo.
                    if (left >= 0 && (right >= 0 || right == UnInitIndex))
                    {
                        // Migrated owned cell samples are copied after this local
                        // build. Reconstruct just the center inputs here so faces
                        // never observe their still-unfilled owned payload.
                        const auto center = [&](index cell)
                        {
                            if (!source || cell >= view.NumCell())
                                return cells(cell, 0);
                            real raw = 0, first = 0;
                            const bool replace = firstLayerRead && selected(cell, 0);
                            std::array<real, 1> scratch{};
                            fill(view.CellNodes(cell), view.GetCellElement(cell), SpanView<real>(scratch.data(), 1), std::ref(raw),
                                 replace ? OptionalRef<real>(first) : OptionalRef<real>{}, false);
                            return std::max(minimumDistance, raw);
                        };
                        const real leftCenter = center(left);
                        const real distance = right == UnInitIndex ? leftCenter : .5 * leftCenter + .5 * center(right);
                        std::fill(row.begin(), row.end(), distance);
                        continue;
                    }
                }
                fill(view.FaceNodes(iFace), view.GetFaceElement(iFace), row, {}, {});
            }
            if (retainFirstLayer)
            {
                data->firstLayerCells = R::Array<WallCellDistance>(R::RowLayout::Dense(index(marked.size()), 1));
                data->firstLayerCells->SetName("CFV/wallDistance/firstLayerCells", DNDS_ALLOCATION_SITE());
                auto write = data->firstLayerCells->Write();
                const auto rows = write.View<R::FixedRows<1>>();
                for (index i = 0; i < rows.RowCount(); ++i)
                    rows(i, 0) = marked[i];
            }
            return data;
        };
        std::shared_ptr<Detail::WallDistanceData> data;
        if (!transfer)
            data = build();
        else
            transfer->Cells().Context()->LocalStage([&]
                                                    { data = build(); });
        if (source)
        {
            DNDS_check_throw_info(transfer, "wall migration needs its parent transaction");
            const auto oldOffsets = source->CellOffsets().To(R::Device::Host());
            const auto read = oldOffsets.Read();
            std::vector<index> prefix(size_t(transfer->Cells().SourceRows()) + 1);
            for (index i = 0; i < index(prefix.size()); ++i)
                prefix[i] = read.View()(i, 0);
            const auto &route = transfer->CellChildren("FV/volumeQ" + std::to_string(intOrder), std::move(prefix));
            route.Copy(source->CellValues(), data->cells, 1);
            transfer->CopyCells(source->CellMeans(), data->mean, 1, "FV/wallDistance/cellMean");
            transfer->Record("FV/wallDistance/cellSamples", IndexBounds::Multiply<uint64_t>(route.DestinationOffsets().back(), sizeof(real), "wall sample bytes"), true);
        }
        return WallDistanceSamples(std::move(data));
    }
    const R::Array<WallCellDistance> &WallDistanceSamples::FirstLayerCells() const
    {
        _data->stamp.Validate();
        return _data->firstLayerCells.value();
    }
    real WallDistanceSamples::LocalMinimumCellCenterDistance() const
    {
        _data->stamp.Validate();
        return _data->localMinimumCellCenter;
    }
    real WallDistanceSamples::LocalMinimumFirstLayerDistance() const
    {
        _data->stamp.Validate();
        return _data->localMinimumFirstLayer;
    }
    const R::Array<real> &WallDistanceSamples::CellValues() const
    {
        _data->stamp.Validate();
        return _data->cells;
    }
    const R::Array<real> &WallDistanceSamples::FaceValues() const
    {
        _data->stamp.Validate();
        return _data->faces;
    }
    const R::Array<real> &WallDistanceSamples::CellMeans() const
    {
        _data->stamp.Validate();
        return _data->mean;
    }
    const R::Array<LocalIndex> &WallDistanceSamples::CellOffsets() const { return _data->cellLayout.Offsets(); }
    const R::Array<LocalIndex> &WallDistanceSamples::FaceOffsets() const { return _data->faceLayout.Offsets(); }
    WallDistanceRead::WallDistanceRead(std::shared_ptr<const Detail::WallDistanceData> data, R::ExecutionContext context)
        : _data(std::move(data)), _mesh(_data->mesh->AcquireRead(Requirements())),
          _cells(_data->cells.Read(context)), _faces(_data->faces.Read(context)), _mean(_data->mean.Read(context)),
          _cellOffsets(_data->cellLayout.Read(context)), _faceOffsets(_data->faceLayout.Read(context))
    {
        // Pin first, then check the cache stamp: mutation cannot race this check.
        _data->stamp.Validate();
    }
    WallDistanceView WallDistanceRead::HostView() const
    {
        DNDS_check_throw_info(_data->cells.GetDevice() == R::Device::Host(), "host wall-distance view requires host placement");
        return View();
    }
    WallDistanceView WallDistanceRead::View() const
    {
        const auto cells = _cells.View(), faces = _faces.View();
        const auto co = _cellOffsets.View(), fo = _faceOffsets.View();
        return {{cells.data, co.data, co.rows - 1, cells.device}, {faces.data, fo.data, fo.rows - 1, faces.device}, _mean.View<R::FixedRows<1>>()};
    }
    WallDistanceRead WallDistanceSamples::AcquireRead(R::ExecutionContext context) const { return WallDistanceRead(_data, context); }
    R::Device WallDistanceSamples::Device() const { return _data->cells.GetDevice(); }
    WallDistanceSamples WallDistanceSamples::Placed(R::Device device, R::ExecutionContext context,
                                                    const QuadratureLayout *cellLayout, const QuadratureLayout *faceLayout) const
    {
        const auto guard = _data->mesh->AcquireRead(Requirements());
        _data->stamp.Validate();
        if (device == Device())
            return *this;
        auto copy = std::make_shared<Detail::WallDistanceData>(*_data);
        copy->cells = _data->cells.To(device, context);
        copy->faces = _data->faces.To(device, context);
        copy->cellLayout = cellLayout ? *cellLayout : _data->cellLayout.To(device, context);
        copy->faceLayout = faceLayout ? *faceLayout : _data->faceLayout.To(device, context);
        if (_data->firstLayerCells)
            copy->firstLayerCells = _data->firstLayerCells->To(device, context);
        copy->mean = _data->mean.To(device, context);
        return WallDistanceSamples(std::move(copy));
    }
    int WallDistanceSamples::IntegrationOrder() const { return _data->intOrder; }
}
