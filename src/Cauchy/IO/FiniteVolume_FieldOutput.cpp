#include "Cauchy/Discretization/FiniteVolume.hpp"
#include "Cauchy/Discretization/FiniteVolumeWorkspaceInternal.hpp"
#include "Cauchy/IO/BoundaryOutputPlan.hpp"
#include "Cauchy/IO/OutputFields.hpp"
#include "DNDS/Runtime/Execution/CUDAExecution.hpp"
#include "DNDS/Runtime/Execution/EagerArray.hpp"
#include "DNDS/Runtime/Communication/RowTransfer.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"
#include "DNDS/Serializer/HDF5Compression.hpp"
#include <unordered_map>

namespace DNDS::Cauchy
{
    namespace R = Runtime;

    namespace
    {
        R::Array<BoundaryOutputRow> SampleRows(const std::vector<BoundaryOutputRow> &source, bool cartesian)
        {
            R::Array<BoundaryOutputRow> result(R::RowLayout::Dense(index(source.size()), 1));
            auto write = result.Write();
            const auto rows = write.View<R::FixedRows<1>>();
            for (index i = 0; i < index(source.size()); ++i)
            {
                rows(i, 0) = source[i];
                // Cartesian VR uses a constant normal without a face quadrature table.
                if (cartesian)
                    rows(i, 0).centerNormal = true;
            }
            return result;
        }
    }

    std::shared_ptr<const BoundaryOutputGeometry> FiniteVolume::PrepareBoundarySamples() const
    {
        Metrics().Validate();
        std::lock_guard<std::mutex> lock(_data->boundaryOutputMutex.mutex);
        auto &cache = _data->boundaryOutputGeometry;
        if (cache)
            return cache;
        auto plan = std::make_shared<BoundaryOutputGeometry>();
        plan->rows = SampleRows(_data->boundaryOutputRows, Metrics().IsCartesian());
        if (Device() != R::Device::Host())
        {
            plan->deviceRows.emplace(plan->rows.To(Device()));
            plan->deviceRows->SetName("Cauchy/statistics/boundaryRows", DNDS_ALLOCATION_SITE());
        }
        cache = std::move(plan);
        return cache;
    }

    std::shared_ptr<const BoundaryOutputGeometry> FiniteVolume::Data::PrepareBoundaryOutput() const
    {
        metrics.Validate();
        std::lock_guard<std::mutex> lock(boundaryOutputMutex.mutex);
        if (boundaryOutputGeometry && boundaryOutputGeometry->HasFileLayout())
            return boundaryOutputGeometry;
        const auto publish = [&](BoundaryOutputGeometry plan)
        {
            if (boundaryOutputGeometry)
                plan.deviceRows = boundaryOutputGeometry->deviceRows;
            boundaryOutputGeometry = std::make_shared<const BoundaryOutputGeometry>(std::move(plan));
            return boundaryOutputGeometry;
        };
        if (geometry.IsCartesian() || geometry.Activity())
        {
            std::vector<std::pair<int, std::string>> names;
            for (const auto zone : zoneIds)
            {
                const auto begin = names.size();
                for (const auto &[name, id] : settings.mesh.boundaryIds)
                    if (zone == id)
                        names.emplace_back(zone, name);
                if (names.size() == begin)
                    names.emplace_back(zone, "");
            }
            return publish(BoundaryOutputGeometry::FromActiveFaces(geometry, boundaryOutputRows, std::move(names)));
        }
        const auto &mesh = geometry.UnstructuredOwner();
        auto extracted = mesh->ExtractBoundary();
        const MPIInfo mpi(metrics.Communicator());
        R::Array<BoundaryOutputRow> rows;
        std::unordered_map<index, index> byFace;
        std::vector<R::RowRequest> requests;
        std::vector<int> zones;
        std::vector<int> used(zoneIds.size(), 0);
        bool remote = false;
        index globalFaces = 0;
        MPI::LocalStage(mpi, [&]
                        {
            const auto volumeState = mesh->CurrentNativeState();
            const auto identifiers = volumeState->ReadOriginalEntityIds(Geom::EntityKind::Bnd);
            DNDS_check_throw_info(identifiers, "volume mesh lacks persistent boundary IDs");
            auto native = volumeState->Snapshot(R::Device::Host()).AcquireRead();
            const auto source = native.HostView();
            const auto faceSpace = volumeState->Entities(Geom::EntityKind::Face);
            // Face, boundary record and FV parent ownership can all differ
            // after a recut. Only the parent cell owner has the flux row.
            // The current global face number identifies that row even when
            // its face is a ghost there. No global-size array is allocated.
            const auto faceNumbers = faceSpace.ReadNumbering();
            const auto parents = Geom::MeshAdjacencyRead::Current(*mesh, Geom::Adj::Bnd2Cell, mesh->CurrentNativeRequirements());
            globalFaces = faceSpace.NumGlobal();
            byFace.reserve(boundaryOutputRows.size());
            for (index row = 0; row < index(boundaryOutputRows.size()); ++row)
                DNDS_check_throw_info(byFace.emplace(faceNumbers.LocalToGlobal(boundaryOutputRows[row].face), row).second,
                                      "duplicate numerical boundary face");
            std::unordered_map<index, index> sourceRows;
            sourceRows.reserve(mesh->NumBnd());
            for (index iBnd = 0; iBnd < mesh->NumBnd(); ++iBnd)
                sourceRows.emplace(identifiers->View()(iBnd, 0), iBnd);
            const auto extractedState = extracted->CurrentNativeState();
            const auto &provenance = extractedState->Provenance();
            DNDS_check_throw_info(provenance, "boundary output requires extraction ancestry");
            const auto ancestry = provenance->sourceIds.at(Geom::EntityKind::Cell).Read();
            const auto ids = ancestry.View<R::FixedRows<1>>();
            requests.reserve(ids.RowCount());
            zones.reserve(ids.RowCount());
            for (index iRow = 0; iRow < ids.RowCount(); ++iRow)
            {
                const index sourceBnd = sourceRows.at(ids(iRow, 0));
                const auto faces = source.BoundaryFaces(sourceBnd);
                DNDS_check_throw_info(faces.size() == 1 && faces[0] >= 0 && faces[0] < faceSpace.NumLocal(),
                                      "boundary output requires the physical face in the mesh closure");
                const auto global = faceNumbers.LocalToGlobal(faces[0]);
                const int owner = parents.Target().Owner(parents.ReadEntry(sourceBnd, 0).global);
                const int zone = source.GetBndZone(sourceBnd);
                requests.push_back({owner, global, iRow});
                remote = remote || owner != mpi.rank;
                zones.push_back(zone);
                used.at(zoneSlots.at(zone)) = 1;
            } });
        const bool routeRequired = MPI::AllreduceValue<MPI::Reduction::Max>(int(remote), mpi.comm) != 0;
        std::optional<R::RowTransferPlan> route;
        if (routeRequired)
        {
            auto context = metrics.Communication();
            R::RowTransferPlan discovery(context, globalFaces, extracted->NumCell(), requests);
            std::vector<std::vector<index>> send;
            MPI::LocalStage(mpi, [&]
                            {
                send = discovery.SendRows();
                for (auto &peer : send)
                    for (auto &face : peer)
                    {
                        auto found = byFace.find(face);
                        DNDS_check_throw_info(found != byFace.end(), "missing numerical boundary face on the parent owner");
                        face = found->second;
                    } });
            route = R::RowTransferPlan::Known(context, index(boundaryOutputRows.size()), extracted->NumCell(),
                                              std::move(send), discovery.ReceiveRows());
        }
        R::Array<real> normals;
        std::vector<index> fileToFV;
        MPI::LocalStage(mpi, [&]
                        {
            const index count = index(boundaryOutputRows.size());
            DNDS_check_throw_info(route || count == extracted->NumCell(), "inconsistent local boundary counts");
            rows = boundaryOutputGeometry ? boundaryOutputGeometry->rows : SampleRows(boundaryOutputRows, false);
            normals = R::Array<real>(R::RowLayout::Dense(count, 3));
            auto writeNormals = normals.Write();
            const auto normalOutput = writeNormals.View<R::FixedRows<3>>();
            if (!route)
                fileToFV.resize(size_t(count));
            bool permuted = false;
            for (index iRow = 0; iRow < count; ++iRow)
            {
                const index sample = route ? iRow : byFace.at(requests[iRow].sourceRow);
                const auto &row = boundaryOutputRows.at(sample);
                DNDS_check_throw_info(row.cell < metrics.NumCell() && (route || row.zone == zones[iRow]),
                                      "boundary output ancestry and face routing disagree");
                if (!route)
                    fileToFV[iRow] = sample;
                permuted |= sample != iRow;
                for (int d = 0; d < 3; ++d)
                    normalOutput(iRow, d) = row.normal[d] * row.area;
            }
            if (!permuted)
                fileToFV.clear(); });
        MPI::AllreduceInPlace<MPI::Reduction::Max>(MPI::ContiguousView<int>{used.data(), used.size()}, mpi.comm);
        std::vector<std::pair<int, std::string>> names;
        for (index iZone = 0; iZone < index(used.size()); ++iZone)
            if (used[iZone])
            {
                const auto zone = zoneIds[iZone];
                const auto begin = names.size();
                for (const auto &[name, id] : settings.mesh.boundaryIds)
                    if (zone == id)
                        names.emplace_back(zone, name);
                if (names.size() == begin)
                    names.emplace_back(zone, "");
            }
        BoundaryOutputGeometry geometry;
        geometry.mesh = std::move(extracted);
        geometry.rows = std::move(rows);
        geometry.route = std::move(route);
        geometry.zones = std::make_shared<const std::vector<int>>(std::move(zones));
        geometry.names = std::make_shared<const std::vector<std::pair<int, std::string>>>(std::move(names));
        geometry.fileToFV = std::move(fileToFV);
        geometry.normals = geometry.InFileOrder(std::move(normals), metrics.Communication());
        return publish(std::move(geometry));
    }

    void FiniteVolume::WriteVisualization(const EquationDofs &state, const ReconstructionState &reconstruction, const Workspace &workspace,
                                          const std::string &prefix, real time, int hdfDeflateLevel,
                                          const std::optional<Physics::Chemistry::ChemicalWorkerPool> &workers) const
    {
        PrepareVisualization(state, reconstruction, workspace, time, hdfDeflateLevel, workers).Write(prefix, Metrics().Communication());
    }

    PreparedVisualization FiniteVolume::PrepareVisualization(const EquationDofs &state, const ReconstructionState &reconstruction,
                                                             const Workspace &workspace, real time, int hdfDeflateLevel,
                                                             const std::optional<Physics::Chemistry::ChemicalWorkerPool> &workers) const
    {
        R::EagerEngine engine;
        R::ExecutionStream stream;
        MPI::LocalStage(MPIInfo(Metrics().Communicator()), [&]
                        {
                            if (Device() == R::Device::Host())
                                stream = engine.CreateCPUStream();
#ifdef DNDS_USE_CUDA
                            else
                                stream = engine.CreateStream(std::make_shared<R::CUDALauncher>(Device().ordinal));
#else
                            else
                                DNDS_check_throw_info(false, "CUDA visualization is not compiled");
#endif
                        });
        OutputStaging staging;
        const MPIInfo mpi(Metrics().Communicator());
        PrepareBoundaryObservation();
        const bool capture = MPI::AllreduceValue<MPI::Reduction::Min>(int(HasVisualizationFlux(state, workspace, time, {})), mpi.comm);
        std::optional<PreparedVisualization> result;
        MPI::LocalStage(mpi, [&]
                        { result.emplace(PackLocalVisualization(state, reconstruction, workspace, time, hdfDeflateLevel, workers, engine, stream, staging, capture, {})); });
        return std::move(*result);
    }

    std::shared_ptr<const BoundaryOutputGeometry> FiniteVolume::PrepareBoundaryObservation() const
    {
        return _data->PrepareBoundaryOutput();
    }

    void FiniteVolume::CaptureHostFields(const EquationDofs &state, const Workspace &workspace, bool capture,
                                         const std::optional<Physics::Chemistry::ChemicalWorkerPool> &workers,
                                         R::EagerEngine &engine, const R::ExecutionStream &stream, OutputStaging &staging,
                                         R::Array<real> *hostFields, std::optional<R::Array<real>> &boundaryFluxes) const
    {
        const auto &equation = _data->equation;
        const auto &boundary = _data->boundaryOutputGeometry;
        std::optional<R::Array<BoundaryOutputRow>> rows;
        if (capture)
        {
            if (Device() == R::Device::Host())
                rows = boundary->rows;
            else if (boundary->deviceRows && boundary->deviceRows->GetDevice() == Device())
                rows = *boundary->deviceRows;
            else
                rows = boundary->rows.To(Device(), stream.Context());
        }
        std::optional<OutputFields> outputFields;
        if (hostFields)
            outputFields.emplace(OutputFields::Submit(engine, stream, Metrics(), state, equation, workers));
        if (rows)
        {
            R::Array<real> packed(R::RowLayout::Dense(rows->RowCount(), state.ComponentNumber() + 3), Device());
            packed.SetName("Cauchy/output/frozenBoundaryFlux", DNDS_ALLOCATION_SITE());
            // Planar Cartesian patches use their exact arithmetic normal
            // and area. Momentum flux already includes numerical weights;
            // no stored face quadrature table is required for projection.
            const auto quadrature = Metrics().IsCartesian()
                                        ? R::Array<real>(R::RowLayout::Dense(0, 0), Device())
                                        : Metrics().FaceQuadrature();
            R::SubmitArrays(engine, stream, [](R::ExecutionContext context, auto rows, auto flux, auto momentum, auto quadrature, auto output)
                            {
#ifdef DNDS_USE_CUDA
                    if (context.device.space == R::MemorySpace::CUDA)
                    {
                        BoundaryOutputDetail::GatherDeviceFaces(context, rows, flux, momentum, quadrature, output);
                        return;
                    }
#endif
                    for (index iRow = 0; iRow < rows.RowCount(); ++iRow)
                        BoundaryOutputDetail::GatherFace(rows(iRow, 0), flux, momentum, quadrature, output, iRow); }, R::ReadAs<R::FixedRows<1>>(*rows), R::ReadAs<R::TableRows>(workspace.faceFlux), R::ReadAs<R::FixedRows<3>>(workspace.boundaryMomentumFlux), R::ReadAs<R::TableRows>(quadrature), R::WriteAs<R::TableRows>(packed));
            boundaryFluxes.emplace(std::move(packed));
        }
        // Retire the producer prefix before immediate D2H reads. Both
        // volume and face staging use this same compute stream.
        stream.Record().WaitHost();
        if (outputFields)
            *hostFields = outputFields->CopyToHost(stream.Context(), staging);
        if (boundaryFluxes)
            *boundaryFluxes = staging.HostValues(*boundaryFluxes, stream.Context(), "boundaryFlux");
    }

    bool FiniteVolume::HasVisualizationFlux(const EquationDofs &state, const Workspace &workspace, real time,
                                            const std::optional<BoundaryFluxOrigin> &origin) const
    {
        const auto observed = LastBoundaryFluxTime(workspace);
        return observed && (origin ? origin->evaluationTime == *observed : workspace.rhsState->Current(state, workspace.incoming, time));
    }

    PreparedVisualization FiniteVolume::PackLocalVisualization(const EquationDofs &state, const ReconstructionState &reconstruction,
                                                               const Workspace &workspace, real time, int hdfDeflateLevel,
                                                               const std::optional<Physics::Chemistry::ChemicalWorkerPool> &workers,
                                                               R::EagerEngine &engine, const R::ExecutionStream &stream, OutputStaging &staging,
                                                               bool capture, std::optional<BoundaryFluxOrigin> origin) const
    {
        const auto &equation = _data->equation;
        auto boundary = _data->boundaryOutputGeometry;
        DNDS_check_throw_info(boundary && boundary->HasFileLayout(), "visualization requires prepared boundary geometry");
        std::vector<std::string> names, fluxNames;
        std::optional<R::Array<real>> boundaryFluxes;
        R::Array<real> hostFields;
        ValidateWorkspace(state, workspace);
        DNDS_check_throw_info(reconstruction.owner == _data, "foreign output reconstruction state");
        DNDS_check_throw_info(hdfDeflateLevel >= 0 && hdfDeflateLevel <= 9, "VTKHDF compression level must be in [0,9]");
        for (const auto &block : state.Schema().blocks)
            for (const auto &component : block.components)
            {
                names.push_back(component.name);
                if (capture)
                    fluxNames.push_back("flux_" + component.name + "_facial");
            }
        if (!equation.IsACM())
            for (const auto *name : {"p", "T", "u", "v", "w", "Mach"})
                names.push_back(name);
        if (equation.HasMixture())
            for (const auto &name : equation.Mixture().SpeciesNames())
                names.push_back("Y:" + name);
        auto sorted = names;
        std::sort(sorted.begin(), sorted.end());
        DNDS_check_throw_info(std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end(), "ambiguous equation output field names");

        CaptureHostFields(state, workspace, capture, workers, engine, stream, staging, &hostFields, boundaryFluxes);
        // Programmatic writes can request compression independently of the output configuration.
        auto chunkRows = _data->settings.visualizationChunkSize;
        const bool bitshuffleLZ4 = _data->settings.visualizationBitshuffleLZ4;
        const auto &compression = _data->settings.visualizationCompression;
        const int compressionLevel = _data->settings.visualizationCompressionLevel;
        if (chunkRows == 0 && (hdfDeflateLevel > 0 || bitshuffleLZ4 || (compression != "none" && compression != "auto")))
            chunkRows = Serializer::HDF5Compression::defaultChunkSize;
        return PreparedVisualization(_data->geometry, std::move(hostFields), std::move(names), std::move(boundary),
                                     std::move(boundaryFluxes), std::move(fluxNames), time, hdfDeflateLevel, _data->settings.visualizationSharedMesh,
                                     chunkRows, bitshuffleLZ4, compression, compressionLevel, _data->settings.visualizationIncludeHoles, origin);
    }
}
