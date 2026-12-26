#include "MaterialSizing.hpp"
#include "Geom/Setup/EntityHaloBatch.hpp"
#include "Geom/Setup/MeshGroup.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"
#include "Geom/Quadratures/Quadrature.hpp"
#include "Geom/Unstructured/UnstructuredMeshHelpers.hpp"
#include <numeric>
#include <cstdio>

namespace DNDS::Geom::Cartesian
{
    namespace
    {
        real Length(Elem::Element element, const tSmallCoords &xyz, const std::string &metric)
        {
            if (metric == "diameter")
                return ElementsGeometry::P1GeometryView(element.type, xyz.data(), xyz.cols()).Diameter().upper;
            if (metric == "minimumChord")
            {
                real shortest = std::numeric_limits<real>::infinity();
                for (int i = 0; i < xyz.cols(); ++i)
                    for (int j = 0; j < i; ++j)
                        shortest = std::min(shortest, (xyz.col(i) - xyz.col(j)).squaredNorm());
                return std::sqrt(shortest);
            }
            if (metric == "maximumEdge")
            {
                std::array<int, 8> vertices;
                std::iota(vertices.begin(), vertices.end(), 0);
                const bool planar = element.GetDim() == 2;
                real longest = 0;
                for (int edge = 0; edge < (planar ? element.GetNumFaces() : element.GetNumEdges()); ++edge)
                {
                    std::array<int, 2> ends{};
                    if (planar)
                        element.ExtractFaceNodes(edge, vertices, ends);
                    else
                        element.ExtractEdgeNodes(edge, vertices, ends);
                    longest = std::max(longest, (xyz.col(ends[0]) - xyz.col(ends[1])).squaredNorm());
                }
                return std::sqrt(longest);
            }
            // Integrate the P1 element map. Face diagonals are irrelevant,
            // including for warped tensor-product and prismatic elements.
            constexpr int order = 4;
            const Elem::Quadrature rule(element, order);
            real volume = 0;
            for (int q = 0; q < rule.GetNumPoints(); ++q)
            {
                const auto &shape = Elem::GetCachedShapeAtQuadrature(element.type, order, q);
                const auto det = Elem::CellJacobianDet(element.GetDim(), xyz, shape);
                DNDS_check_throw_info(std::isfinite(det) && det > 0, "nonpositive material cell Jacobian");
                volume += det * rule.GetWeight(q);
            }
            return element.GetDim() == 2 ? std::sqrt(volume) : std::cbrt(volume);
        }

        void Mix(uint64_t &hash, uint64_t value)
        {
            hash = (hash ^ value) * 1099511628211ULL;
        }
    }

    namespace
    {
        struct Metric : Setup::MeshMember
        {
            const MaterialSizeInput &source;
            EntitySpace cells;
            Runtime::Array<real> current;
            std::vector<std::vector<index>> neighbors;
            index ownedStart = 0, ghostStart = 0;

            explicit Metric(const MaterialSizeInput &input)
                : MeshMember(input.mesh.getMPI()), source(input), cells(input.mesh.Entities(EntityKind::Cell)) {}

            DNDS_LOCAL_OPERATOR std::string Describe() const
            {
                DNDS_check_throw_info(source.passes >= 0, "negative material smoothing count");
                return source.metric + "/" + std::to_string(source.passes) + "/" + std::to_string(bool(source.supplied));
            }

            DNDS_LOCAL_OPERATOR void Initialize()
            {
                auto &mesh = source.mesh;
                const auto &metric = source.metric;
                const int passes = source.passes;
                const auto *supplied = source.supplied;
                const auto count = cells.NumOwned();
                DNDS_check_throw_info(passes >= 0 && (metric == "volume" || metric == "maximumEdge" ||
                                                      metric == "diameter" || metric == "minimumChord"),
                                      "invalid material metric or smoothing passes");
                const auto original = supplied ? std::make_optional(supplied->Read(cells)) : std::nullopt;
                const auto scope = mesh.AcquireRead(passes ? MeshReadRequirements::CellFlux() : MeshReadRequirements::Primary());
                const auto view = scope.HostView();
                current = Runtime::Array<real>(Runtime::RowLayout::Dense(size_t(count), 1));
                auto out = current.Write();
                if (passes)
                    neighbors.resize(count);
                tSmallCoords xyz;
                for (index i = 0; i < count; ++i)
                {
                    auto element = view.GetCellElement(i);
                    DNDS_check_throw_info(element.GetOrder() == 1 && element.GetDim() == view.Dimension() &&
                                              (view.Dimension() == 2 || view.Dimension() == 3),
                                          "sizing requires P1 volume cells");
                    view.GetCoordsOnCell(i, xyz);
                    DNDS_check_throw_info(xyz.allFinite(), "nonfinite material coordinates");
                    if (original)
                        DNDS_check_throw_info(original->BorrowRow(i).size() == 1, "material size must be scalar");
                    if (original || metric != "volume")
                        (void)Length(element, xyz, "volume"); // Reject degenerate maps for every metric.
                    const real h = original ? original->BorrowRow(i)[0] : Length(element, xyz, metric);
                    DNDS_check_throw_info(h > 0 && std::isfinite(h), "nonpositive or nonfinite material length");
                    out.View()(i, 0) = h;
                    if (!passes)
                        continue;
                    auto &rows = neighbors[i];
                    rows.push_back(i);
                    auto faces = view.CellFaces(i);
                    for (rowsize j = 0; j < rowsize(faces.size()); ++j)
                    {
                        const auto other = view.CellFaceOther(i, faces[j], j);
                        if (other == UnInitIndex)
                            continue;
                        DNDS_check_throw_info(other >= 0 && other < view.NumCellProc(), "missing physical size neighbor");
                        rows.push_back(other);
                    }
                    std::sort(rows.begin(), rows.end(), [&](index a, index b)
                              { return mesh.OriginalEntityId(EntityKind::Cell, a) < mesh.OriginalEntityId(EntityKind::Cell, b); });
                    rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
                }
            }

            DNDS_LOCAL_OPERATOR void Pack(Runtime::Array<real> &owned) const
            {
                if (!cells.NumOwned())
                    return;
                const auto input = current.Read();
                auto output = owned.Write();
                std::copy_n(input.BorrowData(0), cells.NumOwned(), output.BorrowData(ownedStart));
            }

            DNDS_LOCAL_OPERATOR void Smooth(const Runtime::Array<real> &owned, const Runtime::Array<real> &ghosts)
            {
                // Read the complete previous iterate, including local
                // neighbors. Writing current cannot affect another row.
                const auto previous = owned.Read(), halo = ghosts.Read();
                const auto count = cells.NumOwned();
                auto next = current.Write();
                for (index i = 0; i < count; ++i)
                {
                    long double sum = 0;
                    for (index j : neighbors[i])
                        sum += j < count ? previous.View()(ownedStart + j, 0) : halo.View()(ghostStart + (j - count), 0);
                    next.View()(i, 0) = std::min(previous.View()(ownedStart + i, 0), real(sum / neighbors[i].size()));
                }
            }
        };
    }

    std::vector<ssp<EntityField<real>>> PrepareMaterialSizes(
        const ssp<Runtime::CommunicationContext> &control, const std::vector<std::optional<MaterialSizeInput>> &inputs)
    {
        DNDS_check_throw_info(control, "material sizing requires a control communicator");
        const MPIInfo mpi(control->Communicator());
        Setup::MeshGroup<Metric> batch(mpi, control, inputs);
        const auto passes = batch.Maxima([](Metric &mesh)
                                         {
            mesh.Initialize();
            return mesh.source.passes; });
        // Pass counts are agreed within each membership. Recompile a route
        // only when a source leaves the schedule, even on a control-only rank.
        const int maximum = passes.empty() ? 0 : *std::max_element(passes.begin(), passes.end());
        for (int begin = 0; begin < maximum;)
        {
            int end = maximum;
            for (int count : passes)
                if (count > begin)
                    end = std::min(count, end);
            std::vector<std::reference_wrapper<Metric>> active;
            std::vector<Setup::EntityHaloBatch::Space> spaces;
            index ownedRows = 0, ghostRows = 0;
            MPI::LocalStage(mpi, [&]
                            {
                spaces.resize(inputs.size());
                for (Metric &mesh : batch.members)
                    if (mesh.source.passes > begin)
                    {
                        spaces[mesh.slot] = {std::cref(mesh.cells), mesh.mpi.comm};
                        mesh.ownedStart = ownedRows;
                        mesh.ghostStart = ghostRows;
                        ownedRows = CheckedSize::Add(ownedRows, mesh.cells.NumOwned());
                        ghostRows = CheckedSize::Add(ghostRows, mesh.cells.NumGhost());
                        active.push_back(mesh);
                    } });
            auto route = Setup::EntityHaloBatch::Compile(control, spaces);
            Runtime::Array<real> packed, halo;
            MPI::LocalStage(mpi, [&]
                            {
                DNDS_check_throw_info(ownedRows == route.SourceRows() && ghostRows == route.DestinationRows(),
                                      "material halo extent differs from route");
                packed = Runtime::Array<real>(Runtime::RowLayout::Dense(ownedRows, 1));
                halo = Runtime::Array<real>(Runtime::RowLayout::Dense(ghostRows, 1)); });
            const Runtime::PayloadPlan payload(route, packed.Layout(), halo.Layout(), Runtime::ElementSchema::For<real>());
            auto binding = payload.Bind(packed, halo);
            for (int pass = begin; pass < end; ++pass)
            {
                MPI::LocalStage(mpi, [&]
                                { for (Metric &mesh : active) mesh.Pack(packed); });
                auto pending = binding.Begin();
                pending.Wait();
                MPI::LocalStage(mpi, [&]
                                { for (Metric &mesh : active) mesh.Smooth(packed, halo); });
            }
            begin = end;
        }
        std::vector<ssp<EntityField<real>>> result;
        MPI::LocalStage(mpi, [&]
                        {
            result.resize(inputs.size());
            for (Metric &mesh : batch.members)
                result[mesh.slot] = std::make_shared<EntityField<real>>(mesh.cells, std::move(mesh.current)); });
        return result;
    }

    ssp<EntityField<real>> PrepareMaterialSize(UnstructuredMesh &mesh, const std::string &metric,
                                               int passes, const EntityField<real> *supplied)
    {
        auto channel = Runtime::CommunicationContext::Duplicate(mesh.getMPI().comm);
        auto result = PrepareMaterialSizes(channel, {MaterialSizeInput{mesh, metric, passes, supplied}});
        return std::move(result.front());
    }

    void ConfigureConstruction(SizeUpdateSettings &target, const CartesianInput::CartesianMeshSettings &input)
    {
        using Mode = DyadicTree::ConstructionMode;
        const auto &policy = input.construction;
        if (policy.redistribution == "always")
            target.construction.mode = Mode::Always;
        else if (policy.redistribution == "never")
            target.construction.mode = Mode::Never;
        else
            target.construction.mode = Mode::Adaptive;
        target.construction.imbalanceTolerance = policy.imbalanceTolerance;
        target.construction.maximumLocalLeaves = policy.maximumLocalLeaves;
        target.sizingRoute = input.sizingRoute == "source" ? SizingRoute::Source : SizingRoute::BackgroundOwner;
    }

    void ReportConstruction(const char *phase, const CartesianInput::CartesianMeshSettings &input,
                            const SizeUpdateCounters &counters, int rank)
    {
        if (rank)
            return;
        const auto &policy = input.construction;
        std::fprintf(stderr, "CartesianConstruction phase=%s route=%s mode=%s tolerance=%.17g rounds=%zu\n",
                     phase, input.sizingRoute.c_str(), policy.redistribution.c_str(), policy.imbalanceTolerance, counters.constructionRounds.size());
        for (const auto &r : counters.constructionRounds)
            std::fprintf(stderr, "CartesianSplit owners=%d input=%llu splits=%llu total=%llu predicted=%llu ceiling=%llu "
                                 "peakOverMean=%.9g peakOverCeiling=%.9g precut=%d cut=%d final=%llu\n",
                         r.owners, static_cast<unsigned long long>(r.input), static_cast<unsigned long long>(r.splits),
                         static_cast<unsigned long long>(r.total), static_cast<unsigned long long>(r.peak),
                         static_cast<unsigned long long>(r.ceiling), r.PeakOverMean(), r.PeakOverCeiling(), int(r.precut), int(r.cut),
                         static_cast<unsigned long long>(r.postPeak));
    }

    PreparedMeshSizing::PreparedMeshSizing(int dim, const CartesianInput::CartesianMeshSettings &settings,
                                           const ssp<Runtime::CommunicationContext> &context)
    {
        const MPIInfo mpi(context->Communicator());
        nlohmann::json revisions = nlohmann::json::array();
        for (const auto &source : settings.meshSizeSources)
        {
            auto &entry = _entries.emplace_back();
            entry.settings = source;
            const auto &file = source.file;
            const std::string extension = ".dnds.h5";
            const bool archive = file.size() >= extension.size() && file.compare(file.size() - extension.size(), extension.size(), extension) == 0;
            auto mapper = [&](const std::string &name)
            {
                if (source.boundaryIds.empty())
                    return 2;
                auto it = source.boundaryIds.find(name);
                DNDS_check_throw_info(it != source.boundaryIds.end(), "unknown passive mesh boundary " + name);
                return it->second;
            };
            auto primary = archive ? ReadNativeMeshFromArchiveOwned(mpi, Serializer::SerializerFactory("H5"), file.substr(0, file.size() - extension.size()),
                                                                    source.repartition, {}, 1, true, true)
                                   : ReadAndDeriveNativeMeshFromCGNSOwned(mpi, dim, file, {}, mapper, {}, 0, 0, 0, {}, context);
            entry.mesh = UnstructuredMesh::FromNative(mpi, source.averageMinPasses ? PrepareNativeMeshForSolverOwned(std::move(primary), mpi, {}) : AssembleNativeMesh(mpi, std::move(primary), 1));
            entry.state = entry.mesh->CurrentNativeState();
        }
        std::vector<std::optional<MaterialSizeInput>> requests;
        std::vector<real> radii;
        std::vector<uint64_t> hashes;
        MPI::LocalStage(mpi, [&]
                        {
            requests.resize(_entries.size());
            radii.resize(_entries.size());
            hashes.resize(_entries.size());
            for (size_t i = 0; i < _entries.size(); ++i)
            {
                auto &entry = _entries[i];
                requests[i].emplace(MaterialSizeInput{*entry.mesh, entry.settings.metric, entry.settings.averageMinPasses});
            } });
        auto prepared = PrepareMaterialSizes(context, requests);
        MPI::LocalStage(mpi, [&]
                        {
            for (size_t iSource = 0; iSource < _entries.size(); ++iSource)
            {
                auto &entry = _entries[iSource];
                auto &mesh = *entry.mesh;
                const auto cells = mesh.Entities(EntityKind::Cell);
                auto &revision = hashes[iSource];
                entry.sizes = std::move(prepared[iSource]);
                const auto scope=mesh.AcquireRead(MeshReadRequirements::Primary());
                const auto view=scope.HostView();
                DNDS_check_throw_info(view.Dimension()==dim,"wrong passive source dimension");
                auto field=entry.sizes->Read(cells);
                tSmallCoords xyz;
                for(index i=0;i<cells.NumOwned();++i)
                {
                    view.GetCoordsOnCell(i,xyz);
                    uint64_t hash=14695981039346656037ULL;
                    Mix(hash,mesh.OriginalEntityId(EntityKind::Cell,i));
                    Mix(hash,uint64_t(view.GetCellElement(i).type));
                    Mix(hash,SizeDetail::Bits(field.BorrowRow(i)[0]));
                    for(index j=0;j<xyz.cols();++j)
                    {
                        // A conservative outward radius is needed for an entire
                        // rigid source, even when its wall has a smaller sweep.
                        real norm=0;
                        for(int axis=0;axis<3;++axis)
                            norm=std::nextafter(std::hypot(norm,xyz(axis,j)),std::numeric_limits<real>::infinity());
                        radii[iSource]=std::max(radii[iSource],norm);
                        Mix(hash,mesh.OriginalEntityId(EntityKind::Node,view.CellNodes(i)[j]));
                        for(int k=0;k<3;++k)Mix(hash,SizeDetail::Bits(xyz(k,j)));
                    }
                    revision+=hash;
                }
            } });
        if (!_entries.empty())
        {
            MPI::AllreduceInPlace<MPI::Reduction::Max>(MPI::ContiguousView<real>{radii.data(), radii.size()}, mpi.comm);
            MPI::AllreduceInPlace<MPI::Reduction::Sum>(MPI::ContiguousView<uint64_t>{hashes.data(), hashes.size()}, mpi.comm);
        }
        for (size_t i = 0; i < _entries.size(); ++i)
        {
            auto &entry = _entries[i];
            entry.radius = radii[i];
            const auto &source = entry.settings;
            const auto revision = hashes[i];
            revisions.push_back({{"revision", revision}, {"metric", source.metric}, {"passes", source.averageMinPasses}, {"multiplier", source.multiplier}, {"padding", source.padding}, {"motion", source.motion}});
        }
        _revision = revisions.dump();
    }

    std::vector<SizeContribution> PreparedMeshSizing::Contributions(const SourceMotion &motion) const
    {
        if (_entries.empty())
            return {};
        std::vector<SizeContribution> result;
        _entries.front().mesh->Entities(EntityKind::Cell).LocalStage([&]
                                                                     { result = LocalContributions(motion); });
        return result;
    }

    DNDS_LOCAL_OPERATOR std::vector<SizeContribution> PreparedMeshSizing::LocalContributions(const SourceMotion &motion) const
    {
        std::vector<SizeContribution> result;
        for (size_t i = 0; i < _entries.size(); ++i)
        {
            const auto &entry = _entries[i];
            const auto &settings = entry.settings;
            SourcePose binding;
            DNDS_check_throw_info(entry.mesh->CurrentNativeState() == entry.state, "stale passive material mesh");
            if (!settings.motion.empty())
            {
                DNDS_check_throw_info(bool(motion), "motion binding unavailable for " + settings.motion);
                binding = motion(settings.motion, entry.radius);
                DNDS_check_throw_info(std::isfinite(binding.travel) && binding.travel >= 0, "invalid passive support travel");
            }
            const auto begin = result.size();
            AppendLocalSizeContributions(result, *entry.mesh, {binding.pose, settings.multiplier, ElementsGeometry::NonnegativeSumUpper(settings.padding, binding.travel), entry.sizes.get()});
            for (auto j = begin; j < result.size(); ++j)
                result[j].source = int(i);
        }
        return result;
    }
}
