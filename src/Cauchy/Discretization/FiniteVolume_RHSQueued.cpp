#include "Cauchy/Implicit/IterationChecks.hpp"
#include "Cauchy/Discretization/FiniteVolumeWorkspaceInternal.hpp"
#include "Cauchy/Discretization/ViscousReconstruction.hpp"
#include "DNDS/Diagnostics/Timeline.hpp"
#include "Cauchy/Discretization/CUDA/FiniteVolumeRHSKernels.hpp"
#include "Cauchy/Discretization/CUDA/FiniteVolumeStateKernels.hpp"
#include "Cauchy/Core/NumericalFailure.hpp"
#include "Cauchy/Config/CUDARHSKernelSelector.hpp"
#include "DNDS/Runtime/Execution/EagerArray.hpp"
#include "DNDS/Runtime/Execution/EagerCopy.hpp"
#include "DNDS/Core/OMP.hpp"
#include "DNDS/Algebra/ArrayInputCache.hpp"
#ifdef DNDS_USE_CUDA
#    include "Cauchy/Discretization/CUDA/ExperimentalWallModel.hpp"
#    include <cstdlib>
#    include <fstream>
#    include <set>
#endif

namespace DNDS::Cauchy
{
#ifdef DNDS_USE_CUDA
    /// Long-lived immutable descriptors and scratch for one FV workspace.
    /// The mesh-generation scopes deliberately prevent geometry edits while
    /// this workspace is usable. A new geometry requires rebuilding the plan.
    struct FiniteVolume::Workspace::DeviceFluxData
    {
        std::shared_ptr<const Data> owner;
        CFV::FiniteVolumeRead metric;
        FiniteVolumeStencilStorage::ReadAccess stencil;
        std::optional<R::ReadAccess> conditions;
        std::optional<CFV::ReconstructionResidentRead> basis;
        std::optional<WallDistanceRead> walls;
        std::optional<CUDA::RHSGeometryPublication> geometry;
        R::MetadataBuffer<CUDA::RHSKernelParameters> parameters;
        std::optional<R::ReadAccess> parameterRead;
        R::Array<NumericalStatus> faceStatus, cellStatus, partial, result;
        // Allocated only on the first standalone replay, then reused under the workspace session.
        std::array<std::optional<R::Array<NumericalStatus>>, 2> preparedStatusHost;
        R::Array<index> fallbackCounts;
        R::Array<LocalIndex> emptySelection;
        int submittedRegions = 0;
        bool pending = false;
        std::array<std::optional<Algebra::ArrayInputCache>, 6> inputCaches;
        CUDA::RHSKernelControls controls;
        std::array<std::optional<CUDA::RHSFacePackages>, 3> packages;
        R::Array<CUDA::WallRayFace> wallRays;
        R::Array<CUDA::WallRayPoint> wallRayPoints;
        R::Array<std::int32_t> wallRayGuards;
        int wallRayCompactWindow = 0;
        std::optional<WallModel::WallTables> wallExchange;
        R::Array<real> wallSend, wallReceive;
        std::optional<R::TransferBinding> wallBinding;
        WallModel::MixedControls mixedWallControls;

        void CheckWallModelGeometry() const
        {
            DNDS_check_throw_info(controls.components == 5 && controls.dimension == 3 && controls.direct &&
                                      controls.viscous && !controls.mechanical &&
                                      controls.fluxPolicy.isothermalWallInviscidMirror && !controls.fluxPolicy.noRsOnWall &&
                                      !owner->settings.execution.overlap && !owner->motion.At(0).moving,
                                  "WM1 requires stationary 3-D direct CUDA Navier–Stokes with mirrored isothermal walls and overlap disabled");
        }

        void PrepareWallExchange(const char *path, R::ExecutionContext context)
        {
            CheckWallModelGeometry();
            const auto mpi = owner->mesh->getMPI();
            const auto original = owner->mesh->CurrentNativeState()->ReadOriginalEntityIds(Geom::EntityKind::Cell);
            const auto ids = original->View();
            std::set<std::pair<std::int32_t, std::int32_t>> keys;
            const auto validate = [&](WallModel::RayRow ray, WallModel::WallReference ref)
            {
                const auto &bc = owner->boundary.At(ray.zone);
                DNDS_check_throw_info(bc.kind == BoundaryKind::NoSlipWall && bc.isothermal && bc.velocity == Vector3{} &&
                                          std::abs(bc.temperature - ref.temperature) < 1e-8 && keys.emplace(ray.parent, ray.zone).second,
                                      "invalid or duplicate WM1 partition wall row");
            };
            wallExchange.emplace(WallModel::WallTables::Read(path, mpi, owner->metrics.Communication(), owner->metrics.NumCell(),
                                                            [&](index i) { return ids(i, 0); }, validate, context));
            auto &data = *wallExchange;
            if (WallModel::IsMixedWall(data.mode))
            {
                DNDS_check_throw_info(controls.linear && !controls.primitiveGradient,
                                      "mixed wall columns require the direct conservative P1 gradient");
                const auto positiveOption = [](const char *name, real fallback)
                {
                    const auto *value = std::getenv(name);
                    if (!value)
                        return fallback;
                    char *end = nullptr;
                    const auto result = std::strtod(value, &end);
                    DNDS_check_throw_info(end != value && !*end && std::isfinite(result) && result > 0, name);
                    return result;
                };
                mixedWallControls.referenceLength = positiveOption("DNDS_EXPERIMENTAL_WM1_LENGTH", mixedWallControls.referenceLength);
                mixedWallControls.heatFloor = positiveOption("DNDS_EXPERIMENTAL_WM1_HEAT_FLOOR", mixedWallControls.heatFloor);
                const auto weightOverride = [](const char *name)
                {
                    const auto *text = std::getenv(name);
                    if (!text)
                        return -1.;
                    char *end = nullptr;
                    const auto weight = std::strtod(text, &end);
                    DNDS_check_throw_info(end != text && !*end && std::isfinite(weight) && weight >= 0 && weight <= 1, name);
                    return weight;
                };
                mixedWallControls.etaOverride = weightOverride("DNDS_EXPERIMENTAL_WM1_ETA");
                mixedWallControls.lambdaOverride = weightOverride("DNDS_EXPERIMENTAL_WM1_LAMBDA");
                std::cout << "WM1 mixed controls: etaOverride=" << mixedWallControls.etaOverride
                          << " lambdaOverride=" << mixedWallControls.lambdaOverride
                          << " pureEquilibrium=" << mixedWallControls.PureEquilibrium() << std::endl;
            }
            wallSend = R::Array<real>(R::RowLayout::Dense(data.route->SourceRows(), data.Width()), context.device);
            wallReceive = R::Array<real>(R::RowLayout::Dense(data.route->DestinationRows(), data.Width()), context.device);
            if (mpi.size > 1)
            {
                const R::PayloadPlan payload(*data.route, wallSend.Layout(), wallReceive.Layout(), R::ElementSchema::Arithmetic<real>());
                wallBinding.emplace(payload.Bind(wallSend, wallReceive, R::TransferTransport::DevicePacked,
                                                  owner->HaloTransferOptions("wm1-ray-payload")));
            }
            std::cout << "WM1 sparse rank " << mpi.rank << " mode " << int(data.mode) << " local wall rays " << data.local.RowCount()
                      << " selected wall rays " << data.exchanged.RowCount() << " send rows " << wallSend.RowCount()
                      << " receive rows " << wallReceive.RowCount() << " pressure ranges " << data.ranges.RowCount()
                      << " pressure cells " << data.guards.RowCount() << std::endl;
        }

        void PrepareWallRays(const char *path, R::ExecutionContext context)
        {
            CheckWallModelGeometry();
            DNDS_check_throw_info(owner->mesh->getMPI().size == 1, "unpartitioned WM1 archive requires one rank");
            std::ifstream source(path, std::ios::binary);
            std::array<char, 8> tag{};
            std::array<std::int64_t, 3> size{};
            source.read(tag.data(), tag.size());
            source.read(reinterpret_cast<char *>(size.data()), sizeof(size));
            const std::string format(tag.data(), tag.size());
            const bool candidateOnly = format == "DNDSWM03";
            const bool compact = format == "DNDSWM02" || candidateOnly;
            std::int64_t guardCount = 0;
            std::int64_t window = 0;
            if (compact)
                source.read(reinterpret_cast<char *>(&guardCount), sizeof(guardCount));
            if (candidateOnly)
                source.read(reinterpret_cast<char *>(&window), sizeof(window));
            constexpr auto maxRows = std::numeric_limits<std::int32_t>::max();
            DNDS_check_throw_info(source && (format == "DNDSWM01" || compact) &&
                                      size[0] == owner->metrics.NumCell() && size[1] > 0 && size[2] > 0 &&
                                      size[0] <= maxRows && size[1] <= size[0] && size[2] <= maxRows &&
                                      guardCount >= 0 && guardCount <= maxRows &&
                                      (!candidateOnly || window == 2 || window == 3),
                                  "invalid experimental wall ray archive header");
            std::vector<std::int64_t> ids(size[0]);
            source.read(reinterpret_cast<char *>(ids.data()), ids.size() * sizeof(ids[0]));
            const auto original = owner->mesh->CurrentNativeState()->ReadOriginalEntityIds(Geom::EntityKind::Cell);
            const auto originalIds = original->View();
            DNDS_check_throw_info(source && originalIds.RowCount() == size[0] && originalIds.stride == 1 &&
                                      std::equal(ids.begin(), ids.end(), originalIds.data),
                                  "wall ray archive cell ID order differs from the prepared mesh");
            R::Array<CUDA::WallRayFace> hostFaces(R::RowLayout::Dense(size[1], 1));
            R::Array<CUDA::WallRayPoint> hostPoints(R::RowLayout::Dense(size[2], 1));
            R::Array<std::int32_t> hostGuards(R::RowLayout::Dense(guardCount, 1));
            {
                auto faceWrite = hostFaces.Write();
                auto pointWrite = hostPoints.Write();
                auto guardWrite = hostGuards.Write();
                auto faces = faceWrite.View();
                auto points = pointWrite.View();
                auto guards = guardWrite.View();
                source.read(reinterpret_cast<char *>(faces.data), size[1] * sizeof(CUDA::WallRayFace));
                if (compact)
                {
                    source.read(reinterpret_cast<char *>(points.data), size[2] * sizeof(CUDA::WallRayPoint));
                    if (guardCount)
                        source.read(reinterpret_cast<char *>(guards.data), guardCount * sizeof(std::int32_t));
                }
                else
                {
                    struct LegacyPoint
                    {
                        std::int64_t cell;
                        double height;
                    };
                    static_assert(sizeof(LegacyPoint) == 16);
                    std::vector<LegacyPoint> legacy(size[2]);
                    source.read(reinterpret_cast<char *>(legacy.data()), legacy.size() * sizeof(LegacyPoint));
                    DNDS_check_throw_info(source, "incomplete legacy wall ray archive");
                    for (index i = 0; i < size[2]; ++i)
                    {
                        DNDS_check_throw_info(legacy[i].cell >= 0 && legacy[i].cell < size[0], "invalid legacy wall ray cell");
                        points(i, 0) = {static_cast<std::int32_t>(legacy[i].cell), -1, legacy[i].height};
                    }
                }
                DNDS_check_throw_info(source && source.peek() == std::char_traits<char>::eof(), "wall ray archive size differs");
                std::int32_t previous = 0;
                std::set<std::pair<std::int32_t, std::int32_t>> owners;
                for (index i = 0; i < size[1]; ++i)
                {
                    const auto row = faces(i, 0);
                    DNDS_check_throw_info(row.parent >= 0 && row.parent < size[0] && row.begin == previous &&
                                              row.end > row.begin && row.end <= size[2] &&
                                              owners.emplace(row.parent, row.zone).second,
                                          "invalid or duplicate wall ray row");
                    const auto &bc = owner->boundary.At(row.zone);
                    DNDS_check_throw_info(bc.kind == BoundaryKind::NoSlipWall && bc.isothermal && bc.velocity == Vector3{},
                                          "WM1 ray must belong to a stationary isothermal wall");
                    previous = row.end;
                }
                DNDS_check_throw_info(previous == size[2], "wall ray sample count differs");
                std::int32_t guardCursor = 0;
                for (index i = 0; i < size[2]; ++i)
                {
                    const auto row = points(i, 0);
                    if (candidateOnly)
                    {
                        DNDS_check_throw_info(row.slot >= 0 && row.slot < size[0] &&
                                                  std::isfinite(row.height) && row.height > 0 &&
                                                  row.guardEnd >= guardCursor && row.guardEnd <= guardCount,
                                              "invalid compact wall ray matching cell or pressure span");
                        guardCursor = row.guardEnd;
                    }
                    else if (row.guardEnd >= 0)
                    {
                        DNDS_check_throw_info(row.slot == guardCursor && row.guardEnd > row.slot &&
                                                  row.guardEnd <= guardCount && row.height == 0,
                                              "invalid wall ray pressure span");
                        guardCursor = row.guardEnd;
                    }
                    else
                        DNDS_check_throw_info(row.slot >= 0 && row.slot < size[0] &&
                                                  std::isfinite(row.height) && row.height >= 0,
                                              "invalid wall ray sample");
                }
                DNDS_check_throw_info(guardCursor == guardCount, "wall ray pressure span count differs");
                for (index i = 0; i < guardCount; ++i)
                    DNDS_check_throw_info(guards(i, 0) >= 0 && guards(i, 0) < size[0],
                                          "invalid wall ray pressure cell");
            }
            wallRays = hostFaces.To(context.device, context);
            wallRayPoints = hostPoints.To(context.device, context);
            wallRayGuards = hostGuards.To(context.device, context);
            wallRayCompactWindow = static_cast<int>(window);
            wallRays.SetName("Cauchy/ExperimentalWM1/rays", DNDS_ALLOCATION_SITE());
            wallRayPoints.SetName("Cauchy/ExperimentalWM1/samples", DNDS_ALLOCATION_SITE());
            if (guardCount)
                wallRayGuards.SetName("Cauchy/ExperimentalWM1/pressureCells", DNDS_ALLOCATION_SITE());
            std::cout << "WM1 prepared " << size[1] << " isothermal wall rays and " << size[2]
                      << " candidate/span rows and " << guardCount << " pressure-only cell IDs from " << path << std::endl;
        }

        DeviceFluxData(std::shared_ptr<const Data> data, ThermalView thermal, bool meanOnly, bool primitiveGradient, bool produceLow)
            : owner(std::move(data)), metric(owner->metrics.AcquireRead({owner->metrics.Device(), nullptr})),
              stencil(owner->stencil.Read({owner->metrics.Device(), nullptr}))
        {
            const auto device = owner->metrics.Device();
            const R::ExecutionContext context{device, nullptr};
            const auto metrics = metric.View();
            const auto incidence = stencil.View();
            const auto &n = owner->settings.numerics;
            controls.fluxPolicy = owner->fluxPolicy;
            controls.solver = owner->flux.Kind();
            controls.mechanical = owner->equation.IsACM();
            controls.components = int(owner->equation.Schema().LogicalComponents().size());
            controls.dimension = owner->metrics.Dimension();
            const auto precision = [](const std::string &name)
            {
                return name == "fp32" ? DNDS::Math::ComputePrecision::FP32 : name == "f32f32" ? DNDS::Math::ComputePrecision::FloatFloat
                                                                                              : DNDS::Math::ComputePrecision::FP64;
            };
            const auto &kernelSettings = owner->settings.execution.kernels;
            controls.polynomialPrecision = precision(kernelSettings.polynomialArithmetic);
            controls.dissipationPrecision = precision(kernelSettings.dissipationArithmetic);
            controls.fluxPrecision = precision(kernelSettings.fluxArithmetic);
            controls.modes = owner->reconstruction ? owner->reconstruction->NRecDOF() : 0;
            controls.direct = n.reconstruction != "variational";
            controls.linear = n.reconstruction == "gradient";
            controls.firstOrder = meanOnly || n.firstOrderConvection;
            controls.ransMeanFaceValues = n.ransMeanFaceValues;
            controls.viscous = !meanOnly && owner->equation.Viscous();
            controls.primitiveGradient = primitiveGradient;
            controls.positivity = !controls.mechanical && n.positivity;
            controls.faceFallback = !controls.mechanical && n.faceFallback;
            controls.useStencil = !controls.mechanical && n.riemann.useStencil;
            controls.produceLow = produceLow;
            controls.distinctViscous = controls.viscous && !primitiveGradient && !controls.firstOrder &&
                                       (!controls.direct || controls.linear) && FiniteVolumeDetail::UsesUnlimitedViscousReconstruction(owner->settings);
            std::optional<RHSKernelProfile> profile;
            const bool extrapolation = !owner->boundaryZones.empty() &&
                                       std::all_of(owner->boundaryZones.begin(), owner->boundaryZones.end(), [&](int zone)
                                                   { return owner->boundary.At(zone).kind == BoundaryKind::Extrapolate; });
            if (!controls.mechanical && !controls.direct && !controls.firstOrder && controls.viscous && !controls.primitiveGradient &&
                !controls.distinctViscous && !controls.produceLow && !n.cfv.cacheDiffBase &&
                !controls.positivity && !controls.faceFallback && !controls.fluxPolicy.settings.rotation.Enabled() &&
                (!controls.useStencil || !controls.fluxPolicy.transverseSignal) &&
                !controls.fluxPolicy.NeedsPressureBounds(controls.useStencil) &&
                controls.fluxPolicy.dissipationCoefficient == 1 && !controls.fluxPolicy.UsesDESDissipation() &&
                controls.solver == Riemann::Solver::Roe_M1 && !owner->hasInterfaces && !owner->hasRotatedFrames &&
                !owner->motion.At(0).moving && !owner->settings.execution.overlap &&
                !owner->equation.HasMixture() && owner->mesh->getMPI().size == 1 && owner->rhsUniformFacePoints > 0 &&
                ((owner->rhsPeriodic && owner->boundaryZones.empty()) || extrapolation))
                profile.emplace(RHSKernelProfile{owner->settings.equation.rans.model,
                                                 extrapolation ? "extrapolation" : "periodic", controls.components, controls.modes,
                                                 controls.dimension, n.RHSIntegrationOrder(), owner->rhsUniformFacePoints});
            const auto launch = ResolveRHSKernelLaunch(kernelSettings, controls.direct || controls.firstOrder,
                                                       profile && kernelSettings.rhsMapping == "auto" ? RHSKernelDeviceName(device.ordinal) : std::string{}, profile);
            controls.mapping = launch.mapping == "ctaSegments" ? CUDA::RHSFaceMapping::CTASegments : CUDA::RHSFaceMapping::Thread;
            controls.reduction = launch.reduction == "segmented"     ? CUDA::RHSFaceReduction::Segmented
                                 : launch.reduction == "boundedTree" ? CUDA::RHSFaceReduction::BoundedTree
                                 : launch.reduction == "warpTree"    ? CUDA::RHSFaceReduction::WarpTree
                                                                     : CUDA::RHSFaceReduction::Serial;
            controls.gridBlocks = launch.gridBlocks;
            controls.blockSize = launch.blockSize;
            controls.doubleBuffer = launch.doubleBuffer;
            controls.hoistFaceRows = launch.hoistFaceRows;
            controls.Validate();
            CUDA::RHSGeometry view;
            view.stencil = incidence;
            view.faceOffsets = metrics.faceOffsets;
            view.cellCent = metrics.cellCent;
            view.cellBary = metrics.cellBary;
            view.quadrature = metrics.quadrature;
            if (controls.mechanical)
            {
                view.acm = R::MetadataArrayView(owner->deviceACMPhysics, device);
                view.acmBC = R::MetadataArrayView(owner->deviceACMBoundaryConditions, device);
            }
            else
            {
                conditions.emplace(owner->deviceBoundaryConditions.Read(context));
                view.conditions = {conditions->View<PerfectGasBoundaryParameters>().data, nullptr,
                                   index(owner->deviceBoundaryConditions.size()), 1, 1, nullptr, R::RowLayoutKind::Table, device};
            }
            if (owner->reconstruction)
            {
                basis.emplace(owner->reconstruction->AcquireResidentRead());
                view.basis = basis->PointBasisView();
                view.hasBasis = true;
            }
            if (owner->metrics.WallDistance())
            {
                walls.emplace(owner->metrics.WallDistance()->AcquireRead(context));
                const auto wall = walls->View();
                view.wallMean = {wall.cellMean.data, wall.cellMean.offsets, wall.cellMean.rows, wall.cellMean.width,
                                 wall.cellMean.stride, wall.cellMean.sizes, wall.cellMean.kind, wall.cellMean.device};
                view.wallFaces = wall.faces;
                view.hasWall = true;
            }
            geometry.emplace(view, context);
            if (!meanOnly)
            {
                const auto *rays = std::getenv("DNDS_EXPERIMENTAL_WM1_RAYS");
                const auto *partitions = std::getenv("DNDS_EXPERIMENTAL_WM1_PARTITIONS");
                DNDS_check_throw_info(!(rays && *rays && partitions && *partitions), "choose one experimental WM1 input");
                if (partitions && *partitions)
                    PrepareWallExchange(partitions, context);
                else if (rays && *rays)
                    PrepareWallRays(rays, context);
            }
            if (!controls.mechanical)
            {
                CUDA::RHSKernelParameters physics;
                physics.physics = PerfectGasSpatialParameters::FromEquation(owner->equation, owner->metrics.Dimension());
                physics.thermal = thermal;
                physics.Validate(int(thermal.components));
                parameters = R::MetadataBuffer<CUDA::RHSKernelParameters>({physics}).CopyTo(device, context);
                parameters.SetDiagnosticName("Cauchy/rhsPolicy", DNDS_ALLOCATION_SITE());
                parameterRead.emplace(parameters.Read(context));
            }
            const index cells = owner->metrics.NumCell(), faces = incidence.stencilFaces.RowCount();
            const auto &kernels = owner->settings.execution.kernels;
            const index ghosts = owner->metrics.NumCellProc() - cells;
            const index components = controls.components;
            const index recWidth = components * (owner->reconstruction ? owner->reconstruction->NRecDOF() : owner->metrics.Dimension());
            const index viscousWidth = owner->settings.numerics.viscousGradient == "primitive" ? 5 * owner->metrics.Dimension() : recWidth;
            const auto &numerics = owner->settings.numerics;
            const bool reconstructed = numerics.reconstruction != "constant" && !numerics.firstOrderConvection;
            const bool separateViscous = owner->equation.Viscous() &&
                                         (numerics.viscousGradient == "primitive" || (reconstructed && FiniteVolumeDetail::UsesUnlimitedViscousReconstruction(owner->settings)));
            for (int i = 0; i < 6; ++i)
                if ((i < 2 || (i < 4 ? reconstructed : separateViscous)) &&
                    (i < 2 ? kernels.stateInputLayout : kernels.reconstructionInputLayout) == "aosoa32")
                    inputCaches[i].emplace(R::RowLayout::Dense(i % 2 ? ghosts : cells, i < 2 ? components : i < 4 ? recWidth
                                                                                                                  : viscousWidth),
                                           device, "Cauchy/RHS/tiledInput/" + std::to_string(i));
            faceStatus = R::Array<NumericalStatus>(R::RowLayout::Dense(faces, 1), device);
            cellStatus = R::Array<NumericalStatus>(R::RowLayout::Dense(cells, 1), device);
            partial = R::Array<NumericalStatus>(R::RowLayout::Dense(CUDA::StateReductionScratchRows(cells + 1), 1), device);
            result = R::Array<NumericalStatus>(R::RowLayout::Dense(1, 1), device);
            // ACM has no thermodynamic face fallback. Its former face-sized
            // all-zero array had no consumer; the shared kernel API accepts
            // an empty count output for this profile.
            fallbackCounts = R::Array<index>(R::RowLayout::Dense(controls.mechanical ? 0 : faces, 1), device);
            emptySelection = R::Array<LocalIndex>(R::RowLayout::Dense(0, 1), device);
            faceStatus.SetName("Cauchy/fluxFaceStatus", DNDS_ALLOCATION_SITE());
            cellStatus.SetName("Cauchy/fluxCellStatus", DNDS_ALLOCATION_SITE());
            partial.SetName("Cauchy/fluxStatusPartials", DNDS_ALLOCATION_SITE());
            result.SetName("Cauchy/fluxStatusResult", DNDS_ALLOCATION_SITE());
            fallbackCounts.SetName("Cauchy/fluxFaceFallbackCounts", DNDS_ALLOCATION_SITE());
            if (controls.mapping == CUDA::RHSFaceMapping::WarpSegments || controls.mapping == CUDA::RHSFaceMapping::CTASegments)
            {
                const bool reportSetup = std::getenv("DNDS_CAUCHY_PROFILE_RHS_PACKAGES") != nullptr;
                const auto started = reportSetup ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                // Setup-only rule packaging. Prefixes are authoritative even
                // when a direct midpoint consumer has a different face rule
                // from the parent metric/source integration degree. Download
                // only these compact index arrays, never geometry or states.
                const auto hostFaces = owner->stencil.stencilFaces.To(R::Device::Host(), context);
                const auto hostOffsets = owner->metrics.FaceOffsets().To(R::Device::Host(), context);
                const auto read = hostFaces.Read();
                const auto offsetsRead = hostOffsets.Read();
                const auto ids = read.View<R::FixedRows<1>>();
                const auto offsets = offsetsRead.View<R::FixedRows<1>>();
                std::vector<index> counts(static_cast<size_t>(faces));
                for (index iFace = 0; iFace < faces; ++iFace)
                    counts[size_t(iFace)] = offsets(ids(iFace, 0) + 1, 0) - offsets(ids(iFace, 0), 0);
                const SpanView<const index> ruleCounts{counts.data(), index(counts.size())};
                packages[0].emplace(CUDA::RHSFacePackages::Prepare(emptySelection, ruleCounts, controls, context, R::RowSelectionShape::AllRows(faces)));
                packages[1].emplace(CUDA::RHSFacePackages::Prepare(owner->stencil.rhsCoreFaces, ruleCounts, controls, context, incidence.rhsRegions.coreFaces));
                packages[2].emplace(CUDA::RHSFacePackages::Prepare(owner->stencil.rhsDependentFaces, ruleCounts, controls, context, incidence.rhsRegions.dependentFaces));
                if (reportSetup && owner->mesh->getMPI().rank == 0)
                {
                    const real seconds = std::chrono::duration<real>(std::chrono::steady_clock::now() - started).count();
                    std::fprintf(stdout, "CAUCHY_RHS_PACKAGE_SETUP faces=%lld seconds=%.9f\n",
                                 static_cast<long long>(faces), seconds);
                }
            }
        }
        auto Parameters() const
        {
            if (!parameterRead)
                return R::ArrayView<const CUDA::RHSKernelParameters, R::AccessBoundsChecks, R::FixedRows<1>>{};
            return R::ArrayView<const CUDA::RHSKernelParameters, R::AccessBoundsChecks, R::FixedRows<1>>{
                parameterRead->View<CUDA::RHSKernelParameters>().data, nullptr, 1, 1, 1, nullptr, R::RowLayoutKind::Table, owner->metrics.Device()};
        }
        const R::Array<real> &Input(int slot, const R::Array<real> &source, R::EagerEngine &engine, const R::ExecutionStream &stream)
        {
            if (!inputCaches[slot] || !source.RowCount())
                return source;
            inputCaches[slot]->Refresh(engine, stream, source);
            return inputCaches[slot]->Values();
        }
    };
#endif

    void FiniteVolume::Workspace::BuildDeviceFlux()
    {
        if (owner->metrics.Device() == R::Device::Host())
            return;
#ifdef DNDS_USE_CUDA
        deviceFlux = std::make_shared<DeviceFluxData>(owner, thermal.View(), meanOnly, bool(primitiveGradient), bool(lowOrderResidual));
#else
        DNDS_check_throw_info(false, "CUDA flux execution is not built");
#endif
    }
    void FiniteVolume::Workspace::ResetDeviceFluxStatus(R::EagerEngine &engine, const R::ExecutionStream &stream)
    {
#ifdef DNDS_USE_CUDA
        DNDS_check_throw_info(deviceFlux && !deviceFlux->pending, "device flux status is unavailable or pending");
        R::SubmitArrays(engine, stream, [](R::ExecutionContext context, auto cells, auto result)
                        { CUDA::ClearNumericalStatus(context, cells); CUDA::ClearNumericalStatus(context, result); }, R::WriteAs<R::FixedRows<1>>(deviceFlux->cellStatus), R::WriteAs<R::FixedRows<1>>(deviceFlux->result));
        deviceFlux->pending = true;
        deviceFlux->submittedRegions = 0;
#else
        DNDS_check_throw_info(false, "CUDA flux execution is not built");
#endif
    }
    void FiniteVolume::Workspace::CaptureDeviceRHSStatus(IterationChecks &checks, bool source)
    {
#ifdef DNDS_USE_CUDA
        DNDS_check_throw_info(deviceFlux && deviceFlux->pending && preparationStatus && preparationStatus->pending,
                              "RHS status capture requires an open device evaluation");
        checks.Capture(source ? IterationPhase::Source : IterationPhase::Flux, source ? preparationStatus->result : deviceFlux->result);
#endif
    }
    void FiniteVolume::Workspace::StagePreparedStatus(R::EagerEngine &engine, const R::ExecutionStream &stream)
    {
#ifdef DNDS_USE_CUDA
        if (!deviceFlux)
            return;
        DNDS_check_throw_info(preparationStatus && preparationStatus->pending && deviceFlux->pending && deviceFlux->submittedRegions == 3,
                              "prepared residual needs complete flux and source status");
        const std::array<R::Array<NumericalStatus>, 2> deviceResults{deviceFlux->result, preparationStatus->result};
        for (size_t i = 0; i < deviceResults.size(); ++i)
        {
            const auto &source = deviceResults[i];
            auto &host = deviceFlux->preparedStatusHost[i];
            if (!host)
            {
                host = R::Array<NumericalStatus>::FromStorage(source.Layout(), R::Buffer::AllocatePinnedHost(source.Storage().Bytes()));
                host->SetName(i == 0 ? "Cauchy/residual/fluxStatusHost" : "Cauchy/residual/sourceStatusHost", DNDS_ALLOCATION_SITE());
            }
            auto destination = host->Storage();
            R::CopyAsync(engine, stream, source.Storage(), destination);
        }
#endif
    }
    void FiniteVolume::Workspace::RetirePreparedStatus(bool check)
    {
#ifdef DNDS_USE_CUDA
        if (!deviceFlux)
            return;
        deviceFlux->pending = false;
        preparationStatus->pending = false;
        if (check)
        {
            RequireNumericalSuccess(deviceFlux->preparedStatusHost[0]->Read().View()(0, 0), "queued spatial flux");
            RequireNumericalSuccess(deviceFlux->preparedStatusHost[1]->Read().View()(0, 0), "queued volume source");
        }
#endif
    }

    void FiniteVolume::Workspace::CheckDeviceFluxStatus()
    {
#ifdef DNDS_USE_CUDA
        DNDS_check_throw_info(deviceFlux && deviceFlux->pending && deviceFlux->submittedRegions == 3 && deviceFlux->result.Storage().IsIdle(),
                              "device flux status requires a completed full evaluation");
        const auto result = deviceFlux->result.To(R::Device::Host());
        deviceFlux->pending = false;
        RequireNumericalSuccess(result.Read().View()(0, 0), "queued spatial flux");
#else
        DNDS_check_throw_info(false, "CUDA flux execution is not built");
#endif
    }

    void FiniteVolume::Workspace::SubmitDeviceRHS(R::EagerEngine &engine, const R::ExecutionStream &stream,
                                                  const EquationDofs &state, EquationDofs &output, CFV::ReconstructionRegion region, real time,
                                                  OptionalRef<const AuxiliaryValues> auxiliary, OptionalRef<const R::Array<real>> incoming)
    {
        const TimelineScope timeline("Cauchy/FV/RHS/Submit");
#ifdef DNDS_USE_CUDA
        DNDS_check_throw_info(deviceFlux && deviceFlux->pending && engine.Owns(stream) && stream.Context().device == owner->metrics.Device(),
                              "device flux needs an initialized status segment and matching stream");
        state.RequireSchema(owner->equation.Schema());
        state.RequireCompatible(output);
        EquationDofOperations::RequireDistinct(state, output);
        DNDS_check_throw_info(state.Space().Same(owner->metrics.Space()) && state.Device() == owner->metrics.Device(), "device flux row space differs");
        DNDS_check_throw_info(region == CFV::ReconstructionRegion::All || region == CFV::ReconstructionRegion::Core || region == CFV::ReconstructionRegion::HaloDependent,
                              "invalid device flux region");
        const int mask = region == CFV::ReconstructionRegion::All ? 3 : region == CFV::ReconstructionRegion::Core ? 1
                                                                                                                  : 2;
        DNDS_check_throw_info(!(deviceFlux->submittedRegions & mask), "device flux region already submitted");
        const bool ghosts = region != CFV::ReconstructionRegion::Core;
        const auto &n = owner->settings.numerics;
        const auto &empty = owner->deviceEmpty;
        const auto &mean = state.CoupledField();
        OptionalRef<const CFV::FVField> rec, viscous;
        auto controls = deviceFlux->controls;
        controls.time = time;
        controls.frame = owner->motion.At(time).KernelParameters();
        controls.captureBoundaryFlux = captureBoundaryFlux;
        const auto &viscosity = (n.ransCellCenterViscosity || controls.fluxPolicy.UsesDESDissipation()) && auxiliary && auxiliary->cellTurbulentViscosity ? *auxiliary->cellTurbulentViscosity : empty;
        if (!controls.firstOrder && (!controls.direct || controls.linear))
        {
            if (controls.direct)
            {
                DNDS_check_throw_info(directGradients.size() == 1, "device direct gradient is missing");
                rec.Emplace(directGradients.front());
            }
            else
                rec.Emplace(FluxCoefficients().CoupledField());
        }
        if (primitiveGradient)
            viscous.Emplace(*primitiveGradient);
        else if (controls.viscous && FiniteVolumeDetail::UsesUnlimitedViscousReconstruction(owner->settings) && rec)
        {
            if (controls.direct)
            {
                DNDS_check_throw_info(directViscousGradients.size() == 1, "device unlimited viscous gradient is missing");
                viscous.Emplace(directViscousGradients.front());
            }
            else
                viscous.Emplace(Coefficients().CoupledField());
            controls.distinctViscous = true;
        }
        const auto &recOwned = rec ? rec->Owned() : empty, &recGhost = rec && ghosts ? rec->Ghost() : empty;
        const auto &visOwned = viscous ? viscous->Owned() : empty, &visGhost = viscous && ghosts ? viscous->Ghost() : empty;
        const auto &prepared = auxiliary && auxiliary->meanThermodynamics ? *auxiliary->meanThermodynamics : empty;
        const auto &wave = auxiliary && auxiliary->cellWaveJump ? auxiliary->cellWaveJump->Owned() : empty;
        const auto &waveGhost = auxiliary && auxiliary->cellWaveJump && ghosts ? auxiliary->cellWaveJump->Ghost() : empty;
        const auto &pressure = auxiliary && auxiliary->cellPressureMinimum ? auxiliary->cellPressureMinimum->Owned() : empty;
        const auto &pressureGhost = auxiliary && auxiliary->cellPressureMinimum && ghosts ? auxiliary->cellPressureMinimum->Ghost() : empty;
        const auto &packet = incoming ? *incoming : empty;
        for (const auto *input : {&mean.Owned(), &mean.Ghost(), &recOwned, &recGhost, &visOwned, &visGhost,
                                  &prepared, &wave, &waveGhost, &pressure, &pressureGhost, &packet, &viscosity})
        {
            DNDS_check_throw_info(!output.CoupledField().Owned().Storage().Overlaps(input->Storage()),
                                  "device residual aliases a flux input");
            if (lowOrderResidual)
                DNDS_check_throw_info(!lowOrderResidual->CoupledField().Owned().Storage().Overlaps(input->Storage()),
                                      "device low-order residual aliases a flux input");
        }
        const bool hasMean = auxiliary && bool(auxiliary->meanThermodynamics), hasIncoming = bool(incoming);
        const bool hasWave = auxiliary && bool(auxiliary->cellWaveJump), hasPressure = auxiliary && bool(auxiliary->cellPressureMinimum);
        auto &lowFace = lowOrderFaceFlux ? *lowOrderFaceFlux : faceFlux;
        auto &lowOutput = lowOrderResidual ? lowOrderResidual->CoupledField().Owned() : output.CoupledField().Owned();
        const auto &stencil = deviceFlux->geometry->HostDescriptor().stencil;
        const auto faceShape = stencil.RHSRows(region, true, owner->metrics.NumCell()).shape;
        const auto cellShape = stencil.RHSRows(region, false, owner->metrics.NumCell()).shape;
        const auto &faces = faceShape.form == R::RowSelectionForm::IndexList
                                ? (region == CFV::ReconstructionRegion::Core ? owner->stencil.rhsCoreFaces : owner->stencil.rhsDependentFaces)
                                : deviceFlux->emptySelection;
        const auto &cells = cellShape.form == R::RowSelectionForm::IndexList
                                ? (region == CFV::ReconstructionRegion::Core ? owner->stencil.coreCells : owner->stencil.dependentCells)
                                : deviceFlux->emptySelection;
        const auto pin = deviceFlux;
        const auto &meanInput = pin->Input(0, mean.Owned(), engine, stream);
        const auto &meanGhostInput = pin->Input(1, ghosts ? mean.Ghost() : empty, engine, stream);
        const auto &recInput = pin->Input(2, recOwned, engine, stream);
        const auto &recGhostInput = pin->Input(3, recGhost, engine, stream);
        const auto &visInput = pin->Input(4, visOwned, engine, stream);
        const auto &visGhostInput = pin->Input(5, visGhost, engine, stream);
        // Inactive low-order outputs alias their primary arrays deliberately;
        // the leaf never accesses them. Tracking merges their access footprints.
        R::SubmitArrays(engine, stream, [pin, faceShape, controls, ghosts, hasMean, hasIncoming, hasWave, hasPressure, useCenterViscosity = n.ransCellCenterViscosity, packageSlot = region == CFV::ReconstructionRegion::All ? 0 : region == CFV::ReconstructionRegion::Core ? 1
                                                                                                                                                                                                                                                                              : 2](R::ExecutionContext context, auto u, auto ug, auto rec, auto recg, auto vis, auto visg, auto prepared, auto packet, auto wave, auto waveg, auto pressure, auto pressureg, auto viscosity, auto high, auto low, auto force, auto status, auto counts, auto selected)
                        {
                CUDA::RHSFields fields;
                fields.mean = {u, ug}; fields.reconstruction = {rec, recg}; fields.viscousData = {vis, visg};
                fields.preparedMean = prepared; fields.incoming = packet;
                fields.waveJump = {wave, waveg}; fields.pressureMinimum = {pressure, pressureg};
                fields.centerViscosity = CellCenterViscosityView::From(viscosity, useCenterViscosity);
                fields.hasPreparedMean = hasMean; fields.hasIncoming = hasIncoming; fields.hasWave = hasWave; fields.hasPressure = hasPressure;
                CUDA::EvaluateFluxFaces(context, *pin->geometry, pin->Parameters(), controls, fields, {high, low, force, status, counts}, {faceShape, selected}, ghosts,
                    pin->packages[packageSlot] ? pin->packages[packageSlot]->View() : CUDA::RHSFacePackageView{}); },
                        R::ReadAs<R::UniformTableRows>(meanInput), R::ReadAs<R::UniformTableRows>(meanGhostInput), R::ReadAs<R::UniformTableRows>(recInput), R::ReadAs<R::UniformTableRows>(recGhostInput), R::ReadAs<R::UniformTableRows>(visInput), R::ReadAs<R::UniformTableRows>(visGhostInput), R::ReadAs<R::TableRows>(prepared), R::ReadAs<R::TableRows>(packet), R::ReadAs<R::UniformTableRows>(wave), R::ReadAs<R::UniformTableRows>(waveGhost), R::ReadAs<R::UniformTableRows>(pressure), R::ReadAs<R::UniformTableRows>(pressureGhost), R::ReadAs<R::TableRows>(viscosity), R::WriteAs<R::TableRows>(faceFlux), R::WriteAs<R::TableRows>(lowFace), R::WriteAs<R::FixedRows<3>>(boundaryMomentumFlux), R::WriteAs<R::FixedRows<1>>(pin->faceStatus), R::WriteAs<R::FixedRows<1>>(pin->fallbackCounts), R::ReadAs<R::FixedRows<1>>(faces));
        if (pin->wallRays.RowCount())
        {
            DNDS_check_throw_info(region == CFV::ReconstructionRegion::All && !controls.frame.moving,
                                  "experimental WM1 requires a stationary full-region RHS");
            R::SubmitArrays(engine, stream, [pin, low = controls.produceLow](R::ExecutionContext context, auto rays, auto points, auto guards, auto means, auto high, auto lowFlux, auto force, auto status)
                            { CUDA::ApplyExperimentalWallModel(context, *pin->geometry, pin->Parameters(), rays, points, guards, means,
                                                               {high, lowFlux, force, status, {}}, low, pin->wallRayCompactWindow); },
                            R::ReadAs<R::FixedRows<1>>(pin->wallRays), R::ReadAs<R::FixedRows<1>>(pin->wallRayPoints),
                            R::ReadAs<R::FixedRows<1>>(pin->wallRayGuards),
                            R::ReadAs<R::UniformTableRows>(meanInput), R::ReadWriteAs<R::TableRows>(faceFlux),
                            R::ReadWriteAs<R::TableRows>(lowFace), R::ReadWriteAs<R::FixedRows<3>>(boundaryMomentumFlux),
                            R::ReadWriteAs<R::FixedRows<1>>(pin->faceStatus));
        }
        if (pin->wallExchange)
        {
            DNDS_check_throw_info(region == CFV::ReconstructionRegion::All && !controls.frame.moving,
                                  "experimental WM1 requires a stationary full-region RHS");
            const auto &data = *pin->wallExchange;
            const auto &wallGradient = controls.distinctViscous ? visInput : recInput;
            if (data.tasks.RowCount())
                R::SubmitArrays(engine, stream, [pin, mode = data.mode, window = data.window](R::ExecutionContext context, auto tasks, auto positions, auto means, auto gradient, auto output)
                                {
                                    if (WallModel::IsMixedWall(mode))
                                        CUDA::EvaluateMixedWallDonors(context, pin->mixedWallControls, tasks, positions, pin->Parameters(), means, gradient, output);
                                    else
                                        CUDA::EvaluateWallDonors(context, mode, window, tasks, positions, pin->Parameters(), means, output);
                                },
                                R::ReadAs<R::FixedRows<1>>(data.tasks), R::ReadAs<R::FixedRows<1>>(data.cells),
                                R::ReadAs<R::UniformTableRows>(meanInput), R::ReadAs<R::UniformTableRows>(wallGradient),
                                R::WriteAs<R::UniformTableRows>(pin->wallSend));
            if (pin->wallBinding)
            {
                auto operation = pin->wallBinding->SubmitAfter(engine, stream, stream.Record());
                operation.EnqueueWait(stream);
            }
            R::SubmitArrays(engine, stream, [pin, low = controls.produceLow, mode = data.mode, window = data.window]
                            (R::ExecutionContext context, auto local, auto exchanged, auto points, auto ranges, auto guards,
                             auto localRef, auto exchangedRef, auto means, auto gradient, auto received, auto high, auto lowFlux, auto force, auto status)
                            {
                                const WallModel::WallRows rows{local, exchanged, points, ranges, guards, localRef, exchangedRef};
                                if (WallModel::IsMixedWall(mode))
                                    CUDA::ApplyMixedWallModel(context, *pin->geometry, pin->mixedWallControls, pin->Parameters(), rows, means, gradient,
                                                              received, {high, lowFlux, force, status, {}}, low);
                                else
                                    CUDA::ApplyExchangedWallModel(context, *pin->geometry, pin->Parameters(), mode, window, rows, means, received,
                                                                  {high, lowFlux, force, status, {}}, low);
                            },
                            R::ReadAs<R::FixedRows<1>>(data.local), R::ReadAs<R::FixedRows<1>>(data.exchanged),
                            R::ReadAs<R::FixedRows<1>>(data.points), R::ReadAs<R::FixedRows<1>>(data.ranges), R::ReadAs<R::FixedRows<1>>(data.guards),
                            R::ReadAs<R::FixedRows<1>>(data.localReference), R::ReadAs<R::FixedRows<1>>(data.exchangedReference),
                            R::ReadAs<R::UniformTableRows>(meanInput), R::ReadAs<R::UniformTableRows>(wallGradient),
                            R::ReadAs<R::UniformTableRows>(pin->wallReceive),
                            R::ReadWriteAs<R::TableRows>(faceFlux), R::ReadWriteAs<R::TableRows>(lowFace),
                            R::ReadWriteAs<R::FixedRows<3>>(boundaryMomentumFlux), R::ReadWriteAs<R::FixedRows<1>>(pin->faceStatus));
        }
        R::SubmitArrays(engine, stream, [pin, cellShape, low = controls.produceLow](R::ExecutionContext context, auto highFaces, auto lowFaces, auto faceStatus, auto high, auto lowValues, auto status, auto cells)
                        { CUDA::GatherFluxCells(context, *pin->geometry, highFaces, lowFaces, faceStatus, high, lowValues, status, {cellShape, cells}, low); }, R::ReadAs<R::TableRows>(faceFlux), R::ReadAs<R::TableRows>(lowFace), R::ReadAs<R::FixedRows<1>>(pin->faceStatus), R::WriteAs<R::TableRows>(output.CoupledField().Owned()), R::WriteAs<R::TableRows>(lowOutput), R::WriteAs<R::FixedRows<1>>(pin->cellStatus), R::ReadAs<R::FixedRows<1>>(cells));
        R::SubmitArrays(engine, stream, [pin](R::ExecutionContext context, auto status, auto partial, auto result)
                        { CUDA::ReduceNumericalStatus(context, status, result.ConstView(), partial, result); }, R::ReadAs<R::FixedRows<1>>(pin->cellStatus), R::WriteAs<R::FixedRows<1>>(pin->partial), R::ReadWriteAs<R::FixedRows<1>>(pin->result));
        pin->submittedRegions |= mask;
#else
        DNDS_check_throw_info(false, "CUDA flux execution is not built");
#endif
    }
}
