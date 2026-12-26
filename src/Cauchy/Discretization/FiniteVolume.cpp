#include "CFV/Detail/ReconstructionPreparation.hpp"
#include "CFV/Detail/CartesianMetricPreparation.hpp"
#include "CFV/Detail/CartesianOperatorPreparation.hpp"
#include "Cauchy/Config/BuildFeatures.hpp"
#include "ImmersedColumns.hpp"
#include "Cauchy/Discretization/FiniteVolume.hpp"
#include "Cauchy/Discretization/FiniteVolumePreparation.hpp"
#include "Cauchy/Core/RankExecution.hpp"
#include "CFV/Detail/CellSmoothScale.hpp"
#include "CFV/Detail/ParentColumns.hpp"
#include "Geom/Setup/PreparationBatch.hpp"
#include "Cauchy/Discretization/FlowErrorOperator.hpp"
#include "Cauchy/Core/NumericalFailure.hpp"
#include "DNDS/Runtime/Execution/SessionAccess.hpp"
#include "Cauchy/Discretization/CPU/FiniteVolumeStateKernels.hpp"
#include "DNDS/MPI/Failure.hpp"
#include "DNDS/Algebra/DofHalo.hpp"
#include "Cauchy/Discretization/CPU/FiniteVolumePointKernels.hpp"
#include "Cauchy/Discretization/FiniteVolumeWorkspaceInternal.hpp"
#include "Cauchy/Discretization/LimitedVRInternal.hpp"
#include "Cauchy/Core/DomainExecutionContext.hpp"
#include "Cauchy/Core/OperatorSchedule.hpp"
#include "Cauchy/Physics/PointProperties.hpp"
#include "Cauchy/Physics/ViscousFlux.hpp"
#include "Cauchy/Physics/PhysicalFlux.hpp"
#include "Cauchy/Physics/ThermalAdmissibility.hpp"
#include "Cauchy/State/RANSState.hpp"
#include "Cauchy/Input/FlowProfile.hpp"
#include "Cauchy/State/EquationDofAlgebra.hpp"
#include "Cauchy/State/EquationDofCommunication.hpp"
#include "Cauchy/State/MeanStateCheck.hpp"
#include "DNDS/Runtime/Execution/CUDAExecution.hpp"
#include "CFV/Math/PeriodicFrame.hpp"
#include "CFV/Transition/DerivedDataTransfer.hpp"
#include "Geom/Quadratures/Quadrature.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"
#include "DNDS/MPI/ControlRanks.hpp"
#include "DNDS/MPI/GroupDescriptions.hpp"
#include "DNDS/Core/OMP.hpp"
#include "DNDS/Runtime/Execution/EagerArray.hpp"
#ifdef DNDS_USE_CUDA
#    include "Cauchy/Implicit/CUDA/NonlinearKernels.hpp"
#endif
#include <limits>
#include <climits>
#include <cstdlib>
#include <chrono>
#include <cstdio>

namespace DNDS::Cauchy
{
    namespace R = Runtime;
    namespace
    {
        PreparedDomainGeometry AdmitStandaloneFV(PreparedDomainGeometry geometry, bool checks)
        {
            R::CommunicationDetail::AgreePolicy(geometry.Communicator(), checks);
            return geometry;
        }
    }
    FiniteVolume::FiniteVolume(ssp<Geom::UnstructuredMesh> mesh, const DomainSettings &settings, const EquationSystem &equation,
                               Diagnostics::SetupProgress progress)
        : FiniteVolume(PrepareUnstructuredDomainGeometry(mesh, mesh ? mesh->getMPI().comm : MPI_COMM_NULL,
                                                         settings.implicit.collectiveChecks),
                       settings, equation, std::move(progress), {}) {}
    FiniteVolume::FiniteVolume(PreparedDomainGeometry geometry, const DomainSettings &settings, const EquationSystem &equation,
                               Diagnostics::SetupProgress progress)
        : FiniteVolume(AdmitStandaloneFV(std::move(geometry), settings.implicit.collectiveChecks), settings, equation, std::move(progress), {}) {}
    FiniteVolume FiniteVolume::WithImmersedStage(PreparedDomainGeometry geometry) const
    {
        DNDS_check_throw_info(geometry.Immersed() && geometry.Immersed() == PreparedGeometry().Immersed() &&
                                  !geometry.Activity() && !PolynomialReconstruction(),
                              "incompatible immersed stage geometry");
        auto metrics = geometry.VisitSource([&](const auto &source) -> CFV::FiniteVolumePlan
                                            {
            if constexpr (std::is_same_v<std::decay_t<decltype(source)>, ssp<Geom::UnstructuredMesh>>)
                throw std::logic_error("immersed stage requires a Cartesian tree");
            else
                return Metrics().WithCartesianSolid(source.solid); });
        return FiniteVolume(std::move(geometry), _data->settings, _data->equation, {}, _data->communicationWorker,
                            std::move(metrics));
    }

    FiniteVolume FiniteVolume::Redistribute(CFV::DerivedDataTransfer &transfer, CFV::DerivedDataPolicy policy,
                                            Runtime::ExecutionContext context, Diagnostics::SetupProgress progress) const
    {
        std::vector<std::optional<FiniteVolumePreparation::Redistribution>> requests;
        requests.emplace_back(FiniteVolumePreparation::Redistribution{*this, transfer, policy, context, std::move(progress)});
        auto plans = FiniteVolumePreparation::Redistribute(*Metrics().Communication(), {}, std::move(requests));
        return std::move(*plans.front());
    }

    std::vector<std::optional<FiniteVolume>> FiniteVolumePreparation::Redistribute(
        const R::CommunicationContext &control, const std::shared_ptr<RankExecution> &rank,
        std::vector<std::optional<Redistribution>> requests)
    {
        const MPIInfo mpi(control.Communicator());
        std::vector<std::optional<Input>> inputs;
        std::vector<size_t> members;
        MPI::LocalStage(mpi, [&]
                        {
            inputs.resize(requests.size());
            for (size_t i = 0; i < requests.size(); ++i)
                if (auto &request = requests[i])
                {
                    const auto &source = request->source;
                    auto &transfer = request->transfer;
                    source.Metrics().Validate();
                    DNDS_check_throw_info(request->policy != CFV::DerivedDataPolicy::Unknown &&
                                              transfer.IsCartesian() == source.Metrics().IsCartesian(),
                                          "FV redistribution geometry kind or policy differs");
                    const auto &old = source.PreparedGeometry();
                    if (!transfer.IsCartesian())
                        DNDS_check_throw_info(transfer.Mesh().SourceMesh() == old.UnstructuredOwner(),
                                              "FV redistribution source differs");
                    auto destination = transfer.IsCartesian()
                                           ? transfer.VisitCartesian([&](const auto &geometry)
                                                                     { return PreparedDomainGeometry(geometry.destinationSpace, geometry.destinationSolid,
                                                                                                     old.Immersed(), {}, old.ImportedWall(), old.PassiveSizing()); })
                                           : PreparedDomainGeometry(transfer.Mesh().DestinationMesh());
                    inputs[i].emplace(Input{std::move(destination), source.Settings(), source.Equation(), std::move(request->progress),
                                            source._data->communicationWorker, {}, {}, std::cref(*request)});
                    members.push_back(i);
                } }, "invalid FV redistribution source on another rank");

        // Every rank participates, including an idle rank. Rebuilt unstructured
        // metrics use the same halo rounds as fresh plans. Migrate preserves
        // the existing transfer records and skips those smoothing rounds.
        auto plans = rank ? Build(control, *rank, std::move(inputs)) : Build(mpi, std::move(inputs));
        Geom::Setup::PrepareGroups(mpi, members, [&](size_t i)
                                   {
            auto &request = *requests[i];
            if (request.context.device != R::Device::Host())
                plans[i] = plans[i]->Placed(request.context.device, request.context, rank);
            request.transfer.Record("CFV/gradient/operators", 0, false, "rebuild destination incidence weights and boundary slots");
            if (request.source._data->limitedVRGeometry)
                request.transfer.Record("CFV/LVR/stencil", 0, false, "rebuild destination neighbor and halo routes");
            request.transfer.Record("Cauchy/routing-workspace-linear", 0, false, "partition-dependent setup"); }, "redistributed spatial placement failed on another group");
        return plans;
    }
    FiniteVolume::FiniteVolume(PreparedDomainGeometry geometry, const DomainSettings &settings, const EquationSystem &equation,
                               Diagnostics::SetupProgress progress, std::shared_ptr<Runtime::CommunicationWorker> worker,
                               std::optional<CFV::FiniteVolumePlan> preparedMetrics)
    {
        const MPIInfo control(geometry.Communicator());
        std::vector<std::optional<FiniteVolumePreparation::Input>> inputs;
        inputs.emplace_back(FiniteVolumePreparation::Input{std::move(geometry), settings, equation, std::move(progress),
                                                           std::move(worker), std::move(preparedMetrics)});
        auto plans = FiniteVolumePreparation::Build(control, std::move(inputs));
        _data = std::move(plans.front()->_data);
    }

    struct FiniteVolumePreparation::Candidate
    {
        Input &input;
        ImmersedWall::ProjectionPreparation immersed;
        std::shared_ptr<FiniteVolume::Data> data;
        FiniteVolume::Data::PointOperators operators;
        explicit Candidate(Input &input) : input(input), operators(input.settings, input.equation) {}

        DNDS_LOCAL_OPERATOR void Validate() const
        {
            const auto &geometry = input.geometry;
            const auto &settings = input.settings;
            const auto &equation = input.equation;
            geometry.Validate();
            settings.bodyForcing.Validate();
            DNDS_check_throw_info(!settings.bodyForcing.enabled || geometry.IsCartesian(),
                                  "body forcing requires Cartesian solid classification");
            RequireBuiltEquation(equation.IsACM(), geometry.Dimension());
            if (geometry.IsCartesian())
            {
                DNDS_check_throw_info(settings.mesh.dimension == geometry.Dimension(), "domain dimension differs from prepared geometry");
                // Material motion is unsupported here. Reject the policy
                // without invoking a user callback on any Cartesian member.
                const auto &motion = operators.motion.Settings();
                DNDS_check_throw_info((settings.numerics.reconstruction == "constant" || settings.numerics.reconstruction == "gradient" ||
                                       settings.numerics.reconstruction == "variational") &&
                                          !motion.trajectory && motion.angularVelocity == Vector3{} && motion.translationVelocity == Vector3{},
                                      "Cartesian Cauchy requires a supported stationary reconstruction policy");
                for (const auto &[zone, condition] : settings.boundaries)
                    DNDS_check_throw_info(condition.kind != "interface" || geometry.Activity(), "Cartesian interfaces require a settled overset assembly");
            }
            else
            {
                auto required = Geom::MeshReadRequirements::CellFlux();
                required.allFaceCellsLocal = true;
                const auto closure = geometry.UnstructuredOwner()->AcquireRead(required);
            }
            settings.numerics.riemann.ValidateDissipation(!equation.IsACM(),
                                                          equation.HasRANS() ? std::string_view(equation.RANS().Settings().model) : "none",
                                                          equation.HasRANS() ? equation.RANS().Settings().desScale : veryLargeReal);
            settings.numerics.riemann.ValidatePressureBlend(!equation.IsACM(), !equation.HasMixture());
            settings.numerics.ValidatePositivity();
            DNDS_check_throw_info(settings.execution.redistributionSetup != CFV::DerivedDataPolicy::Unknown,
                                  "unknown redistribution setup policy");
            DNDS_check_throw_info(!settings.numerics.resolvedCellOmega ||
                                      (equation.IsACM() && equation.HasRANS() && equation.RANS().Kind() == Physics::RANS::ModelKind::KOmegaSST &&
                                       equation.ACMParameters().kinematicViscosity > 0),
                                  "resolvedCellOmega requires viscous ACM SST");
            settings.numerics.reconstructionSolver.Validate();
            DNDS_check_throw_info(!settings.numerics.reconstructionSolver.UsesAMG() ||
                                      (settings.numerics.reconstruction == "variational" && settings.numerics.limiter != "LVR"),
                                  "AMG reconstruction requires variational reconstruction without LVR; LVR-AMG is deferred");
            DNDS_check_throw_info(settings.numerics.vrBoundaryValue == "physicalTrace" || settings.numerics.vrBoundaryValue == "physicalMirrored",
                                  "vrBoundaryValue must be physicalTrace or physicalMirrored");
            DNDS_check_throw_info(settings.numerics.firstLayerWallDistanceMethod == "cellCenter" ||
                                      settings.numerics.firstLayerWallDistanceMethod == "halfMaxNodal",
                                  "firstLayerWallDistanceMethod must be cellCenter or halfMaxNodal");
            DNDS_check_throw_info(settings.initialState.is_null() && settings.referenceState.is_null(),
                                  "resolve tagged physical inputs before constructing FiniteVolume directly");
            if (equation.HasRANS())
                DNDS_check_throw_info(std::isfinite(settings.numerics.wallDistanceFloor) && settings.numerics.wallDistanceFloor >= 0 &&
                                          (geometry.IsCartesian() || geometry.UnstructuredOwner()->HasNodeWallDist()),
                                      "RANS FV requires a wall-distance source and a finite nonnegative wallDistanceFloor");
            settings.numerics.limitedVR.Validate();
            DNDS_check_throw_info(!NumericsSettings::IsP1OnlyLimiter(settings.numerics.limiter) ||
                                      settings.numerics.reconstruction == "gradient" ||
                                      (equation.HasRANS() && settings.numerics.UsesRANSGradientLimiterAlias()),
                                  "Barth and WBAP_Barth require direct gradient reconstruction or a variational RANS P1 overlay");
            DNDS_check_throw_info(settings.numerics.limiter != "WBAP" ||
                                      settings.numerics.reconstruction != "constant",
                                  "WBAP needs gradient or variational reconstruction");
            DNDS_check_throw_info(!equation.HasMixture() || settings.numerics.limiter != "LVR",
                                  "mixture LVR policy is not connected yet");
            DNDS_check_throw_info(!equation.IsACM() || settings.numerics.limiter != "LVR" || !settings.numerics.limitedVR.Active(),
                                  "the active Cauchy LVR physical policy requires a compressible equation");
            DNDS_check_throw_info(settings.numerics.limiter != "LVR" || (settings.numerics.reconstruction == "variational" && settings.numerics.cfv.maxOrder >= 2),
                                  "LVR requires degree2/3 variational reconstruction");
            DNDS_check_throw_info(settings.numerics.viscousGradient == "primitive" || settings.numerics.viscousGradient == "polynomial",
                                  "unknown Cauchy viscous gradient scheme");
        }

        /// Membership and provider choices must agree before any slot may
        /// construct a route. Exclude local counts, device ordinals and BC
        /// tables. The stencil phase checks the exact used zones separately.
        MPI::GroupDescription Schedule(const MPIInfo &control) const
        {
            const auto &geometry = input.geometry;
            const MPIInfo group(geometry.Communicator());
            const auto &settings = input.settings;
            const auto &n = settings.numerics;
            const auto move = input.redistribution;
            const auto description = Json::array({MPI::ControlRanks(group.comm, group.size, control.comm),
                                                  geometry.IsCartesian(), geometry.Dimension(), bool(geometry.Activity()),
                                                  bool(input.preparedMetrics), bool(input.preparedReconstruction),
                                                  move ? int(move->policy) : -1, move ? int(move->context.device.space) : -1,
                                                  settings.implicit.collectiveChecks, settings.implicit.nIterCellSmoothScale,
                                                  input.equation.IsACM(), input.equation.HasRANS(), input.equation.HasMixture(),
                                                  settings.equation.source == "chemical", settings.execution.device == "cpu",
                                                  n.reconstruction == "variational", n.limiter == "LVR" && n.limitedVR.Active(),
                                                  n.resolvedCellOmega, n.firstLayerCenterWallDistance, n.wallModel.search.enabled,
                                                  !n.wallModel.archive.empty(), settings.immersedWall.Reconstructed(), settings.immersedWall.Stationary()});
            return {group.size, group.rank == 0, description.dump()};
        }

        using TreeMetrics = CFV::Detail::CartesianMetricPreparation;
        using TreeOperators = CFV::Detail::CartesianOperatorPreparation;

        /// Local setup only. Preserve an existing moving support, which may
        /// contain cells beyond the active rows of the current stage.
        DNDS_LOCAL_OPERATOR void PrepareCartesian(std::optional<TreeMetrics::Input> &slot)
        {
            auto &geometry = input.geometry;
            if (input.settings.immersedWall.Reconstructed())
                immersed = ImmersedWall::PrepareConstraints(geometry, input.settings);
            if (input.preparedMetrics)
                return;
            const auto request = input.redistribution;
            auto options = request ? TreeMetrics::RecutOptions(request->source.Metrics(), request->transfer)
                                   : FiniteVolume::Data::PrepareMetricOptions(geometry, input.settings, input.equation, input.progress, immersed.constraints);
            geometry.VisitSource([&](const auto &source)
                                 {
                using Source = std::decay_t<decltype(source)>;
                if constexpr (!std::is_same_v<Source, ssp<Geom::UnstructuredMesh>>)
                {
                    constexpr int dim = std::is_same_v<Source, CartesianDomainSource<2>> ? 2 : 3;
                    if (!request) options.cartesianNumbering = source.numbering;
                    slot.emplace(TreeMetrics::Input{TreeMetrics::Geometry<dim>{source.space, source.solid}, std::move(options), input.seconds});
                } });
        }

        DNDS_LOCAL_OPERATOR TreeOperators::Input CartesianOperators()
        {
            const auto &settings = input.settings;
            const auto &metrics = input.preparedMetrics.value();
            input.geometry = input.geometry.WithCartesianNumbering(metrics.CartesianNumbering());
            TreeOperators::Input result{metrics, FiniteVolume::Data::GradientMethodFor(settings), 1e-13,
                                        settings.numerics.leastSquares, FiniteVolume::Data::GradientExtrapolatedZones(settings),
                                        input.progress, input.seconds};
            if (input.preparedReconstruction || settings.numerics.reconstruction != "variational")
                return result;
            if (const auto request = input.redistribution)
            {
                const auto &old = request->source._data->reconstruction;
                DNDS_check_throw_info(old, "missing Cartesian VR rebuild source");
                old->Validate();
                result.vr.emplace(TreeOperators::VR{old->Settings(), old->Capabilities(), settings.execution.device == "cpu", std::ref(request->transfer)});
            }
            else
                result.vr.emplace(TreeOperators::VR{settings.numerics.cfv, FiniteVolume::Data::SweepCapabilities(settings),
                                                    FiniteVolume::Data::PackSweepMatrices(settings)});
            return result;
        }

        void PrepareUnstructured(OptionalRef<std::optional<CFV::Detail::CellSmoothScalePreparation>> pending)
        {
            auto &geometry = input.geometry;
            if (const auto request = input.redistribution)
            {
                if (pending)
                    pending->emplace(request->source.Metrics(), request->transfer, input.seconds,
                                     request->policy != CFV::DerivedDataPolicy::Rebuild);
                else
                    input.preparedMetrics.emplace(request->source.Metrics().Redistribute(request->transfer, request->policy));
            }
            if (pending && !input.preparedMetrics && !*pending)
            {
                auto options = FiniteVolume::Data::PrepareMetricOptions(geometry, input.settings, input.equation, input.progress, immersed.constraints);
                pending->emplace(geometry.UnstructuredOwner(), std::move(options), input.seconds);
            }
            if (!pending || !*pending)
                PrepareOperators();
        }

        /// All unstructured slots enter the common VR provider. The old
        /// plan is an optional export source only for the migrate policy.
        void PrepareSweep(std::optional<CFV::Detail::ReconstructionPreparation::Input> &slot)
        {
            const auto &settings = input.settings;
            if (input.preparedReconstruction || settings.numerics.reconstruction != "variational")
                return;
            if (const auto request = input.redistribution)
            {
                const auto &old = request->source._data->reconstruction;
                DNDS_check_throw_info(old, "missing VR migration source");
                old->Validate();
                slot.emplace(CFV::Detail::ReconstructionPreparation::Input{
                    *input.preparedMetrics, old->Settings(), old->Capabilities(), input.progress,
                    settings.execution.device == "cpu", std::ref(request->transfer), input.seconds});
                if (request->policy == CFV::DerivedDataPolicy::Migrate)
                    slot->migrationSource = std::cref(*old);
            }
            else
                slot.emplace(CFV::Detail::ReconstructionPreparation::Input{
                    *input.preparedMetrics, settings.numerics.cfv, FiniteVolume::Data::SweepCapabilities(settings),
                    input.progress, FiniteVolume::Data::PackSweepMatrices(settings), nullptr, input.seconds});
        }

        void PrepareOperators(std::optional<CFV::GradientPlan> gradient = {})
        {
            // Cartesian setup supplied both gradient and optional VR. Only
            // unstructured migration can still import a reconstruction cache.
            if (const auto request = input.redistribution; request && !input.geometry.IsCartesian() && !input.preparedReconstruction)
                if (const auto &reconstruction = request->source._data->reconstruction)
                    input.preparedReconstruction.emplace(reconstruction->Redistribute(*input.preparedMetrics, request->transfer,
                                                                                      request->policy, input.progress,
                                                                                      input.settings.execution.device == "cpu"));
            data = std::make_shared<FiniteVolume::Data>(std::move(input.geometry), std::move(input.settings),
                                                        input.equation, std::move(operators), input.progress, std::move(input.preparedMetrics), std::move(input.preparedReconstruction),
                                                        immersed.constraints, std::move(gradient));
        }

        void Finish(OptionalRef<CFV::Detail::ParentColumns> columns)
        {
            const auto &settings = data->settings;
            const auto &equation = data->equation;
            const auto &progress = input.progress;
            const auto request = input.redistribution;
            const auto *source = request && request->policy == CFV::DerivedDataPolicy::Migrate ? &request->source : nullptr;
            auto *transfer = request ? &request->transfer : nullptr;
            const bool limitedVR = settings.numerics.limiter == "LVR" && settings.numerics.limitedVR.Active();
            {
                auto setupStage = progress.Stage("FV/source-quadrature");
                if (source && source->_data->quadrature.volumeSampling)
                {
                    if (columns)
                        columns->Assign(transfer->Cells());
                    data->quadrature.volumeSampling.emplace(data->metrics, *data->reconstruction,
                                                            settings.numerics.RHSIntegrationOrder(), equation.HasRANS() ? 1 : 0,
                                                            std::cref(*source->_data->quadrature.volumeSampling), std::ref(*transfer), columns);
                }
                else if (transfer)
                    transfer->Record("CFV/sampling/volumeBasis", 0, false, "operator rebuild policy or absent cache");
                data->BuildSourceQuadrature();
            }
            if (!equation.IsACM())
            {
                auto setupStage = progress.Stage("FV/positivity-quadrature");
                data->BuildPositivityQuadrature(limitedVR);
            }
            data->stencil.Freeze(data->metrics);
            if (settings.immersedWall.Reconstructed())
            {
                auto stage = progress.Stage("FV/immersed-reconstruction");
                data->shiftedWallSites.emplace(ImmersedWall::PrepareFaceSites(FiniteVolume(data), *immersed.constraints));
                if (equation.HasRANS())
                    data->shiftedWallCenters.emplace(settings.numerics.reconstruction == "variational"
                                                         ? ImmersedWall::PrepareFaceSites(FiniteVolume(data), *immersed.constraints, true)
                                                         : *data->shiftedWallSites);
                if (immersed.cache)
                {
                    const auto [evaluated, reused] = immersed.Counts();
                    auto projections = progress.Stage("FV/IBM-projection-reuse", fmt::format("local evaluated {}, reused {}", evaluated, reused));
                    immersed.cache.reset();
                }
                data->immersedObservations = std::make_shared<ImmersedObservations>(FiniteVolume(data));
                if (settings.numerics.wallModel.search.enabled)
                    data->immersedColumns = std::make_shared<ImmersedColumnPlan>(ImmersedColumnPlan::Prepare(FiniteVolume(data)));
            }
            if (limitedVR)
            {
                auto setupStage = progress.Stage("FV/limited-VR");
                data->limitedVRGeometry = std::make_shared<FiniteVolume::LimitedVRGeometry>(*data);
            }
            if (data->settings.execution.device == "cpu")
                data->PrepareWallColumns({});
        }
    };

    std::vector<std::optional<FiniteVolume>> FiniteVolumePreparation::Build(
        const MPIInfo &control, std::vector<std::optional<Input>> inputs)
    {
        return BuildImpl(control, std::move(inputs), {});
    }

    std::vector<std::optional<FiniteVolume>> FiniteVolumePreparation::Build(
        const R::CommunicationContext &control, RankExecution &rank, std::vector<std::optional<Input>> inputs)
    {
        return BuildImpl(MPIInfo(control.Communicator()), std::move(inputs), Execution{control, rank});
    }

    std::vector<std::optional<FiniteVolume>> FiniteVolumePreparation::BuildImpl(
        const MPIInfo &control, std::vector<std::optional<Input>> inputs, std::optional<Execution> execution)
    {
        // Even an idle control rank must follow the same outer schedule.
        // The provider description exchange itself requires a common extent.
        const int count = inputs.size() <= size_t(INT_MAX / 4) ? int(inputs.size()) : -1;
        const int grouped = execution.has_value();
        const bool hasTree = std::any_of(inputs.begin(), inputs.end(), [](const auto &input)
                                         { return input && input->geometry.IsCartesian(); });
        const bool imports = execution && std::any_of(inputs.begin(), inputs.end(), [](const auto &input)
                                                      { return input && input->redistribution && input->redistribution->policy == CFV::DerivedDataPolicy::Migrate &&
                                                               !input->geometry.IsCartesian(); });
        std::array<int, 6> extent{count, -count, grouped, -grouped, int(!hasTree), int(!imports)};
        MPI::AllreduceInPlace<MPI::Reduction::Min>(extent, control.comm);
        DNDS_check_throw_info(extent[0] >= 0 && extent[0] == -extent[1] && extent[2] == -extent[3],
                              "inconsistent finite-volume preparation slots or execution mode");
        std::vector<MPI::GroupDescription> descriptions;
        std::vector<std::optional<Candidate>> slots;
        std::vector<std::optional<CFV::Detail::CellSmoothScalePreparation>> scales;
        std::vector<CFV::Detail::ParentColumns> volumeColumns;
        std::vector<size_t> members, cartesian, unstructured;
        std::vector<std::optional<BoundaryUsage>> usage;
        std::vector<std::optional<FiniteVolume>> plans;
        MPI::LocalStage(control, [&]
                        {
            descriptions.resize(inputs.size());
            slots.resize(inputs.size());
            if (!extent[5]) volumeColumns.resize(inputs.size());
            if (execution)
                scales.resize(inputs.size());
            usage.resize(inputs.size());
            plans.resize(inputs.size());
            for(size_t i=0;i<inputs.size();++i)
                if(auto &input=inputs[i])
                {
                    auto &candidate = slots[i].emplace(*input);
                    candidate.Validate();
                    input->settings = ResolveSweepOrdering(std::move(input->settings));
                    descriptions[i] = candidate.Schedule(control);
                    members.push_back(i);
                    (input->geometry.IsCartesian() ? cartesian : unstructured).push_back(i);
                } }, "invalid finite-volume setup on another rank");
        MPI::AgreeGroupDescriptions(control, descriptions);
        descriptions.clear();

        // All Cartesian slots share metric, numerical halo and template
        // admission. A rank without any Cartesian member still attends.
        if (!extent[4])
        {
            std::vector<std::optional<Candidate::TreeMetrics::Input>> trees;
            std::vector<std::optional<Candidate::TreeOperators::Input>> requests;
            std::shared_ptr<R::CommunicationContext> context;
            MPI::LocalStage(control, [&]
                            {
                if (execution) context = std::make_shared<R::CommunicationContext>(execution->control);
                trees.resize(inputs.size());
                requests.resize(inputs.size());
                for (auto i : cartesian)
                {
                    const auto started = MPI_Wtime();
                    slots[i]->PrepareCartesian(trees[i]);
                    if (auto elapsed = inputs[i]->seconds) *elapsed += MPI_Wtime() - started;
                } }, "Cartesian FV setup failed on another rank");
            auto metrics = Candidate::TreeMetrics::Build(control, std::move(trees), std::move(context));
            MPI::LocalStage(control, [&]
                            {
                for (auto i : cartesian)
                {
                    if (metrics[i]) inputs[i]->preparedMetrics = std::move(metrics[i]);
                    requests[i].emplace(slots[i]->CartesianOperators());
                } }, "Cartesian FV operator inputs failed on another rank");
            auto prepared = Candidate::TreeOperators::Build(control, requests);
            MPI::LocalStage(control, [&]
                            {
                for (auto i : cartesian)
                {
                    const auto started = MPI_Wtime();
                    auto &operators = prepared[i].value();
                    if (operators.reconstruction)
                        inputs[i]->preparedReconstruction = std::move(operators.reconstruction);
                    slots[i]->PrepareOperators(std::move(operators.gradient));
                    if (auto elapsed = inputs[i]->seconds) *elapsed += MPI_Wtime() - started;
                } }, "Cartesian FV assembly failed on another rank");
        }

        Geom::Setup::PrepareGroups(control, unstructured, [&](size_t i)
                                   {
            const auto started = MPI_Wtime();
            OptionalRef<std::optional<CFV::Detail::CellSmoothScalePreparation>> pending;
            if(execution) pending = std::ref(scales[i]);
            slots[i]->PrepareUnstructured(pending);
            if (auto elapsed = inputs[i]->seconds) *elapsed += MPI_Wtime() - started; }, "finite-volume metrics failed on another group");

        // Unstructured plans stay private until their common last
        // dependency round. Reconstruction and gradients see final metrics.
        if (execution && CFV::Detail::CellSmoothScalePreparation::Finalize(
                             execution->control, execution->rank.Engine(), execution->rank.Communication(), scales))
        {
            std::vector<std::optional<CFV::Detail::ReconstructionPreparation::Input>> sweeps;
            MPI::LocalStage(control, [&]
                            {
                sweeps.resize(inputs.size());
                for (auto i : unstructured)
                    if (scales[i])
                    {
                        inputs[i]->preparedMetrics.emplace(std::move(*scales[i]).Release());
                        slots[i]->PrepareSweep(sweeps[i]);
                    } }, "invalid reconstruction source on another rank");
            auto reconstruction = CFV::Detail::ReconstructionPreparation::Build(control, sweeps);
            Geom::Setup::PrepareGroups(control, unstructured, [&](size_t i)
                                       {
                if (!scales[i]) return;
                const auto started = MPI_Wtime();
                if (reconstruction[i])
                    inputs[i]->preparedReconstruction = std::move(reconstruction[i]);
                slots[i]->PrepareOperators();
                if (auto elapsed = inputs[i]->seconds) *elapsed += MPI_Wtime() - started; }, "finite-volume reconstruction failed on another group");
        }

        MPI::LocalStage(control, [&]
                        {
            for(auto i:members)
            {
                const auto started = MPI_Wtime();
                auto &candidate=*slots[i];
                auto &data=*candidate.data;
                auto setupStage=candidate.input.progress.Stage("FV/stencil");
                // Only the standalone FV entry can lack a supplied worker.
                if(data.settings.execution.communicationExecution=="worker")
                {
                    auto &worker=candidate.input.worker;
                    data.communicationWorker=worker ? std::move(worker) : std::make_shared<Runtime::CommunicationWorker>();
                }
                data.BuildStencil(MPIInfo(data.metrics.Communicator()).rank);
                usage[i].emplace(BoundaryUsage{data.boundary,data.boundaryZones,bool(data.geometry.Activity())});
                if (auto elapsed = inputs[i]->seconds) *elapsed += MPI_Wtime() - started;
            } }, "finite-volume stencil failed on another rank");
        const auto anchors = AdmitBoundaries(control, usage);
        Geom::Setup::PrepareGroups(control, members, [&](size_t i)
                                   {
            slots[i]->data->hasPressureBoundary=anchors[i];
            const auto started = MPI_Wtime();
            OptionalRef<CFV::Detail::ParentColumns> columns;
            if (!extent[5] && !slots[i]->data->metrics.IsCartesian())
                columns = std::ref(volumeColumns[i]);
            slots[i]->Finish(columns);
            if (auto elapsed = inputs[i]->seconds) *elapsed += MPI_Wtime() - started; }, "finite-volume operator preparation failed on another group");
        if (!extent[5])
            CFV::Detail::ParentColumns::Exchange(control, volumeColumns);

        MPI::LocalStage(control, [&]
                        {
            for(auto i:members)
            {
                const auto started = MPI_Wtime();
                FiniteVolume fv(std::move(slots[i]->data));
                if(fv.Equation().HasRANS()) fv.BuildRANSWallFunctionTargets();
                plans[i].emplace(std::move(fv));
                if (auto elapsed = inputs[i]->seconds) *elapsed += MPI_Wtime() - started;
            } }, "RANS wall-function target setup failed on another rank");
        return plans;
    }
    const CFV::FiniteVolumePlan &FiniteVolume::Metrics() const { return _data->metrics; }
    const NumericalReductions &FiniteVolume::Reductions() const { return _data->reductions; }
    R::TransferBinding FiniteVolume::BindHalo(CFV::FVField &field) const { return _data->BindHalo(field); }
    const EquationSystem &FiniteVolume::Equation() const { return _data->equation; }
    const DomainSettings &FiniteVolume::Settings() const { return _data->settings; }
    bool FiniteVolume::HasPressureBoundary() const { return _data->hasPressureBoundary; }
    bool FiniteVolume::IsPressureAnchorZone(int zone) const
    {
        const auto kind = _data->boundary.At(zone).kind;
        return kind == BoundaryKind::PressureOutlet || kind == BoundaryKind::Farfield;
    }
    OptionalRef<const CFV::VariationalReconstructionPlan> FiniteVolume::PolynomialReconstruction() const
    {
        return _data->reconstruction ? OptionalRef<const CFV::VariationalReconstructionPlan>(*_data->reconstruction)
                                     : OptionalRef<const CFV::VariationalReconstructionPlan>();
    }
    const PreparedDomainGeometry &FiniteVolume::PreparedGeometry() const { return _data->geometry; }
    const Geom::UnstructuredMesh &FiniteVolume::Mesh() const { return *_data->geometry.UnstructuredOwner(); }
    Geom::MeshReadAccess FiniteVolume::AcquireMeshRead(Geom::MeshReadRequirements requirements) const
    {
        Metrics().Validate();
        return _data->geometry.UnstructuredOwner()->AcquireRead(requirements);
    }
    const RigidMotion &FiniteVolume::Motion() const { return _data->motion; }

    Json FiniteVolume::ReconstructionMetadata() const
    {
        index components = 0;
        Json blocks = Json::array();
        for (const auto &block : _data->equation.Schema().blocks)
        {
            components += index(block.components.size());
            blocks.push_back({{"name", block.name}, {"components", block.components.size()}});
        }
        return {{"dimension", Metrics().Dimension()},
                {"family", _data->settings.numerics.reconstruction},
                {"coefficient_dofs", _data->reconstruction ? _data->reconstruction->NRecDOF() : 0},
                {"components", components},
                {"blocks", std::move(blocks)},
                {"coefficient_role", "unlimitedGuess"},
                {"cfv", _data->settings.numerics.cfv}};
    }
    void FiniteVolume::Initialize(EquationDofs &state, const FlowProfileSettings &profile, const FlowState &primitive) const
    {
        Metrics().Communication()->LocalStage([&]
                                              { InitializeLocal(state, profile, primitive); });
    }
    void FiniteVolume::InitializeLocal(EquationDofs &state, const FlowProfileSettings &profile, const FlowState &primitive) const
    {
        state.RequireSchema(_data->equation.Schema());
        DNDS_check_throw_info(!_data->equation.HasMixture() && !_data->equation.HasRANS() && state.ComponentNumber() == 5,
                              "analytic flow-profile initialization currently requires a pure flow5 equation");
        DNDS_check_throw_info(Device() == R::Device::Host() && state.Device() == Device() &&
                                  state.Space().Same(Metrics().Space()),
                              "flow profile initialization requires matching host geometry and state");
        const auto frame = _data->motion.At(0);
        if (_data->geometry.IsCartesian())
        {
            const auto baseline = frame.LocalState(_data->equation.Gas().Conservative(primitive));
            DNDS_check_throw_info(_data->equation.Gas().Admissible(baseline), "flow profile baseline is not admissible");
            constexpr int order = Geom::Elem::INT_ORDER_MAX;
            const auto prepared = Metrics().WithCellQuadratures({{order, false, true, true}});
            const auto quadrature = prepared.AcquireVolumeQuadratureRead(order);
            auto write = state.WriteOwned();
            const auto flow = write.Block("flow");
            quadrature.VisitTyped([&](const auto &rule)
                                  { RequireNumericalSuccess(CPU::InitializeFlowProfile(rule, flow, profile, primitive, _data->equation.Gas(), frame), "flow profile initialization"); });
        }
        else
        {
            auto meshRead = _data->geometry.UnstructuredOwner()->AcquireRead(Geom::MeshReadRequirements::CellFlux());
            const auto mesh = meshRead.HostView();
            auto write = state.WriteOwned();
            const auto flow = write.Block("flow");
            RequireNumericalSuccess(CPU::InitializeFlowProfile(mesh, flow, profile, primitive, _data->equation.Gas(), frame), "flow profile initialization");
        }
    }
    std::array<FlowState, 3> FiniteVolume::Error(const EquationDofs &state, const FlowProfileSettings &profile, const FlowState &primitive, real time,
                                                 std::optional<R::ExecutionStream> stream) const
    {
        auto engine = stream ? stream->LockEngine() : R::EagerEngine{};
        const auto lane = stream ? *stream : engine.CreateCPUStream();
        std::optional<FlowErrorOperator> operation;
        Metrics().Communication()->LocalStage([&]
                                              { operation.emplace(*this, lane.Context()); });
        return operation->Evaluate(engine, lane, state, profile, primitive, time);
    }
    void FiniteVolume::ApplyResolvedCellOmega(R::EagerEngine &engine, const R::ExecutionStream &stream, EquationDofs &candidate) const
    {
        if (!_data->settings.numerics.resolvedCellOmega || _data->hasModeledWallFunction)
            return;
        const auto &cells = _data->metrics.WallDistance()->FirstLayerCells();
        if (!cells.RowCount())
            return;
        const auto block = candidate.LocateBlock("rans");
        const index column = block.firstComponent + 1;
        const real coefficient = (6.0 / 0.075) * _data->equation.ACMParameters().kinematicViscosity;
        R::SubmitArrays(engine, stream, [column, coefficient](R::ExecutionContext context, auto selected, auto state)
                        {
                            if (context.device == R::Device::Host())
                                for (index i = 0; i < selected.RowCount(); ++i)
                                {
                                    const auto cell = selected(i, 0);
                                    state(cell.cell, column) = coefficient / sqr(cell.distance);
                                }
#ifdef DNDS_USE_CUDA
                            else
                                CUDA::SetResolvedCellOmega(context, selected, state, column, coefficient);
#endif
                        },
                        R::ReadAs<R::FixedRows<1>>(cells), R::ReadWriteAs<R::UniformTableRows>(candidate.PhysicalField(block.physicalField).Owned()));
    }
    void FiniteVolume::BuildRANSWallFunctionTargets()
    {
        if (!_data->equation.HasRANS())
            return;
        const bool legacyResolved = _data->settings.numerics.resolvedCellOmega;
        const auto kind = _data->equation.RANS().Kind();
        const bool sst = kind == Physics::RANS::ModelKind::KOmegaSST;
        _data->hasModeledWallFunction = false;
        _data->wallProjectionColumns = 0;
        for (const auto &condition : _data->boundaryConditions)
            _data->hasModeledWallFunction = _data->hasModeledWallFunction ||
                                            condition.wallFunction == WallFunctionKind::NicholsNelson ||
                                            (condition.wallFunction == WallFunctionKind::AllmarasKnopp && sst);
        // Preserve the historical first-layer-cell selector and arithmetic
        // exactly when only the resolved omega option is active.
        if (!_data->hasModeledWallFunction)
            return;

        struct Candidate
        {
            index cell = -1;
            real distance = 0;
            std::array<real, 3> point{}, normal{};
            int zone = 0;
        };
        std::map<index, Candidate> selected;
        auto faceRead = ReadBoundaryFaces();
        const auto faces = faceRead.View<R::FixedRows<1>>();
        const auto metricRead = _data->metrics.AcquireRead();
        metricRead.VisitTyped([&](const auto &view)
                              {
            for (index i = 0; i < faces.RowCount(); ++i)
            {
                const auto face = faces(i, 0);
                if (face.interface)
                    continue;
                const auto &condition = _data->boundary.At(face.zone);
                if (condition.kind != BoundaryKind::NoSlipWall ||
                    (condition.wallFunction == WallFunctionKind::AllmarasKnopp && !sst) ||
                    (condition.wallFunction == WallFunctionKind::Resolved && !legacyResolved))
                    continue;
                const index cell = index(face.cell);
                const auto center = view.GetCellCent(cell);
                real signedDistance = 0;
                for (int d = 0; d < 3; ++d)
                    signedDistance += (center[d] - face.point[d]) * face.normal[d];
                const real distance = std::abs(signedDistance);
                DNDS_check_throw_info(std::isfinite(distance) && distance > 0,
                                      "wall-function first-cell normal distance is invalid");
                Candidate row{cell, distance, {face.point[0], face.point[1], face.point[2]},
                              {face.normal[0], face.normal[1], face.normal[2]}, face.zone};
                const auto found = selected.find(cell);
                const auto lexicographicallyBefore = [&](const Candidate &old)
                {
                    if (face.zone != old.zone)
                        return face.zone < old.zone;
                    for (int d = 0; d < 3; ++d)
                        if (face.point[d] != old.point[d])
                            return face.point[d] < old.point[d];
                    return false;
                };
                if (found == selected.end() || distance < found->second.distance ||
                    (distance == found->second.distance && lexicographicallyBefore(found->second)))
                    selected[cell] = row;
            } });
        std::vector<uint8_t> constraintMasks(size_t(_data->metrics.Space().OwnedRows()), 0);
        std::vector<FiniteVolumeDetail::RANSWallProjectionRow> projectionRows;
        projectionRows.reserve(selected.size());
        if (!selected.empty())
        {
            for (const auto &[cell, candidate] : selected)
            {
                const auto &condition = _data->boundary.At(candidate.zone);
                FiniteVolumeDetail::RANSWallProjectionRow row{};
                row.cell = candidate.cell;
                row.distance = candidate.distance;
                row.wallTemperature = condition.temperature;
                row.law = condition.wallFunction;
                row.point = candidate.point;
                row.normal = candidate.normal;
                row.isothermal = condition.isothermal;
                row.wallMovesWithMesh = condition.wallMovesWithMesh;
                for (int d = 0; d < 3; ++d)
                    row.velocity[d] = condition.velocity[d];
                projectionRows.push_back(row);
                // Legacy resolved omega is projected but has no modeled-wall defect mask.
                _data->wallProjectionColumns |= FiniteVolumeDetail::WallProjectionColumns(row.law, sst, legacyResolved);
                constraintMasks[size_t(cell)] = FiniteVolumeDetail::WallProjectionColumns(row.law, sst, false);
            }
        }
        _data->preparedRANSWallTargets = R::Array<FiniteVolumeDetail::RANSWallProjectionRow>(
            R::RowLayout::Dense(index(projectionRows.size()), 1));
        if (!projectionRows.empty())
        {
            auto write = _data->preparedRANSWallTargets.Write();
            const auto rows = write.View<R::FixedRows<1>>();
            for (index i = 0; i < index(projectionRows.size()); ++i)
                rows(i, 0) = projectionRows[size_t(i)];
        }
        _data->preparedRANSWallTargets.SetName("Cauchy/RANS/wallFunctionTargets", DNDS_ALLOCATION_SITE());
        const bool hasConstraint = std::any_of(constraintMasks.begin(), constraintMasks.end(), [](uint8_t bits)
                                               { return bits != 0; });
        if (hasConstraint)
            _data->wallFunctionConstraintMasks = R::MetadataBuffer<uint8_t>(constraintMasks);
    }
    const R::MetadataBuffer<uint8_t> &FiniteVolume::WallFunctionConstraintMasks() const
    {
        return _data->wallFunctionConstraintMasks;
    }
    bool FiniteVolume::HasRANSWallFunctionTargets() const
    {
        return _data->preparedRANSWallTargets.RowCount() != 0;
    }
    void FiniteVolume::ApplyRANSWallFunction(R::EagerEngine &engine, const R::ExecutionStream &stream,
                                             EquationDofs &state, real time, uint8_t columns) const
    {
        if (!(columns & _data->wallProjectionColumns))
            return;
        DNDS_check_throw_info(std::isfinite(time), "wall-function projection time is nonfinite");
        const auto flow = state.LocateBlock("flow");
        const auto rans = state.LocateBlock("rans");
        const bool sst = _data->equation.RANS().Kind() == Physics::RANS::ModelKind::KOmegaSST;
        const bool sa = _data->equation.RANS().Kind() == Physics::RANS::ModelKind::SA;
        DNDS_check_throw_info(sst || sa, "first-cell wall functions require SA or SST");
        FiniteVolumeDetail::RANSWallProjectionParameters parameters{};
        parameters.acm = _data->equation.IsACM();
        parameters.sst = sst;
        parameters.columns = columns;
        parameters.legacyOmega = _data->settings.numerics.resolvedCellOmega;
        parameters.frame = Motion().At(time).KernelParameters();
        parameters.flowFirst = flow.firstComponent;
        parameters.ransFirst = rans.firstComponent;
        parameters.viscosityReference = _data->equation.RANS().Settings().viscosityReference;
        if (parameters.acm)
            parameters.acmKinematicViscosity = _data->equation.ACMParameters().kinematicViscosity;
        else
            parameters.gas = _data->equation.Gas();
        if (flow.physicalField == rans.physicalField)
        {
            auto &field = state.PhysicalField(flow.physicalField).Owned();
            R::SubmitArrays(engine, stream, [parameters](R::ExecutionContext context, auto selected, auto state)
                            {
                                if (context.device == R::Device::Host())
                                    for (index i = 0; i < selected.RowCount(); ++i)
                                        FiniteVolumeDetail::ProjectRANSWallTarget(selected(i, 0), parameters, state.ConstView(), state);
#ifdef DNDS_USE_CUDA
                                else
                                    CUDA::ApplyRANSWallFunction(context, selected, state.ConstView(), state, parameters);
#endif
                            },
                            R::ReadAs<R::FixedRows<1>>(_data->preparedRANSWallTargets), R::ReadWriteAs<R::UniformTableRows>(field));
        }
        else
        {
            auto &flowField = state.PhysicalField(flow.physicalField).Owned();
            auto &ransField = state.PhysicalField(rans.physicalField).Owned();
            R::SubmitArrays(engine, stream, [parameters](R::ExecutionContext context, auto selected, auto flow, auto rans)
                            {
                                if (context.device == R::Device::Host())
                                    for (index i = 0; i < selected.RowCount(); ++i)
                                        FiniteVolumeDetail::ProjectRANSWallTarget(selected(i, 0), parameters, flow, rans);
#ifdef DNDS_USE_CUDA
                                else
                                    CUDA::ApplyRANSWallFunction(context, selected, flow, rans, parameters);
#endif
                            },
                            R::ReadAs<R::FixedRows<1>>(_data->preparedRANSWallTargets), R::ReadAs<R::UniformTableRows>(flowField), R::ReadWriteAs<R::UniformTableRows>(ransField));
        }
    }
    AdmissibilityPolicy FiniteVolume::PrepareAdmissibility(
        std::optional<Physics::Chemistry::ChemicalWorkerPool> workers) const
    {
        DNDS_check_throw_info(
            _data->equation.HasMixture() == bool(workers),
            "equation admissibility needs exactly its mixture worker pool");
        return AdmissibilityPolicy(
            _data->equation, _data->settings.numerics.densityFloor,
            _data->settings.numerics.temperatureFloor,
            _data->settings.numerics.sensibleEnergyFloor,
            _data->settings.numerics.pressureFloor,
            _data->equation.HasRANS()
                ? ResolveRANSStatePolicy(
                      _data->equation,
                      _data->settings.numerics.ransState)
                : RANSStateView{},
            workers ? workers->Acquire()
                    : Physics::Chemistry::ChemicalWorkerPool::Lease{});
    }
    const ThermalBounds &FiniteVolume::ThermalConstraints() const
    {
        return _data->FixedFlowThermalBounds();
    }
    bool FiniteVolume::Admissible(const EquationDofs &state) const
    {
        DNDS_check_throw_info(
            _data->defaultAdmissibility,
            "mixture finite-volume admissibility needs an explicitly prepared policy");
        return Admissible(state, *_data->defaultAdmissibility);
    }
    bool FiniteVolume::Admissible(
        const EquationDofs &state,
        const AdmissibilityPolicy &policy) const
    {
        state.RequireSchema(_data->equation.Schema());
        DNDS_check_throw_info(
            policy.PropertyKey() == _data->equation.PropertyKey(),
            "admissibility policy belongs to another equation material");
        const auto bounds = policy.View();
        DNDS_check_throw_info(
            bounds.thermal.components == state.ComponentNumber(),
            "admissibility policy and equation state widths differ");
        int valid = 1;
        Metrics().Communication()->LocalStage([&]
                                              {
            DNDS_check_throw_info(state.Device() == Device() && state.Space().Same(Metrics().Space()),
                                  "finite-volume admissibility state placement or row space differs");
            // Synchronous public convenience, sharing the same resident
            // acceptance operator as Domain. Only its scalar status crosses
            // to the controller; no device field is downloaded for CPU physics.
            Runtime::EagerEngine engine;
            Runtime::ExecutionStream stream;
            if (Device() == Runtime::Device::Host()) stream = engine.CreateCPUStream();
#ifdef DNDS_USE_CUDA
            else stream = engine.CreateStream(std::make_shared<Runtime::CUDALauncher>(Device().ordinal));
#else
            else DNDS_check_throw_info(false, "CUDA admissibility is not compiled");
#endif
            MeanStateCheck check(Metrics(), policy, stream.Context());
            valid = bool(check.Evaluate({engine, stream}, state)); });
        valid = Reductions().Value<R::Reduction::Min>(valid);
        return valid;
    }
}
