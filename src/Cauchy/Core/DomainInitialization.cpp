#include "Cauchy/Core/DomainInitialization.hpp"
#include "Cauchy/Core/Simulation.hpp"
#include "Cauchy/Core/PackedSums.hpp"
#include "Cauchy/Implicit/ACMPressureGauge.hpp"
#include "Cauchy/Implicit/NonlinearNormSum.hpp"
#include "Cauchy/Implicit/NonlinearOperators.hpp"
#include "Geom/Setup/PreparationBatch.hpp"

namespace DNDS::Cauchy
{
    namespace
    {
        bool MayNeedDatum(const DomainSettings &settings)
        {
            return !settings.connectedPressure && settings.equation.system == "incompressibleACM";
        }
    }
    void DomainInitialization::Standalone(Domain &domain, const Diagnostics::SetupProgress &progress)
    {
        const auto &fv = domain.Discretization();
        const auto &settings = fv.Settings();
        Complete(fv.Metrics().Communication()->WithPreflight(true), *domain._execution.Context().Rank(),
                 {{0, domain, progress, nullptr}}, {MPIInfo(fv.Metrics().Communicator()).size},
                 MayNeedDatum(settings), settings.execution.nonlinearReduction == "nccl");
    }

    std::unique_ptr<Domain> DomainInitialization::Prepare(const DomainConfig &definition, PreparedDomainGeometry geometry,
                                                          const TimeSettings &time, Diagnostics::SetupProgress progress,
                                                          std::shared_ptr<RankExecution> rank)
    {
        return std::unique_ptr<Domain>(new Domain(Domain::PendingSetup{}, definition.placement.name, std::move(geometry),
                                                  definition.settings, time, std::move(progress), std::move(rank)));
    }

    void DomainInitialization::Finish(const SimulationConfig &config, const DomainPlacement &placement, RankExecution &rank,
                                      const std::vector<std::unique_ptr<Domain>> &domains,
                                      const std::vector<std::optional<Diagnostics::SetupProgress>> &progress,
                                      std::vector<DomainSetupTimings> *timings)
    {
        std::vector<Input> local;
        std::vector<index> membership;
        bool gauges = false;
        for (const auto &definition : config.Domains())
        {
            membership.push_back(index(definition.placement.ranks.size()));
            gauges |= MayNeedDatum(definition.settings);
        }
        for (auto id : placement.LocalDomains())
            local.push_back({size_t(id), *domains.at(id), progress.empty() ? Diagnostics::SetupProgress{} : progress.at(id).value(),
                             timings ? &timings->at(id).domainSetup : nullptr});
        Complete(placement.ControlContext(), rank, local, membership, gauges,
                 config.Domains().front().settings.execution.nonlinearReduction == "nccl");
    }

    void DomainInitialization::Complete(const std::shared_ptr<Runtime::CommunicationContext> &control, RankExecution &rank,
                                        const std::vector<Input> &local, const std::vector<index> &membership, bool gauges, bool nccl)
    {
        struct Datum
        {
            const Input &input;
            NonlinearOperators arithmetic;
            std::shared_ptr<LocalNorm> integral;
            std::function<std::vector<real>()> read;
        };
        auto &engine = rank.Engine();
        const auto &lane = rank.Compute();
        // A standalone caller may supply rank-dependent policy values.
        // Pack each domain into a separate minimum/negative-minimum slot.
        constexpr index width = 16;
        std::vector<real> bounds(membership.size() * width, std::numeric_limits<real>::max());
        control->LocalStage([&]
                            {
            for(auto &input:local)
            {
                auto &d=input.domain;
                const auto &time=d._timeSettings;
                const auto &settings=d.Discretization().Settings();
                const auto &policy=time.positivity;
                policy.Validate();
                d._timePP=policy;
                d._timeCompressionPower=settings.implicit.positivity.compressionPower;
                auto *dst=bounds.data()+width*input.slot;
                for(real x : {real(policy.enabled),policy.relax,policy.scale,policy.increaseLimit,
                              real(d._timeCompressionPower),real(time.steady),real(MayNeedDatum(settings)),real(nccl)})
                {
                    *dst++=x;
                    *dst++=-x;
                }
            } }, "local time setup failed on another rank");
        NumericalReductions(control).Reduce<Runtime::Reduction::Min>(SpanView<real>{bounds.data(), index(bounds.size())});
        for (size_t j = 0; j < bounds.size(); j += 2)
            DNDS_check_throw_info(bounds[j] == -bounds[j + 1], "physical timestep policy differs between domain ranks");

        std::vector<Datum> data;
        std::optional<PackedSums> sums;
        if (gauges)
        {
            NumericalParticipants participants(control, local.empty() ? std::nullopt : std::optional(rank.Device()), nccl);
            if (participants.Participates())
            {
                std::vector<PackedSums::Slot> slots;
                for (auto count : membership)
                    slots.push_back({2, count});
                sums.emplace(participants, rank.Device(), std::move(slots));
            }
            std::vector<PackedSums::Contribution> contributions;
            control->LocalStage([&]
                                {
                for(const auto &input:local)
                {
                    auto &d=input.domain;
                    const auto &fv=d.Discretization();
                    // Connected components receive their own datum after
                    // receiver connectivity has been established.
                    if(!MayNeedDatum(fv.Settings()) || fv.HasPressureBoundary() || fv.HasInterfaces()) continue;
                    data.push_back({input,NonlinearOperators(fv.Metrics(),*d._problem.admissibility,lane.Context()),
                                    std::make_shared<LocalNorm>(2,rank.Device()),{}});
                    auto &record=data.back();
                    record.read=record.arithmetic.SubmitLocalPressure({engine,lane},d.Dofs(),record.integral);
                    contributions.push_back({input.slot,record.integral->Local()});
                } }, "initial pressure observation failed");
            // Control-only CUDA ranks must learn of any rejected numerical
            // membership before entering the following setup providers.
            Geom::Setup::PreparationFailures failure;
            try
            {
                if (sums)
                    sums->Combine(rank, contributions);
            }
            catch (...)
            {
                MPI::AbortIfSolverFailure("initial pressure batch failed");
                failure.Record();
            }
            failure.Agree(control, "initial pressure batch failed on another rank");
        }
        control->LocalStage([&]
                            {
            for(auto &record:data)
            {
                auto &d=record.input.domain;
                record.integral->Publish(sums->Read(record.input.slot));
                const auto value=record.read();
                DNDS_check_throw_info(value[1]>0 && std::isfinite(value[0]/value[1]),"invalid initial pressure gauge integral");
                const auto mean=value[0]/value[1];
                const auto &fv=d.Discretization();
                const auto target=fv.Settings().equation.acmPressureMean;
                d._state.pressureGauge=std::make_shared<real>(target.value_or(mean));
                if(target)
                {
                    NonlinearOperatorDetail::SubmitPressureOffset(engine,lane,d.Dofs(),*target-mean,fv.Metrics());
                    EquationDofOperations::Copy(engine,lane,d._state.trial,d.Dofs());
                }
            }
            for(auto &input:local)
            {
                auto &d=input.domain;
                const auto &fv=d.Discretization();
                if(fv.HasRANSWallFunctionTargets()) fv.ApplyRANSWallFunction(engine,lane,d.Dofs(),d._state.time);
                DNDS_check_throw_info(d.LocalAdmissible(d.Dofs()),"Cauchy initial means violate density or minimum-temperature internal-energy bounds");
                d.PrepareImplicit(fv.Settings(),d._timeSettings,MPIInfo(d.Communicator()).rank);
            } }, "a domain rejected its initial state");
        Geom::Setup::PrepareGroups(control, local, [](const Input &input)
                                   {
            auto &d=input.domain;
            const auto &settings=d.Discretization().Settings();
            const auto start=MPI_Wtime();
            auto stage=input.progress.Stage("implicit/setup");
            BindImplicit(d,settings);
            d.InitializeStatistics();
            if(input.seconds) *input.seconds+=MPI_Wtime()-start; }, "implicit setup failed on another rank");
    }
}
