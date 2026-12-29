#include "Cauchy/Implicit/NonlinearSolve.hpp"
#include "Cauchy/Config/ImplicitSchedule.hpp"
#include "Cauchy/Core/HistoryBatch.hpp"
#include "Cauchy/Core/ImmersedStageRate.hpp"
#include "Cauchy/Discretization/SpatialBatch.hpp"
#include "Cauchy/Implicit/CorrectionBatch.hpp"
#include "Cauchy/Core/LocalStage.hpp"
#include "Cauchy/Core/NumericalReductions.hpp"
#include "DNDS/Diagnostics/Timeline.hpp"
#include "Cauchy/Implicit/ResidualConvergence.hpp"

#include <algorithm>
#include <chrono>
#include <limits>
#include <type_traits>

namespace DNDS::Cauchy
{
    struct NonlinearSession::Data
    {
        enum class Phase
        {
            Idle,
            Updating,
            AwaitRankCorrection,
            Observing,
            AwaitObservation,
            ReadyForUpdate,
            AwaitFinish,
            Complete
        };
        ImplicitSettings settings;
        EquationSchema schema;
        int rank = 0, stage = 0;
        std::shared_ptr<const UpdatePolicy> policy;
        NonlinearProblem problem;
        NonlinearIterationReport report;
        BasicResidualConvergence<std::vector<real>> convergence;
        index limit = 0, nextIteration = 0, currentIteration = -1;
        index consecutiveReady = 0;
        real constraintRatio = 0;
        int nextCoupledStage = 0;
        bool localConverged = false, localTerminal = false, held = false, skipNextPseudoGrowth = false;
        bool groupedObservation = false;
        std::pair<index, real> reconstructionPositivity{0, 1};
        Phase phase = Phase::Idle;
        std::optional<NonlinearProgress> progress;
        std::chrono::steady_clock::time_point iterationStarted;

        Data(ImplicitSettings settingsIn, EquationSchema schemaIn, int rankIn,
             int stageIn, std::shared_ptr<const UpdatePolicy> policyIn,
             NonlinearProblem problemIn)
            : settings(std::move(settingsIn)), schema(std::move(schemaIn)),
              rank(rankIn), stage(stageIn), policy(std::move(policyIn)),
              problem(std::move(problemIn)), report(std::move(problem.initial)),
              convergence(settings, schema, [&]
                          {
                              index components = 0;
                              for (const auto &block : schema.blocks)
                                  components += index(block.components.size());
                              if (report.residual.empty())
                                  report.residual.assign(size_t(components), 0);
                              return report.residual; }())
        {
            (void)rank;
            limit = problem.control.correctionLimit < 0
                        ? settings.iterations
                        : problem.control.correctionLimit;
            if (problem.control.resume)
            {
                DNDS_check_throw_info(problem.control.state &&
                                          problem.control.state->schemaVersion == 1 &&
                                          problem.control.state->iteration >= 0 &&
                                          !problem.control.state->rejected,
                                      "nonlinear resume needs a valid live controller state");
                const auto &state = *problem.control.state;
                DNDS_check_throw_info(
                    state.stage == stage &&
                        state.residual.size() == report.residual.size() &&
                        state.initialResidual.size() == report.residual.size() &&
                        state.referenceResidual.size() == report.residual.size() &&
                        std::isfinite(state.pseudoCFL) && state.pseudoCFL > 0,
                    "nonlinear resume state differs from the active equation");
                report.iterations = state.iteration;
                consecutiveReady = state.consecutiveReady;
                held = consecutiveReady > 0;
                report.residual = state.residual;
                report.initialResidual = state.initialResidual;
                report.referenceResidual = state.referenceResidual;
                report.algebraicRateRMS = state.algebraicRateRMS;
                report.algebraicRateMaxima = state.algebraicRateMaxima;
                report.residualTargetRatio = state.residualTargetRatio;
                report.pseudoCFL = state.pseudoCFL;
                report.linearIterations = state.linearIterations;
                report.multigridCycles = state.multigridCycles;
                report.levelCorrections = state.levelCorrections;
                report.rhsLimited = state.rhsLimited;
                report.incrementLimited = state.incrementLimited;
                report.minimumRHSAlpha = state.minimumRHSAlpha;
                report.minimumIncrementAlpha = state.minimumIncrementAlpha;
                report.reconstructionIterations = state.reconstructionIterations;
                report.reconstructionRelativeUpdate = state.reconstructionRelativeUpdate;
                report.reconstructionUpdateMeasured = state.reconstructionUpdateMeasured;
                convergence.Restore(report.initialResidual,
                                    report.referenceResidual);
                nextIteration = state.iteration + 1;
                DNDS_check_throw_info(state.terminal || nextIteration <= limit,
                                      "restored nonlinear cursor exceeds its correction cap");
                if (state.terminal)
                {
                    report.converged = state.converged;
                    localConverged = state.converged;
                    localTerminal = true;
                    phase = Phase::Complete;
                }
            }
            else
            {
                report.pseudoCFL = problem.control.initialPseudoCFL == 0
                                       ? settings.pseudoCFL
                                       : problem.control.initialPseudoCFL;
                if (problem.control.state)
                {
                    auto &state = *problem.control.state;
                    state.stage = stage;
                    state.coupledStage = -1;
                    state.iteration = 0;
                    state.consecutiveReady = 0;
                    state.converged = state.terminal = state.capped =
                        state.rejected = false;
                    state.pseudoCFL = report.pseudoCFL;
                }
            }
        }

        /// Re-test the same reduced observation after steering. The reference
        /// norms and the algebraic-rate maxima stay at this iteration.
        void ClassifyObservation()
        {
            report.residualTargetRatio = std::max(convergence.TargetRatio(), constraintRatio);
            localConverged =
                currentIteration >= std::min(settings.minIterations, limit) &&
                (problem.reconstructionTolerance <= 0 ||
                 (report.reconstructionUpdateMeasured &&
                  report.reconstructionRelativeUpdate <= problem.reconstructionTolerance)) &&
                convergence.Accepted() && constraintRatio <= 1;
            localTerminal = localConverged || currentIteration >= limit;
        }

        /// Local readiness is a vote on stopping the group. Only after the
        /// vote fails do we decide who corrects in the continuing round.
        bool HoldOnContinuation(bool holdConverged) const
        {
            return currentIteration >= limit || consecutiveReady > 0 || (holdConverged && localConverged);
        }

        void SampleHistory()
        {
            if (problem.control.measureStateBounds)
                report.stateBounds = problem.control.measureStateBounds(currentIteration, localTerminal);
            if (problem.control.measureBoundaryFluxes)
                report.boundaryFluxes = problem.control.measureBoundaryFluxes(currentIteration, localTerminal);
        }

        void PublishState(NonlinearSolveState &state, bool terminal) const
        {
            state.iteration = currentIteration;
            state.consecutiveReady = consecutiveReady;
            state.converged = localConverged;
            state.terminal = terminal;
            state.capped = terminal && !localConverged;
            state.residual = report.residual;
            state.initialResidual = report.initialResidual;
            state.referenceResidual = report.referenceResidual;
            state.algebraicRateRMS = report.algebraicRateRMS;
            state.algebraicRateMaxima = report.algebraicRateMaxima;
            state.residualTargetRatio = report.residualTargetRatio;
            state.pseudoCFL = report.pseudoCFL;
            state.linearIterations = report.linearIterations;
            state.multigridCycles = report.multigridCycles;
            state.levelCorrections = report.levelCorrections;
            state.rhsLimited = report.rhsLimited;
            state.incrementLimited = report.incrementLimited;
            state.minimumRHSAlpha = report.minimumRHSAlpha;
            state.minimumIncrementAlpha = report.minimumIncrementAlpha;
            state.reconstructionIterations = report.reconstructionIterations;
            state.reconstructionRelativeUpdate =
                report.reconstructionRelativeUpdate;
            state.reconstructionUpdateMeasured =
                report.reconstructionUpdateMeasured;
        }
    };

    NonlinearSolveSetup::NonlinearSolveSetup(
        const ImplicitSettings &settings, EquationSchema schema, int rank,
        const std::string &policy,
        const UpdatePolicyRequirements &requirements)
        : settings(settings), schema(std::move(schema)), rank(rank),
          policy(UpdatePolicyRegistry::Resolve(policy, requirements))
    {
        DNDS_check_throw_info(rank >= 0,
                              "nonlinear solve needs a domain rank");
    }

    NonlinearSession NonlinearSession::Prepare(
        const NonlinearSolveSetup &setup, int stage, NonlinearProblem problem)
    {
        DNDS_check_throw_info(setup.policy, "nonlinear solve has no update policy");
        const auto &descriptor = setup.policy->Descriptor();
        problem.Validate(descriptor);
        return NonlinearSession(std::make_shared<NonlinearSession::Data>(
            setup.settings, setup.schema, setup.rank, stage, setup.policy,
            std::move(problem)));
    }

    void NonlinearSession::BeginIteration()
    {
        DNDS_check_throw_info(_data && _data->phase == Data::Phase::Idle,
                              "nonlinear session is not ready for another iteration");
        auto &data = *_data;
        data.currentIteration = data.nextIteration;
        data.nextCoupledStage = 0;
        data.localConverged = data.localTerminal = false;
        data.progress.reset();
        data.iterationStarted = std::chrono::steady_clock::now();
        data.phase = ObservationBeforeUpdate() ? Data::Phase::Observing
                                               : Data::Phase::Updating;
    }

    void NonlinearSession::AdvanceStage(int coupledStage)
    {
        DNDS_check_throw_info(_data &&
                                  (_data->phase == Data::Phase::Updating ||
                                   _data->phase == Data::Phase::AwaitRankCorrection ||
                                   _data->phase == Data::Phase::ReadyForUpdate) &&
                                  coupledStage == _data->nextCoupledStage &&
                                  coupledStage < CoupledStageNumber(),
                              "nonlinear coupled-stage update is out of order");
        auto &data = *_data;
        const TimelineScope timeline("Cauchy/NonlinearUpdate", data.currentIteration);
        const bool correcting = !data.held && (ObservationBeforeUpdate() || data.currentIteration > 0);
        if (data.phase == Data::Phase::AwaitRankCorrection)
            data.problem.finishCoupledLinear(coupledStage, data.report, correcting);
        else
            data.problem.advanceStage(coupledStage, data.report, correcting);
        ++data.nextCoupledStage;
        if (data.nextCoupledStage == CoupledStageNumber())
            data.phase = ObservationBeforeUpdate() ? Data::Phase::AwaitFinish
                                                   : Data::Phase::Observing;
        else
            data.phase = Data::Phase::Updating;
    }

    DomainLinearRows NonlinearSession::PrepareLinearRows()
    {
        DNDS_check_throw_info(_data, "nonlinear session was moved");
        auto &data = *_data;
        DNDS_check_throw_info(data.problem.prepareLinear && ObservationBeforeUpdate() &&
                                  data.phase == (data.held ? Data::Phase::AwaitFinish : Data::Phase::ReadyForUpdate),
                              "rank correction requires a completed ordinary stage observation");
        auto result = data.problem.prepareLinear(data.report, !data.held);
        data.phase = Data::Phase::AwaitFinish;
        return result;
    }

    DomainLinearRows NonlinearSession::PrepareCoupledRows(int coupledStage)
    {
        DNDS_check_throw_info(_data && !ObservationBeforeUpdate() && _data->phase == Data::Phase::Updating &&
                                  _data->currentIteration > 0 && coupledStage == _data->nextCoupledStage &&
                                  coupledStage < CoupledStageNumber() && _data->problem.prepareCoupledLinear &&
                                  _data->problem.finishCoupledLinear,
                              "rank correction requires a pending coupled stage");
        auto rows = _data->problem.prepareCoupledLinear(coupledStage, _data->report, !_data->held);
        _data->phase = Data::Phase::AwaitRankCorrection;
        return rows;
    }

    void NonlinearSession::SubmitObservation()
    {
        DNDS_check_throw_info(_data && _data->phase == Data::Phase::Observing,
                              "nonlinear residual submission is out of order");
        auto &data = *_data;
        const NonlinearDetail::PhaseTimer timer(data.problem.control.profile, NonlinearProfile::Residual);
        DNDS_check_throw_info(data.problem.evaluate && (!data.groupedObservation || data.problem.localEvaluation),
                              "this observation needs the simulation coordinator");
        data.problem.evaluate();
        if (data.problem.control.profile)
            ++data.problem.control.profile->residualEvaluations;
        data.phase = Data::Phase::AwaitObservation;
    }

    void NonlinearSession::Observe()
    {
        if (_data && _data->phase == Data::Phase::Observing)
            SubmitObservation();
        DNDS_check_throw_info(_data && _data->phase == Data::Phase::AwaitObservation,
                              "nonlinear residual observation is out of order");
        auto &data = *_data;
        {
            const TimelineScope timeline("Cauchy/Nonlinear/ObserveResidual");
            {
                const NonlinearDetail::PhaseTimer timer(
                    data.problem.control.profile, NonlinearProfile::Convergence);
                data.problem.measure(data.report.residual);
                std::tie(data.report.reconstructionIterations,
                         data.report.reconstructionRelativeUpdate) =
                    data.problem.reconstruction();
                if (data.problem.control.measureReconstructionPositivity)
                    data.reconstructionPositivity = data.problem.control.measureReconstructionPositivity();
                data.report.reconstructionUpdateMeasured =
                    std::isfinite(data.report.reconstructionRelativeUpdate);
                if (!data.report.reconstructionUpdateMeasured)
                    data.report.reconstructionRelativeUpdate = 0;
                const auto &preceding = data.problem.control.precedingStageResidualMax;
                data.convergence.Observe(data.report.residual, preceding.empty() ? nullptr : OptionalRef<const std::vector<real>>(preceding));
                data.report.initialResidual = data.convergence.Initial();
                data.report.referenceResidual = data.convergence.Reference();
                data.constraintRatio = 0;
                if (data.problem.algebraicRateRMS)
                {
                    data.report.algebraicRateRMS = data.problem.algebraicRateRMS();
                    for (size_t slot = 0; slot < data.report.algebraicRateRMS.size(); ++slot)
                    {
                        const auto rms = data.report.algebraicRateRMS[slot];
                        auto &reference = data.report.algebraicRateMaxima[slot];
                        reference = std::max(reference, rms);
                        data.constraintRatio = std::max(data.constraintRatio, data.settings.AlgebraicRateRatio(rms, reference));
                    }
                }
                data.report.iterations = data.currentIteration;
                data.ClassifyObservation();
                if (ObservationBeforeUpdate())
                    data.held = data.localTerminal;
            }
        }
        // History samples the observed means after the domain convergence decision.
        data.SampleHistory();
        data.phase = ObservationBeforeUpdate() && !data.localTerminal
                         ? Data::Phase::ReadyForUpdate
                         : Data::Phase::AwaitFinish;
    }

    void NonlinearSession::FinishIteration(bool coordinatedTerminal)
    {
        DNDS_check_throw_info(_data &&
                                  _data->phase == Data::Phase::AwaitFinish &&
                                  (!coordinatedTerminal || _data->localTerminal),
                              "nonlinear iteration cannot finish before local readiness");
        auto &data = *_data;
        data.report.converged = data.localConverged;
        if (data.problem.control.state)
            data.PublishState(*data.problem.control.state, coordinatedTerminal);
        // The residual of a before-update policy describes the state used
        // for this correction. At termination there is no further correction.
        const index reportedIteration = data.currentIteration +
                                        index(ObservationBeforeUpdate() && !coordinatedTerminal);
        const auto copy = [](const auto &values)
        { return std::vector<real>(values.begin(), values.end()); };
        NonlinearProgress progress{
            data.stage,
            -1,
            reportedIteration,
            data.localConverged,
            coordinatedTerminal,
            copy(data.report.residual),
            copy(data.report.initialResidual),
            copy(data.report.referenceResidual),
            data.report.residualTargetRatio,
            data.report.pseudoCFL,
            data.report.linearIterations,
            data.report.rhsLimited,
            data.report.incrementLimited,
            data.report.minimumRHSAlpha,
            data.report.minimumIncrementAlpha,
            data.report.reconstructionIterations,
            data.report.reconstructionRelativeUpdate,
            data.report.reconstructionUpdateMeasured,
            std::chrono::duration<real>(std::chrono::steady_clock::now() - data.iterationStarted).count(),
            data.convergence.RelativeRatio(),
            data.currentIteration,
            data.report.stateBounds,
            data.reconstructionPositivity,
            data.report.boundaryFluxes,
            data.report.algebraicRateRMS,
            data.report.algebraicRateMaxima};
        if (data.problem.control.progress && reportedIteration > 0)
            data.problem.control.progress(progress);
        if (coordinatedTerminal)
        {
            if (data.problem.control.quiescent)
            {
                DNDS_check_throw_info(data.problem.control.state,
                                      "quiescent nonlinear observer needs live controller state");
                data.problem.control.quiescent(*data.problem.control.state);
            }
            data.phase = Data::Phase::Complete;
            return;
        }
        if (data.skipNextPseudoGrowth)
        {
            data.skipNextPseudoGrowth = false;
            data.report.pseudoCFL = std::min(data.report.pseudoCFL, data.settings.maxPseudoCFL);
        }
        else if (!data.held && (ObservationBeforeUpdate() || data.currentIteration > 0) &&
                 reportedIteration >= data.settings.pseudoGrowthStart)
            data.report.pseudoCFL = std::min(
                data.settings.maxPseudoCFL,
                data.report.pseudoCFL * data.settings.pseudoGrowth);
        if (data.problem.control.state)
            data.problem.control.state->pseudoCFL = data.report.pseudoCFL;
        if (reportedIteration > 0 && data.problem.control.quiescent)
        {
            DNDS_check_throw_info(data.problem.control.state,
                                  "quiescent nonlinear observer needs live controller state");
            data.problem.control.quiescent(*data.problem.control.state);
        }
        ++data.nextIteration;
        data.phase = Data::Phase::Idle;
    }

    const NonlinearSolveState &NonlinearSession::PublishedState() const
    {
        DNDS_check_throw_info(_data && _data->problem.control.state &&
                                  (_data->phase == Data::Phase::Idle || _data->phase == Data::Phase::Complete),
                              "internal output requires a published nonlinear cursor");
        return *_data->problem.control.state;
    }

    void NonlinearSession::ValidateRebind(const NonlinearSession &replacement) const
    {
        DNDS_check_throw_info(_data && replacement._data &&
                                  (_data->phase == Data::Phase::Idle || _data->phase == Data::Phase::Complete) &&
                                  (replacement._data->phase == Data::Phase::Idle || replacement._data->phase == Data::Phase::Complete),
                              "nonlinear migration requires a published iteration boundary");
        auto &next = *replacement._data;
        DNDS_check_throw_info(_data->stage == next.stage &&
                                  _data->policy->Descriptor().Metadata() == next.policy->Descriptor().Metadata() &&
                                  _data->report.residual.size() == next.report.residual.size(),
                              "nonlinear migration changed stage, policy or equation components");
    }
    void NonlinearSession::PrepareRebind(NonlinearSession &replacement) const
    {
        ValidateRebind(replacement);
        // Populate the detached state from the continuing controller. This
        // can allocate, but never replays an observation or pseudo-CFL update.
        if (auto &state = replacement._data->problem.control.state)
            _data->PublishState(*state, _data->phase == Data::Phase::Complete);
    }
    void NonlinearSession::PublishRebind(NonlinearSession &&replacement) noexcept
    {
        static_assert(std::is_nothrow_move_assignable_v<NonlinearProblem>);
        _data->problem = std::move(replacement._data->problem);
        _data->rank = replacement._data->rank;
    }
    void NonlinearSession::RebindNumerics(NonlinearSession replacement)
    {
        PrepareRebind(replacement);
        PublishRebind(std::move(replacement));
    }

    void NonlinearSession::UpdateSettings(const ImplicitSettings &settings, bool updatePseudoCFL)
    {
        DNDS_check_throw_info(_data, "empty nonlinear session");
        auto &data = *_data;
        const bool changedCriteria = data.settings.minIterations != settings.minIterations ||
                                     data.settings.relativeTolerance != settings.relativeTolerance ||
                                     data.settings.absoluteTolerance != settings.absoluteTolerance;
        CopyLiveImplicitControls(data.settings, settings);
        if (data.problem.control.correctionLimit < 0)
            data.limit = data.settings.iterations;
        // A before-update residual describes the preceding state. The ordinary
        // policy must still observe the result of its last correction. DITR
        // already has that observation, so reuse it without another stage.
        if (data.phase == Data::Phase::AwaitFinish && !ObservationBeforeUpdate())
        {
            if (changedCriteria)
            {
                data.consecutiveReady = 0;
                data.convergence.Recheck(data.report.residual);
            }
            const bool wasTerminal = data.localTerminal;
            data.ClassifyObservation();
            if (wasTerminal != data.localTerminal)
                data.SampleHistory();
        }
        if (updatePseudoCFL)
        {
            data.report.pseudoCFL = data.settings.pseudoCFL;
            data.skipNextPseudoGrowth = true;
        }
        data.report.pseudoCFL = std::clamp(data.report.pseudoCFL, data.settings.pseudoCFL, data.settings.maxPseudoCFL);
        if (data.problem.control.state)
            data.problem.control.state->pseudoCFL = data.report.pseudoCFL;
    }

    bool NonlinearSession::ObservationBeforeUpdate() const
    {
        DNDS_check_throw_info(_data, "empty nonlinear session");
        return _data->policy->Descriptor().observation ==
               NonlinearDetail::ResidualObservation::BeforeUpdate;
    }
    int NonlinearSession::CoupledStageNumber() const
    {
        DNDS_check_throw_info(_data, "empty nonlinear session");
        return _data->policy->Descriptor().coupledStages;
    }
    index NonlinearSession::Iteration() const
    {
        DNDS_check_throw_info(_data, "empty nonlinear session");
        return _data->currentIteration;
    }
    index NonlinearSession::NextIteration() const
    {
        DNDS_check_throw_info(_data, "empty nonlinear session");
        return _data->nextIteration;
    }
    bool NonlinearSession::LocalTerminal() const
    {
        DNDS_check_throw_info(_data, "empty nonlinear session");
        return _data->localTerminal;
    }
    bool NonlinearSession::Complete() const
    {
        DNDS_check_throw_info(_data, "empty nonlinear session");
        return _data->phase == Data::Phase::Complete;
    }
    const NonlinearIterationReport &NonlinearSession::Report() const
    {
        DNDS_check_throw_info(Complete(),
                              "nonlinear report requested before coordinated completion");
        return _data->report;
    }

    const UpdatePolicy &NonlinearSession::Policy() const
    {
        DNDS_check_throw_info(_data, "empty nonlinear session");
        return *_data->policy;
    }

    bool NonlinearSolveGroup::CanObserve() const
    {
        const bool standalone = !communication && !rankLinear && !independentLinear && domains.size() == 1;
        for (const NonlinearSession &domain : domains)
        {
            const auto &p = domain._data->problem;
            if (spatial)
            {
                if (!p.produceNorms)
                    return false;
            }
            else if (!p.evaluate || (!standalone && !p.localEvaluation))
                return false;
        }
        return true;
    }

    index NonlinearSolveGroup::BeginIteration()
    {
        std::exception_ptr failure;
        try
        {
            for (auto reference : domains)
            {
                auto &domain = reference.get();
                domain.BeginIteration();
                domain._data->groupedObservation = spatial || communication || rankLinear || independentLinear || domains.size() != 1;
                DNDS_check_throw_info(_iteration == domain.Iteration(),
                                      "colocated domains entered different nonlinear iterations");
            }
        }
        catch (...)
        {
            MPI::AbortIfSolverFailure("nonlinear iteration entry failed");
            if (!communication || !collectiveChecks)
                throw;
            failure = std::current_exception();
        }
        if (communication && collectiveChecks)
        {
            const auto ops = reductions ? *reductions : NumericalReductions(communication->Communicator());
            index bounds[]{index(!failure), _iteration, -_iteration};
            ops.Reduce<Runtime::Reduction::Min>(SpanView<index>{bounds, 3});
            if (failure)
                std::rethrow_exception(failure);
            DNDS_check_throw_info(bounds[0] && bounds[1] == -bounds[2],
                                  "dislocated domains entered different nonlinear iterations");
        }
        return _iteration;
    }

    void NonlinearSolveGroup::ObserveAll()
    {
        if (spatial)
        {
            // The method defines the observation point even on a control
            // rank with no local domain. DITR rates already exist at this
            // point, whereas ordinary iterations first need a new RHS.
            if (!spatial->DITR())
            {
                std::vector<SpatialResidual> inputs;
                for (auto session : domains)
                {
                    auto &data = *session.get()._data;
                    DNDS_check_throw_info(data.problem.spatialInput, "missing spatial residual input");
                    inputs.push_back(data.problem.spatialInput());
                }
                spatial->EvaluateResiduals(inputs);
            }
            std::vector<LocalNormSlots> contributions;
            std::exception_ptr failure;
            try
            {
                contributions.resize(domains.size());
                for (size_t i = 0; i < domains.size(); ++i)
                {
                    auto &data = *domains[i].get()._data;
                    DNDS_check_throw_info(data.phase == NonlinearSession::Data::Phase::Observing && data.problem.produceNorms,
                                          "missing or out-of-order norm producer");
                    const NonlinearDetail::PhaseTimer timer(data.problem.control.profile, NonlinearProfile::Residual);
                    data.problem.produceNorms(contributions[i]);
                    if (data.problem.control.profile)
                        ++data.problem.control.profile->residualEvaluations;
                    data.phase = NonlinearSession::Data::Phase::AwaitObservation;
                }
            }
            catch (...)
            {
                MPI::AbortIfSolverFailure("nonlinear norm preparation failed");
                failure = std::current_exception();
            }
            spatial->CombineResiduals(contributions, failure);
        }
        else
        {
            DNDS_check_throw_info(CanObserve(), "standalone residual callback requires a single session");
            for (auto domain : domains)
                domain.get().SubmitObservation();
        }
        const auto observe = [&]
        {
            for (auto domain : domains)
                domain.get().Observe();
        };
        // The grouped solvers publish local diagnostics here, including
        // deferred numerical status. A standalone observer can still own
        // its own collective and must stay outside this admission.
        if (communication && spatial && (rankLinear || independentLinear) && collectiveChecks)
            MPI::LocalStage(MPIInfo(communication->Communicator()), observe, "a peer rejected the residual observation");
        else
            observe();
        // DITR can still change its terminal history sample at the live poll.
        if (_measureHistory && !spatial->DITR())
            CombineHistory();
    }

    bool NonlinearSolveGroup::HasLocalHistory() const
    {
        for (const auto &session : domains)
        {
            const auto &c = session.get()._data->problem.control;
            if (c.measureStateBounds || c.measureBoundaryFluxes || c.measureReconstructionPositivity)
                return true;
        }
        return false;
    }

    void NonlinearSolveGroup::CombineHistory()
    {
        // Only a prepared spatial group owns native partials. Standalone
        // custom nonlinear callbacks can already supply published reports.
        DNDS_check_throw_info(spatial && domains.size() == spatial->LocalSlots().size(), "incomplete history observer group");
        std::vector<HistorySample> rows(spatial->SlotCount());
        for (size_t i = 0; i < domains.size(); ++i)
        {
            auto &row = rows[spatial->LocalSlots()[i]];
            auto &session = *domains[i].get()._data;
            row.member = true;
            row.bounds.swap(session.report.stateBounds);
            row.fluxes.swap(session.report.boundaryFluxes);
            row.positivity = session.reconstructionPositivity;
        }
        HistoryBatch::Combine(rows, reductions ? *reductions : NumericalReductions(spatial->ControlCommunicator()), false);
        for (size_t i = 0; i < domains.size(); ++i)
        {
            auto &row = rows[spatial->LocalSlots()[i]];
            auto &session = *domains[i].get()._data;
            session.report.stateBounds.swap(row.bounds);
            session.report.boundaryFluxes.swap(row.fluxes);
            session.reconstructionPositivity = row.positivity;
        }
    }

    bool NonlinearSolveGroup::CanCorrect() const
    {
        if (rankLinear || independentLinear)
            return communication && (bool(rankLinear) != bool(independentLinear)) && (!independentLinear || spatial);
        // Standalone solvers own their communication. Custom groups without
        // spatial operators may use callbacks explicitly declared local.
        return (!communication && domains.size() == 1) || (!spatial && CanObserve());
    }

    void NonlinearSolveGroup::Correct()
    {
        DNDS_check_throw_info(CanCorrect(), "invalid group correction providers");
        for (NonlinearSession &session : domains)
        {
            auto &data = *session._data;
            if (data.localTerminal && !data.HoldOnContinuation(holdConvergedDomains))
            {
                // The group needs another update. Keep this observation's
                // convergence flag for reporting, but reactivate its rows.
                data.held = false;
                data.phase = NonlinearSession::Data::Phase::ReadyForUpdate;
            }
            if (!rankLinear && !independentLinear && !data.held)
                session.AdvanceStage(0);
        }
        if (rankLinear || independentLinear)
            ApplyLinear({});
    }

    void NonlinearSolveGroup::ApplyLinear(std::optional<int> coupledStage)
    {
        std::vector<DomainLinearRows> rows;
        RunLocalStage(MPIInfo(communication->Communicator()), collectiveChecks, [&]
                      {
            rows.reserve(domains.size());
            for(NonlinearSession &session:domains)
                rows.push_back(coupledStage? session.PrepareCoupledRows(*coupledStage) : session.PrepareLinearRows()); }, "local correction preparation failed");
        if (rankLinear)
            rankLinear->Correct(rows, coupledStage.value_or(0));
        else
            independentLinear->Correct(rows, *spatial);
    }

    bool NonlinearSolveGroup::AgreeTerminal() const
    {
        int terminal = 1;
        for (auto reference : domains)
            terminal = terminal && reference.get().LocalTerminal();
        // Termination agreement is part of the algorithm, not a diagnostic
        // preflight. It remains required when collectiveChecks is false.
        if (communication)
            terminal = (reductions ? *reductions : NumericalReductions(communication->Communicator())).Value<Runtime::Reduction::Min>(terminal);
        return terminal != 0;
    }

    void NonlinearSolveGroup::AdvanceCoupledStage(int coupledStage)
    {
        DNDS_check_throw_info(CanCorrect(), "invalid group correction providers");
        RefreshInterfaces(coupledStage, _iteration);
        if ((rankLinear || independentLinear) && _iteration > 0)
        {
            // Held domains still supply live interface donors.
            ApplyLinear(coupledStage);
        } // Release workspace tickets before the new spatial rates are queued.
        for (NonlinearSession &session : domains)
            session.AdvanceStage(coupledStage);
        if (spatial)
        {
            std::vector<SpatialResidual> inputs;
            for (NonlinearSession &session : domains)
            {
                const auto &problem = session._data->problem;
                DNDS_check_throw_info(problem.rateInput && problem.stageRate, "missing coupled rate binding");
                inputs.push_back(problem.rateInput(coupledStage));
            }
            spatial->EvaluateResiduals(inputs);
            std::optional<CoupledStageRate> extension;
            const auto publish = [&]
            {
                for (NonlinearSession &session : domains)
                {
                    const auto rate = session._data->problem.stageRate(coupledStage);
                    if (rate.extension)
                    {
                        DNDS_check_throw_info(spatial->SlotCount() == 1 && domains.size() == 1,
                                              "moving immersed extension requires a single domain");
                        extension.emplace(rate);
                    }
                    else
                        rate.PublishLocal();
                }
            };
            if (communication && spatial->SlotCount() > 1 && (rankLinear || independentLinear) && collectiveChecks)
                MPI::LocalStage(MPIInfo(communication->Communicator()), publish, "a peer rejected the coupled rate");
            else
                publish();
            if (extension)
                extension->PublishExtended();
        }
        FinishInterfaces();
    }

    bool NonlinearSolveGroup::PollAfterCorrection(bool terminal)
    {
        if (projectPressure)
            projectPressure();
        if (terminal || !stopAfterCorrection)
            return false;
        const auto before = controlRevision ? *controlRevision : 0;
        _interrupted = stopAfterCorrection();
        return !controlRevision || *controlRevision != before;
    }

    bool NonlinearSolveGroup::CommitIteration(bool terminal)
    {
        if (_measureHistory && spatial->DITR())
            CombineHistory();
        if (terminal)
            _interrupted = false;
        for (NonlinearSession &session : domains)
        {
            // DITR observes after both stages. Decide the next pair only
            // after the common confirmation count and steering are final.
            if (!terminal && !session.ObservationBeforeUpdate())
                session._data->held = session._data->HoldOnContinuation(holdConvergedDomains);
            session.FinishIteration(terminal);
        }
        if (afterPublication)
            afterPublication(_iteration, terminal);
        if (!terminal)
            ++_iteration;
        return terminal || _interrupted;
    }

    bool NonlinearSolveGroup::PublishIteration(bool terminal)
    {
        PollAfterCorrection(terminal);
        return CommitIteration(terminal);
    }

    bool NonlinearSolveGroup::FinishIteration()
    {
        return PublishIteration(AgreeTerminal());
    }

    bool NonlinearSolveGroup::FinishDITRIteration()
    {
        // Do not consume a confirmation until the live controls are final.
        // Idle ranks follow the same vote using the simulation revision.
        index ready = 0;
        const auto agree = [&]
        {
            if (!ditrConfirmations)
                return AgreeTerminal();
            // Termination at the cap alone is not a convergence confirmation.
            index flags[]{std::numeric_limits<index>::max(), 1, 1};
            for (NonlinearSession &session : domains)
            {
                const auto &s = *session._data;
                flags[0] = std::min(flags[0], s.localConverged ? s.consecutiveReady + 1 : index(0));
                flags[1] = std::min(flags[1], index(s.localTerminal));
                flags[2] = std::min(flags[2], index(s.currentIteration < s.limit));
            }
            if (communication)
                (reductions ? *reductions : NumericalReductions(communication->Communicator()))
                    .Reduce<Runtime::Reduction::Min>(SpanView<index>{flags, 3});
            ready = flags[0];
            return ready > ditrConfirmations || (flags[1] && !flags[2]);
        };
        bool terminal = agree();
        if (PollAfterCorrection(terminal))
            terminal = agree();
        if (ditrConfirmations)
            for (NonlinearSession &session : domains)
            {
                auto &s = *session._data;
                s.consecutiveReady = ready;
                if (terminal && ready <= ditrConfirmations)
                    s.localConverged = false;
            }
        return CommitIteration(terminal);
    }

    void NonlinearSolveGroup::RefreshInterfaces(int coupledStage,
                                                index iteration) const
    {
        if (refreshInterfaces)
            refreshInterfaces(coupledStage, iteration);
    }

    void NonlinearSolveGroup::FinishInterfaces() const
    {
        if (finishInterfaces)
            finishInterfaces();
    }

    void SolveNonlinearGroup(NonlinearSolveGroup &group)
    {
        DNDS_check_throw_info(group.policy || !group.domains.empty(),
                              "nonlinear group has no prepared policy");
        const auto &policy = group.policy ? *group.policy
                                          : group.domains.front().get().Policy();
        const auto descriptor = policy.Descriptor().Metadata();
        // One setup agreement makes resumed cursors and terminal status
        // unambiguous, including control ranks with no local domain. This is
        // required algorithmic ordering, independent of optional diagnostics.
        index bounds[]{1, 1, std::numeric_limits<index>::max(),
                       std::numeric_limits<index>::max(), index(!group.HasLocalHistory()), index(group.CanObserve()), index(group.CanCorrect())};
        for (auto reference : group.domains)
        {
            const auto &session = reference.get();
            DNDS_check_throw_info(
                session.Policy().Descriptor().Metadata() == descriptor,
                "domain nonlinear policy differs from its coordinated group");
            bounds[0] = std::min(bounds[0], index(session.Complete()));
            bounds[1] = std::min(bounds[1], index(!session.Complete()));
            bounds[2] = std::min(bounds[2], session.NextIteration());
            bounds[3] = std::min(bounds[3], -session.NextIteration());
        }
        if (group.communication)
            (group.reductions ? *group.reductions : NumericalReductions(group.communication->Communicator())).Reduce<Runtime::Reduction::Min>(SpanView<index>{bounds, 7});
        DNDS_check_throw_info(bounds[5], "coordinated residuals require a spatial batch or local reports");
        DNDS_check_throw_info(bounds[6], "invalid group correction providers");
        group._measureHistory = group.spatial && !bounds[4];
        DNDS_check_throw_info((bounds[0] || bounds[1]) &&
                                  bounds[2] != std::numeric_limits<index>::max() &&
                                  bounds[2] == -bounds[3],
                              "domain restored nonlinear cursors differ");
        group._iteration = bounds[2];
        if (!bounds[0])
            policy.Solve(group);
    }

    NonlinearIterationReport SolveNonlinear(NonlinearSession &session, OptionalRef<SpatialBatch> observations)
    {
        NonlinearSolveGroup group;
        group.spatial = observations;
        group.domains.emplace_back(session);
        SolveNonlinearGroup(group);
        return session.Report();
    }

    NonlinearIterationReport SolveNonlinear(const NonlinearSolveSetup &setup,
                                            int stage, NonlinearProblem problem)
    {
        auto session = NonlinearSession::Prepare(setup, stage, std::move(problem));
        return SolveNonlinear(session);
    }
}
