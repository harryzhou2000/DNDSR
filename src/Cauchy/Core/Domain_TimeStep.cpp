#include "Cauchy/Core/Simulation.hpp"
#include "Cauchy/Discretization/SpatialBatch.hpp"
#include "Cauchy/State/EquationDofAlgebra.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"

namespace DNDS::Cauchy
{
    void Domain::ConfigureTimeStep(const TimeSettings &time, int power)
    {
        _problem.finiteVolume.Reductions().LocalStage([&]
                                                      { time.positivity.Validate(); });
        const auto &control = time.positivity;
        real agreement[]{real(control.enabled), -real(control.enabled), control.relax, -control.relax,
                         control.scale, -control.scale, control.increaseLimit, -control.increaseLimit,
                         real(power), -real(power), real(time.steady), -real(time.steady)};
        _problem.finiteVolume.Reductions().Reduce<Runtime::Reduction::Min>(
            SpanView<real>{agreement, 12});
        for (int j = 0; j < 12; j += 2)
            DNDS_check_throw_info(agreement[j] == -agreement[j + 1], "physical timestep policy differs between domain ranks");
        _timePP = control;
        _timeCompressionPower = power;
    }
    /// Gather local operands before entering either spatial layer. The
    /// communicator and rank lanes come from Simulation. A standalone Domain
    /// supplies one slot and runs the same selection against its own group.
    class PhysicalStepCoordinator
    {
        SpatialBatch &_spatial;
        const NumericalReductions &_control;

        static SpectralInput SpectralRows(const Domain &d)
        {
            const auto &fv = d.Discretization();
            const auto &execution = d._execution;
            auto state = d._state.accepted.NumericAlias();
            if (!execution.timeAuxiliary)
            {
                AuxiliaryRequest request;
                request.meanThermodynamics = request.cellSpectralSum = true;
                auto values = fv.BuildAuxiliaryValues(request);
                if (d._problem.equation.HasRANS() && d._problem.equation.RANS().ComponentNumber() == 2)
                    execution.timeMeanGradients.emplace(fv.BuildMeanGradients(state));
                else
                {
                    std::vector<Runtime::TransferBinding> halos;
                    for (index field = 0; field < state.PhysicalFieldNumber(); ++field)
                        halos.push_back(fv.BindHalo(state.PhysicalField(field)));
                    execution.timeMeanHalo = std::move(halos);
                }
                execution.timeAuxiliary.emplace(std::move(values));
            }
            AuxiliaryInputs inputs;
            if (execution.interfaces->active)
                inputs.boundary.Emplace(*execution.interfaces->active);
            return {fv, std::move(state), *execution.timeAuxiliary, &execution.timeMeanHalo,
                    execution.timeMeanGradients ? &*execution.timeMeanGradients : nullptr,
                    execution.ChemicalWorkers(), inputs, d._state.time};
        }

        static TimeStageOperators &Operators(const Domain &d)
        {
            auto &ops = d._execution.timeStages;
            if (!ops)
                ops.emplace(d.Discretization().Metrics(), d._execution.ComputeStream().Context());
            return *ops;
        }

        static MeanResidual MeanRows(Domain &d)
        {
            auto &execution = d._execution;
            const auto &fv = d.Discretization();
            if (!execution.timePPWorkspace)
            {
                auto residual = EquationDofOperations::NewVector(d._state.accepted);
                auto work = fv.BuildMeanWorkspace(d._state.accepted, execution.ChemicalWorkers());
                if (execution.interfaces->active)
                    fv.SetBoundaryInputs(*work, *execution.interfaces->active);
                execution.timePPResidual.emplace(std::move(residual));
                execution.timePPWorkspace = std::move(work);
            }
            return {fv, d._state.accepted, *execution.timePPResidual, *execution.timePPWorkspace, d._state.time};
        }

    public:
        PhysicalStepCoordinator(SpatialBatch &spatial, const NumericalReductions &control)
            : _spatial(spatial), _control(control) {}

        real Stable(const std::vector<const Domain *> &domains, real cfl, real maximum)
        {
            std::vector<SpectralInput> inputs;
            inputs.reserve(domains.size());
            for (const auto *d : domains)
                if (d)
                    inputs.push_back(SpectralRows(*d));
            _spatial.PrepareSpectral(inputs);
            for (const auto *d : domains)
                if (d)
                {
                    const auto &e = d->_execution;
                    d->Discretization().ValidateAuxValues(d->_state.accepted, *e.timeAuxiliary, d->_state.time);
                    DNDS_check_throw_info(e.timeAuxiliary->cellSpectralSum, "CFL selection requires cell spectral sums");
                    maximum = std::min(maximum, Operators(*d).MinimumStableStep(e.Engine(), e.ComputeStream(),
                                                                                e.timeAuxiliary->cellSpectralSum->Owned(), cfl));
                }
            return _control.Value<Runtime::Reduction::Min>(maximum);
        }

        real Limit(const std::vector<Domain *> &domains, real requestedDt, std::vector<PhysicalStepLimit> &result)
        {
            result.assign(domains.size(), PhysicalStepLimit{requestedDt});
            std::vector<MeanResidual> rows;
            for (auto *d : domains)
                if (d && !d->_steady && d->_timePP.enabled)
                    rows.push_back(MeanRows(*d));
            _spatial.EvaluateMeans(rows);

            std::vector<index> counts(domains.size());
            std::vector<real> bounds(domains.size() * 2, 1);
            std::fill(bounds.begin() + domains.size(), bounds.end(), requestedDt);
            for (size_t i = 0; i < domains.size(); ++i)
                if (auto *d = domains[i]; d && !d->_steady && d->_timePP.enabled)
                {
                    auto &e = d->_execution;
                    const auto local = Operators(*d).LimitPhysicalStep(e.Engine(), e.ComputeStream(), d->_state.accepted,
                                                                       *e.timePPResidual, *d->_problem.admissibility, requestedDt, d->_timePP.relax, d->_timePP.scale, d->_timeCompressionPower);
                    counts[i] = local.limitedCells;
                    bounds[i] = local.minimumAlpha;
                    // Use the last accepted step. A rejected proposal must
                    // never become the reference for growth control.
                    const real last = d->_state.lastAcceptedDt;
                    if (last > 0 && requestedDt / last > d->_timePP.increaseLimit)
                        bounds[i + domains.size()] = last * d->_timePP.increaseLimit;
                }
            _control.Reduce<Runtime::Reduction::Min>(SpanView<real>{bounds.data(), index(bounds.size())});
            _control.Reduce<Runtime::Reduction::Sum>(SpanView<index>{counts.data(), index(counts.size())});
            real selected = requestedDt;
            for (size_t i = 0; i < domains.size(); ++i)
            {
                auto &r = result[i];
                r.minimumAlpha = bounds[i];
                r.limitedCells = counts[i];
                if (r.limitedCells)
                    r.dt *= r.minimumAlpha;
                if (const auto cap = bounds[i + domains.size()]; r.dt > cap)
                {
                    r.dt = cap;
                    r.growthLimited = true;
                }
                DNDS_check_throw_info(std::isfinite(r.dt) && r.dt > 0, "physical timestep limiter produced an invalid step");
                if (auto *d = domains[i])
                    DNDS_check_throw_info(std::isfinite(d->_state.time + r.dt) && d->_state.time + r.dt > d->_state.time,
                                          "physical timestep limiter produced an unrepresentable step");
                selected = std::min(selected, r.dt);
            }
            return selected;
        }
    };

    real Simulation::SelectPhysicalStep(const TimeSettings &time, std::vector<PhysicalStepLimit> &reports)
    {
        real dt = std::min(time.dt, PreparePhysicalInterval());
        std::vector<Domain *> slots;
        slots.reserve(_domains.size());
        for (const auto &domain : _domains)
            slots.push_back(domain.get());
        PhysicalStepCoordinator coordinator(*_spatialBatch, _controlReductions);
        if (time.cfl > 0)
            dt = coordinator.Stable(std::vector<const Domain *>(slots.begin(), slots.end()), time.cfl, dt);
        if (time.positivity.enabled)
            dt = coordinator.Limit(slots, dt, reports);
        else
            reports.assign(_domains.size(), PhysicalStepLimit{});
        return dt;
    }

    real Domain::StableStep(real cfl) const
    {
        SpatialBatch spatial(*_execution.Context().Rank(), Discretization());
        return PhysicalStepCoordinator(spatial, Discretization().Reductions()).Stable({this}, cfl, std::numeric_limits<real>::max());
    }

    PhysicalStepLimit Domain::LimitPhysicalStep(real requestedDt)
    {
        const auto &control = Discretization().Reductions();
        real agreement[]{requestedDt, -requestedDt, std::isfinite(requestedDt) && requestedDt > 0 ? 1. : 0.};
        control.Reduce<Runtime::Reduction::Min>(SpanView<real>{agreement, 3});
        DNDS_check_throw_info(agreement[2] == 1, "invalid requested physical timestep");
        DNDS_check_throw_info(agreement[0] == -agreement[1], "requested physical timestep differs between domain ranks");
        if (_steady || !_timePP.enabled)
            return {requestedDt};
        SpatialBatch spatial(*_execution.Context().Rank(), Discretization());
        std::vector<PhysicalStepLimit> reports;
        PhysicalStepCoordinator(spatial, control).Limit({this}, requestedDt, reports);
        return reports.front();
    }
}
