#include "ImmersedColumnKernels.hpp"
#ifdef DNDS_USE_CUDA
#    include "CUDA/ImmersedColumns.hpp"
#endif
#include "DNDS/Runtime/Execution/EagerArray.hpp"
#include "DNDS/Core/OMP.hpp"

namespace DNDS::Cauchy
{
    namespace R = Runtime;

    ImmersedFluxProjection ImmersedFluxProjection::Placed(R::ExecutionContext context) const
    {
        return {rows.To(context.device, context), weights.To(context.device, context),
                observers.CopyTo(context.device, context), route, ghosts, repairedSites, repairedRows, maxSourceDefect, maxRowDefect};
    }

    ImmersedColumnPlan ImmersedColumnPlan::Placed(R::ExecutionContext context) const
    {
        return {columns.To(context.device, context), stations.To(context.device, context),
                projection.Placed(context), route, samples, remote};
    }

    ImmersedColumnWorkspace::ImmersedColumnWorkspace(std::shared_ptr<const ImmersedColumnPlan> plan,
                                                     const PerfectGas &gas, const R::Array<real> &state,
                                                     const R::Array<real> &traces, R::TransferOptions options)
        : _plan(std::move(plan)), _traces(traces.Clone()), _gas(gas),
          values(R::RowLayout::Dense(_plan->samples, 6), state.GetDevice()),
          ghostValues(R::RowLayout::Dense(_plan->projection.ghosts, 6), state.GetDevice())
    {
        R::PayloadPlan transfer(_plan->route, state.Layout(), R::ElementSchema::Arithmetic<real>());
        _means = R::Array<real>(transfer.DestinationLayout(), state.GetDevice());
        _means.SetName("Cauchy/WallModel/IBM/donorMeans", DNDS_ALLOCATION_SITE());
        _traces.SetName("Cauchy/WallModel/IBM/faceTraces", DNDS_ALLOCATION_SITE());
        values.SetName("Cauchy/WallModel/IBM/wallFluxSamples", DNDS_ALLOCATION_SITE());
        ghostValues.SetName("Cauchy/WallModel/IBM/ghostFluxSamples", DNDS_ALLOCATION_SITE());
        const auto transport = state.GetDevice() == R::Device::Host() ? R::TransferTransport::Direct : R::TransferTransport::DevicePacked;
        _binding.emplace(transfer.Bind(state, _means, transport, options));
        if (_plan->projection.route)
        {
            options.channel += "-wall-results";
            R::PayloadPlan pull(*_plan->projection.route, values.Layout(), R::ElementSchema::Arithmetic<real>());
            _fluxBinding.emplace(pull.Bind(values, ghostValues, transport, std::move(options)));
        }
    }

    const R::Array<real> &ImmersedColumnWorkspace::Submit(R::EagerEngine &engine, const R::ExecutionStream &stream)
    {
        return Evaluate(engine, stream, *_binding);
    }

    void ImmersedColumnWorkspace::Refresh(R::EagerEngine &engine, const R::ExecutionStream &stream,
                                          const R::Array<real> &accepted, R::TransferOptions options)
    {
        R::PayloadPlan transfer(_plan->route, accepted.Layout(), R::ElementSchema::Arithmetic<real>());
        const auto transport = accepted.GetDevice() == R::Device::Host() ? R::TransferTransport::Direct : R::TransferTransport::DevicePacked;
        const auto binding = transfer.Bind(accepted, _means, transport, std::move(options));
        Evaluate(engine, stream, binding);
    }

    const R::Array<real> &ImmersedColumnWorkspace::Evaluate(R::EagerEngine &engine, const R::ExecutionStream &stream,
                                                            const R::TransferBinding &binding)
    {
        const auto pull = [&](const R::TransferBinding &route)
        {
            auto transfer = stream.Context().device == R::Device::Host() ? route.SubmitAfter(engine, stream, stream.Record()) : route.SubmitReady(engine, stream);
            transfer.EnqueueWait(stream);
        };
        pull(binding);
        MatchReady(engine, stream);
        if (_fluxBinding)
            pull(*_fluxBinding);
        ProjectReady(engine, stream);
        return _traces;
    }

    void ImmersedColumnWorkspace::MatchReady(R::EagerEngine &engine, const R::ExecutionStream &stream)
    {
        R::SubmitArrays(engine, stream, [gas = _gas](R::ExecutionContext context, auto columns, auto points, auto means, auto matches)
                        {
#ifdef DNDS_USE_CUDA
                if (context.device.space==R::MemorySpace::CUDA)
                    return CUDA::EvaluateImmersedColumns(context,gas,columns,points,means,matches);
#endif
                DNDS_check_throw_info(context.device==R::Device::Host(),"immersed column backend unavailable");
                OMP::ForRows(0,matches.RowCount(),[&](index i){
                    for (int j=0;j<6;++j) matches(i,j)=0;
                });
                OMP::ForRows(0,columns.RowCount(),[&](index i){
                    SelectImmersedStation(gas,columns(i,0),points,means,matches);
                }); }, R::ReadAs<R::FixedRows<1, 1>>(_plan->columns), R::ReadAs<R::FixedRows<1, 1>>(_plan->stations), R::ReadAs<R::UniformTableRows>(_means), R::WriteAs<R::UniformTableRows>(values));
    }

    void ImmersedColumnWorkspace::ProjectReady(R::EagerEngine &engine, const R::ExecutionStream &stream)
    {
        const auto &p = _plan->projection;
        R::SubmitArrays(engine, stream, [](R::ExecutionContext context, auto rows, auto weights, auto local, auto ghosts, auto traces)
                        {
#ifdef DNDS_USE_CUDA
                if (context.device.space==R::MemorySpace::CUDA)
                    return CUDA::ProjectImmersedFlux(context, rows, weights, local, ghosts, traces);
#endif
                DNDS_check_throw_info(context.device==R::Device::Host(),"immersed projection backend unavailable");
                OMP::ForRows(0,rows.RowCount(),[&](index i){
                    SumImmersedFlux(rows(i,0),weights,local.RowCount(),local,ghosts,traces);
                }); }, R::ReadAs<R::FixedRows<1, 1>>(p.rows), R::ReadAs<R::FixedRows<1, 1>>(p.weights), R::ReadAs<R::UniformTableRows>(values), R::ReadAs<R::UniformTableRows>(ghostValues), R::ReadWriteAs<R::UniformTableRows>(_traces));
    }
}
