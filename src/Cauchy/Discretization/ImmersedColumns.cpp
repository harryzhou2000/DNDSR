#include "ImmersedColumnKernels.hpp"
#ifdef DNDS_USE_CUDA
#    include "CUDA/ImmersedColumns.hpp"
#endif
#include "DNDS/Runtime/Execution/EagerArray.hpp"
#include "DNDS/Core/OMP.hpp"

namespace DNDS::Cauchy
{
    namespace R = Runtime;

    ImmersedColumnPlan ImmersedColumnPlan::Placed(R::ExecutionContext context) const
    {
        return {columns.To(context.device, context), stations.To(context.device, context),
                faces.To(context.device, context), route, samples, remote};
    }

    ImmersedColumnWorkspace::ImmersedColumnWorkspace(std::shared_ptr<const ImmersedColumnPlan> plan,
                                                     const PerfectGas &gas, const R::Array<real> &state,
                                                     const R::Array<real> &traces, R::TransferOptions options)
        : _plan(std::move(plan)), _traces(traces.Clone()), _gas(gas),
          values(R::RowLayout::Dense(_plan->samples, 6), state.GetDevice())
    {
        R::PayloadPlan transfer(_plan->route, state.Layout(), R::ElementSchema::Arithmetic<real>());
        _means = R::Array<real>(transfer.DestinationLayout(), state.GetDevice());
        _means.SetName("Cauchy/WallModel/IBM/donorMeans", DNDS_ALLOCATION_SITE());
        _traces.SetName("Cauchy/WallModel/IBM/faceTraces", DNDS_ALLOCATION_SITE());
        values.SetName("Cauchy/WallModel/IBM/wallFluxSamples", DNDS_ALLOCATION_SITE());
        _binding.emplace(transfer.Bind(state, _means, state.GetDevice() == R::Device::Host() ? R::TransferTransport::Direct : R::TransferTransport::DevicePacked, std::move(options)));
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
        auto transfer = stream.Context().device == R::Device::Host() ? binding.SubmitAfter(engine, stream, stream.Record()) : binding.SubmitReady(engine, stream);
        transfer.EnqueueWait(stream);
        R::SubmitArrays(engine, stream, [gas = _gas](R::ExecutionContext context, auto columns, auto points, auto faces, auto means, auto matches, auto traces)
                        {
#ifdef DNDS_USE_CUDA
                if (context.device.space==R::MemorySpace::CUDA)
                    return CUDA::EvaluateImmersedColumns(context,gas,columns,points,faces,means,matches,traces);
#endif
                DNDS_check_throw_info(context.device==R::Device::Host(),"immersed column backend unavailable");
                OMP::ForRows(0,matches.RowCount(),[&](index i){
                    for (int j=0;j<6;++j) matches(i,j)=0;
                });
                OMP::ForRows(0,columns.RowCount(),[&](index i){
                    SelectImmersedStation(gas,columns(i,0),points,means,matches);
                });
                OMP::ForRows(0,faces.RowCount(),[&](index i){
                    SumImmersedFlux(faces(i,0),columns,matches,traces);
                }); }, R::ReadAs<R::FixedRows<1, 1>>(_plan->columns), R::ReadAs<R::FixedRows<1, 1>>(_plan->stations), R::ReadAs<R::FixedRows<1, 1>>(_plan->faces), R::ReadAs<R::UniformTableRows>(_means), R::WriteAs<R::UniformTableRows>(values), R::ReadWriteAs<R::UniformTableRows>(_traces));
        return _traces;
    }
}
