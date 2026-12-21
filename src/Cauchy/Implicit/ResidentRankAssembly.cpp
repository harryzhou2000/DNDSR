#include "ResidentRankAssembly.hpp"
#include "InterfaceLinearization.hpp"
#include "DNDS/Runtime/Execution/CUDAExecution.hpp"
#include "DNDS/Runtime/Execution/EagerArray.hpp"

namespace DNDS::Cauchy
{
    namespace R = Runtime;
    namespace
    {
        template <class T>
        auto PlaceValues(const std::vector<T> &v, R::ExecutionContext context)
        {
            return R::MetadataBuffer<T>(v).CopyTo(context.device, context);
        }
        using Table = R::UniformTableRows;
        using One = R::FixedRows<1>;
    }

    ResidentRankAssembly::ResidentRankAssembly(R::Device device, index count, index owned, index width, bool checked)
        : _domains(count), _engine(0, checked ? std::make_shared<R::AccessTrackingContext>() : nullptr), _compute(_engine.CreateStream(std::make_shared<R::CUDALauncher>(device.ordinal))),
          _communication(_engine.CreateStream(std::make_shared<R::CUDALauncher>(device.ordinal))),
          _held(R::RowLayout::Dense(owned, 1), device), _error(R::RowLayout::Dense(1, 1), device),
          _empty(R::RowLayout::Dense(0, width), device) {}

    void ResidentRankAssembly::Place(index k, const std::vector<index> &rows, const std::vector<std::vector<index>> &slots,
                                     std::vector<CUDA::Combined::Sample> samples, const DomainLinearRows &input)
    {
        auto &map = _domains.at(k);
        map.rows = PlaceValues(rows, Context());
        std::vector<index> flat;
        for (const auto &row : slots)
            flat.insert(flat.end(), row.begin(), row.end());
        map.slots = PlaceValues(flat, Context());
        const auto values = map.slots.View(Context().device);
        std::vector<const index *> starts;
        size_t offset = 0;
        for (const auto &row : slots)
        {
            starts.push_back(row.empty() ? nullptr : values.data() + offset);
            offset += row.size();
        }
        map.starts = PlaceValues(starts, Context());
        // Keep the CPU sample order within a row. A row containing even one
        // remote term belongs to the dependent list, with a single writer.
        std::stable_sort(samples.begin(), samples.end(), [](const auto &a, const auto &b)
                         { return a.row < b.row; });
        std::vector<CUDA::Combined::Group> local, remote;
        for (index i = 0; i < index(samples.size());)
        {
            const index first = i;
            bool wait = false;
            do
            {
                wait |= samples[i++].column >= _held.RowCount();
            } while (i < index(samples.size()) && samples[i].row == samples[first].row);
            (wait ? remote : local).push_back({first, i});
        }
        map.samples = PlaceValues(samples, Context());
        map.local = PlaceValues(local, Context());
        map.remote = PlaceValues(remote, Context());
        map.physics = InterfaceLinearization::Parameters(input.fv, input.settings.roeDissipation);
    }

    LinearExecution ResidentRankAssembly::Execution(const NumericalParticipants &participants, bool overlap, bool checks)
    {
        LinearExecution execution{overlap, checks};
        execution.streams = LinearExecution::Streams{_compute, _communication};
        if (participants.Provider())
            execution.reductions.emplace(participants.Context(), Context().device);
        else
            execution.reductions.emplace(participants.Context());
        execution.projectCycle = [held = _held](R::EagerEngine &engine, const R::ExecutionStream &lane, R::Array<real> &field)
        {
            R::SubmitArrays(engine, lane, CUDA::Combined::Project, R::ReadAs<One>(held), R::ReadWriteAs<Table>(field));
        };
        return execution;
    }

    void ResidentRankAssembly::Gather(const std::vector<DomainLinearRows> &domains, Field &means, Field &rhs, LinearProblemContext &problem)
    {
        auto blocks = problem.OffDiagonal().Values();
        R::SubmitArrays(_engine, _compute, CUDA::Combined::Clear, R::WriteAs<One>(_error));
        for (size_t k = 0; k < domains.size(); ++k)
        {
            const auto &input = domains[k];
            _compute.WaitFor(input.stream.Record());
            const auto rows = _domains[k].rows.View(Context().device);
            R::SubmitArrays(_engine, _compute, [rows, apply = bool(input.apply), partition = problem.OffDiagonal().Partition(), rowMajor = problem.RowMajorBlocks()](auto where, auto u, auto b, auto means, auto rhs, auto held, auto diagonal, auto values, auto offsets)
                            { CUDA::Combined::Gather(where, rows, apply, u, b, means, rhs, held, diagonal, {values, offsets, means.Width(), rowMajor, partition.View(where.device)}); }, R::ReadAs<Table>(input.state.CoupledField().Owned()), R::ReadAs<Table>(input.defect.CoupledField().Owned()), R::ReadWriteAs<Table>(means.Owned()), R::ReadWriteAs<Table>(rhs.Owned()), R::ReadWriteAs<One>(_held), R::ReadWriteAs<Table>(problem.Diagonal()), R::ReadWriteAs<Table>(blocks), R::ReadAs<One>(problem.OffDiagonal().OffsetArray()));
        }
        const auto ready = _compute.Record();
        for (const auto &input : domains)
            input.stream.WaitFor(ready);
    }

    void ResidentRankAssembly::Add(const std::vector<DomainLinearRows> &domains, Field &means, R::TransferBinding &halo, LinearProblemContext &problem)
    {
        auto blocks = problem.OffDiagonal().Values();
        _communication.WaitFor(_compute.Record());
        auto transfer = halo.SubmitReady(_engine, _communication);
        for (bool dependent : {false, true})
        {
            if (dependent)
                transfer.EnqueueWait(_compute);
            for (size_t k = 0; k < domains.size(); ++k)
            {
                const auto &input = domains[k];
                const auto &map = _domains[k];
                const auto &batch = dependent ? map.remote : map.local;
                if (!input.apply || batch.empty())
                    continue;
                _compute.WaitFor(input.stream.Record());
                R::SubmitArrays(_engine, _compute, [rows = batch.View(Context().device), samples = map.samples.View(Context().device), physics = map.physics, scale = input.residualScale, partition = problem.OffDiagonal().Partition(), rowMajor = problem.RowMajorBlocks()](auto where, auto u, auto remote, auto radius, auto diagonal, auto values, auto offsets, auto error)
                                { CUDA::Combined::Accumulate(where, rows, samples, physics, scale, u, remote, radius, diagonal,
                                                             {values, offsets, u.Width(), rowMajor, partition.View(where.device)}, error); }, R::ReadAs<Table>(means.Owned()), R::ReadAs<Table>(dependent ? means.Ghost() : _empty), R::ReadAs<Table>(*input.auxiliary.faceSpectralRadius), R::ReadWriteAs<Table>(problem.Diagonal()), R::ReadWriteAs<Table>(blocks), R::ReadAs<One>(problem.OffDiagonal().OffsetArray()), R::ReadWriteAs<One>(_error));
            }
        }
        // LinearSolver acquires exclusive matrix input leases before the
        // factorization. Retire the writers and observe only their flag.
        _compute.Record().WaitHost();
        const auto result = _error.To(R::Device::Host(), Context());
        DNDS_check_throw_info(!result.Read().View()(0, 0), "invalid resident interface Jacobian");
    }

    void ResidentRankAssembly::Scatter(index k, const Field &solution, EquationDofs &increment, const R::ExecutionStream &consumer)
    {
        R::SubmitArrays(_engine, _compute, [rows = _domains.at(k).rows.View(Context().device)](auto where, auto x, auto delta)
                        { CUDA::Combined::Scatter(where, rows, x, delta); }, R::ReadAs<Table>(solution.Owned()), R::WriteAs<Table>(increment.CoupledField().Owned()));
        consumer.WaitFor(_compute.Record());
    }
}
