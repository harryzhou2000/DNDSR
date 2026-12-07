#include "CFV/Detail/CartesianReconstruction.hpp"
#include "CFV/Detail/CartesianLimiterKernels.hpp"
#include "CFV/Detail/CharacteristicKernels.hpp"
#include "DNDS/Runtime/Execution/EagerArrayBatch.hpp"
#include "DNDS/Core/NumericalStatus.hpp"

namespace DNDS::CFV::Detail
{
    namespace R = Runtime;
    namespace
    {
        template <class T>
        void Shape(const R::Array<T> &array, R::Device device, index rows, index width)
        {
            DNDS_check_throw_info(array.IsValid() && array.GetDevice() == device && !array.Layout().IsVariable() &&
                                      array.RowCount() == rows && index(array.Layout().Width()) == width,
                                  "Cartesian WBAP operand shape or placement mismatch");
        }
        void Workspace(const std::shared_ptr<const ReconstructionData> &data, R::EagerEngine &engine,
                       const R::ExecutionStream &stream, const ReconstructionWorkspace &work)
        {
            data->metrics.Validate();
            DNDS_check_throw_info(engine.Owns(stream) && stream.Context().device == data->metrics.Device() &&
                                      work.plan == data && work.components > 0 && data->capabilities.wbap,
                                  "Cartesian WBAP needs its prepared workspace and matching execution stream");
            data->metrics.ValidateField(work.temporary, data->n * work.components);
            Shape(work.temporary.Owned(), data->metrics.Device(), data->metrics.NumCell(), data->n * work.components);
            Shape(work.deviceStatus, data->metrics.Device(), 1, 1);
            const index workers = data->metrics.Device() == R::Device::Host() ? data->hostThreads
                                                                              : std::min<index>(1024, std::max<index>(1, data->metrics.NumCell()));
            DNDS_check_throw_info(work.deviceBlocks == workers, "Cartesian WBAP worker scratch differs from its prepared size");
            Shape(work.scratch, data->metrics.Device(), 6 * work.deviceBlocks, data->n * work.components);
            Shape(work.devicePeriodicVectorStarts, data->metrics.Device(), work.periodicVectorStarts.size(), 1);
            ValidateVectorBlocks(work.components, work.periodicVectorStarts);
            DNDS_check_throw_info(work.devicePeriodicIdentity == work.devicePeriodicVectorStarts.Identity() &&
                                      work.devicePeriodicVersion == work.devicePeriodicVectorStarts.Version(),
                                  "Cartesian vector-block publication was replaced or mutated");
            DNDS_check_throw_info(!Algebra::Detail::Overlaps(work.scratch.Storage(), work.temporary.Owned().Storage()) &&
                                      !Algebra::Detail::Overlaps(work.deviceStatus.Storage(), work.scratch.Storage()) &&
                                      !Algebra::Detail::Overlaps(work.deviceStatus.Storage(), work.temporary.Owned().Storage()),
                                  "Cartesian WBAP mutable workspace arrays overlap");
        }
        void Disjoint(const R::Array<real> &input, const ReconstructionWorkspace &work)
        {
            for (const auto *output : {&work.temporary.Owned(), &work.scratch})
                DNDS_check_throw_info(!Algebra::Detail::Overlaps(input.Storage(), output->Storage()),
                                      "Cartesian WBAP output or scratch aliases an input");
            DNDS_check_throw_info(!Algebra::Detail::Overlaps(input.Storage(), work.deviceStatus.Storage()),
                                  "Cartesian WBAP status aliases an input");
        }
        void Characteristic(const std::shared_ptr<const ReconstructionData> &data, const FaceCharacteristicTransform &value,
                            const ReconstructionWorkspace &work)
        {
            DNDS_check_throw_info(value.plan == data->identity && value.first >= 0 && value.first <= work.components &&
                                      value.count >= 0 && value.count <= 64 && value.count <= work.components - value.first,
                                  "Cartesian characteristic transform range or plan mismatch");
            if (!value.count)
                return;
            Shape(value.forward, data->metrics.Device(), data->metrics.NumFaceProc(), value.count * value.count);
            Shape(value.inverse, data->metrics.Device(), data->metrics.NumFaceProc(), value.count * value.count);
            DNDS_check_throw_info(value.forwardIdentity == value.forward.Identity() && value.inverseIdentity == value.inverse.Identity() &&
                                      (value.validation == CharacteristicValidation::Queued ||
                                       (value.validation == CharacteristicValidation::Frozen && value.forwardVersion &&
                                        value.forwardVersion == value.forward.Version() && value.inverseVersion == value.inverse.Version())),
                                  "Cartesian characteristic transform changed or was not finalized");
            Disjoint(value.forward, work);
            Disjoint(value.inverse, work);
        }
        template <int dim>
        struct Read
        {
            std::shared_ptr<const ReconstructionData> owner;
            FiniteVolumeRead geometry;
            typename CartesianReconstructionBank<dim>::Read bank;
            R::Array<index>::ReadLease rows;
            CartesianLimiterView<dim> view;
            Read(std::shared_ptr<const ReconstructionData> data, R::ExecutionContext context, ReconstructionRegion region, int order)
                : owner(std::move(data)), geometry(owner->metrics.AcquireRead(context)),
                  bank(std::get<CartesianReconstructionBank<dim>>(owner->Cartesian()->bank).AcquireRead(context)),
                  rows((region == ReconstructionRegion::Core ? owner->Cartesian()->core : owner->Cartesian()->dependent).Read(context))
            {
                geometry.VisitTyped([&](const auto &metric)
                                    { if constexpr (std::is_same_v<std::decay_t<decltype(metric)>, CartesianFiniteVolumeView<dim>>) view.mesh = metric.mesh; });
                std::get<CartesianReconstructionBank<dim>>(owner->Cartesian()->bank).ValidateFor(view.mesh);
                view.bank = bank.View();
                DNDS_check_throw_info(view.bank.hasSecondary, "Cartesian WBAP secondary maps were not prepared");
                view.selected = rows.View();
                view.all = region == ReconstructionRegion::All;
                view.count = view.all ? owner->metrics.NumCell() : view.selected.RowCount();
                view.begin = order == 1 ? 0 : Math::PolynomialSize(dim, order - 1) - 1;
                view.orderModes = Math::PolynomialSize(dim, order) - 1 - view.begin;
                view.mirrorSides = owner->Cartesian()->mirrorSides;
                view.centerWeight = owner->settings.WBAP_nStd;
                view.epsilon = std::pow(verySmallReal, .25);
            }
            void Complete(R::ExecutionContext context)
            {
                const auto completion = R::Completion::Record(context);
                geometry.Complete(completion);
                bank.Complete(completion);
                rows.Complete(completion);
            }
        };
        template <int dim>
        void Submit(const std::shared_ptr<const ReconstructionData> &data, R::EagerEngine &engine, const R::ExecutionStream &stream,
                    const FVField &input, ReconstructionWorkspace &work, int order, FaceCharacteristicTransformRef transform,
                    ReconstructionRegion region, const R::Array<real> *indicator, real threshold)
        {
            auto retained = std::make_shared<Read<dim>>(data, stream.Context(), region, order);
            auto view = retained->view;
            view.components = work.components;
            view.threshold = threshold;
            using Operand = R::ArrayOperand<real, false>;
            std::vector<Operand> reads{R::Read(input.Owned())};
            const auto add = [&](const R::Array<real> &array)
            { const index slot = reads.size(); reads.push_back(R::Read(array)); return slot; };
            const index ghost = region == ReconstructionRegion::Core ? -1 : add(input.Ghost());
            std::optional<FaceCharacteristicTransform> publication;
            index forward = -1, inverse = -1;
            if (transform && transform->get().count)
            {
                publication = transform->get();
                forward = add(publication->forward);
                inverse = add(publication->inverse);
                view.transform.first = publication->first;
                view.transform.count = publication->count;
            }
            const index activation = indicator ? add(*indicator) : -1;
            std::vector<R::ArrayOperand<real, true>> writes{R::Write(work.temporary.Owned()), R::Write(work.scratch)};
            R::SubmitArrayBatch(engine, stream, [retained, view, publication, ghost, forward, inverse, activation, workers = work.deviceBlocks](R::ExecutionContext context, auto inputs, auto outputs, auto status, auto vectors) mutable
                                {
                    if (publication && publication->validation == CharacteristicValidation::Frozen)
                        DNDS_check_throw_info(publication->forwardVersion == publication->forward.Version() &&
                                                  publication->inverseVersion == publication->inverse.Version(),
                                              "frozen Cartesian characteristics changed before queued limiting");
                    view.input = {inputs[0], ghost < 0 ? R::ArrayView<const real>{} : inputs[ghost]};
                    view.output = outputs[0]; view.scratch = outputs[1]; view.vectors = {vectors};
                    if (publication) { view.transform.forward = inputs[forward]; view.transform.inverse = inputs[inverse]; }
                    if (activation >= 0) view.indicator = inputs[activation];
                    if (context.device == R::Device::Host())
                    {
                        const auto indicators = OMP::ForRowsStatus(0, view.indicator.RowCount(), [&](index row) -> NumericalStatus
                        { return std::isfinite(view.indicator(row, 0)) ? NumericalStatus{} : NumericalStatus{NumericalError::InvalidInput, 0, row}; });
                        const auto result = OMP::ForRowsStatus(0, workers, [&](index worker) -> NumericalStatus
                        {
                            for (index row = worker; row < view.count; row += workers)
                                if (!view.Limit(row, worker, {})) return {NumericalError::InvalidInput, 0, row};
                            return {};
                        });
                        status(0, 0) = status(0, 0) || !indicators || !result;
                    }
                    else LaunchCartesianLimiter(context, view, status, workers);
                    retained->Complete(context); }, std::move(reads), std::move(writes), std::make_tuple(R::ReadWrite(work.deviceStatus), R::Read(work.devicePeriodicVectorStarts)));
        }
    }

    void CartesianSubmitLimiter(const std::shared_ptr<const ReconstructionData> &data, R::EagerEngine &engine,
                                const R::ExecutionStream &stream, const FVField &input, ReconstructionWorkspace &work,
                                int order, FaceCharacteristicTransformRef transform, ReconstructionRegion region,
                                const R::Array<real> *indicator, real threshold)
    {
        Workspace(data, engine, stream, work);
        DNDS_check_throw_info(order >= 1 && order <= data->settings.maxOrder && std::isfinite(threshold), "invalid Cartesian limiter order or threshold");
        DNDS_check_throw_info(region == ReconstructionRegion::All || region == ReconstructionRegion::Core || region == ReconstructionRegion::HaloDependent,
                              "invalid Cartesian limiter region");
        data->workPartition->Validate();
        data->metrics.ValidateField(input, data->n * work.components);
        Shape(input.Owned(), data->metrics.Device(), data->metrics.NumCell(), data->n * work.components);
        Shape(input.Ghost(), data->metrics.Device(), data->metrics.NumCellProc() - data->metrics.NumCell(), data->n * work.components);
        Disjoint(input.Owned(), work);
        Disjoint(input.Ghost(), work);
        if (indicator)
        {
            Shape(*indicator, data->metrics.Device(), data->metrics.NumCell(), 1);
            Disjoint(*indicator, work);
        }
        if (transform)
            Characteristic(data, transform->get(), work);
        if (data->metrics.Dimension() == 2)
            Submit<2>(data, engine, stream, input, work, order, transform, region, indicator, threshold);
        else
            Submit<3>(data, engine, stream, input, work, order, transform, region, indicator, threshold);
    }

    void CartesianValidateCharacteristics(const std::shared_ptr<const ReconstructionData> &data, R::EagerEngine &engine,
                                          const R::ExecutionStream &stream, const FaceCharacteristicTransform &transform,
                                          ReconstructionWorkspace &work)
    {
        Workspace(data, engine, stream, work);
        Characteristic(data, transform, work);
        DNDS_check_throw_info(transform.validation == CharacteristicValidation::Queued, "queued characteristic validation requires a queued transform");
        if (!transform.count)
            return;
        R::SubmitArrays(engine, stream, [first = transform.first, count = transform.count](R::ExecutionContext context, auto left, auto right, auto status)
                        {
                const DeviceCharacteristicView matrices{left, right, first, count};
                if (context.device != R::Device::Host()) { LaunchValidateCharacteristics(context, matrices, status); return; }
                const auto result = OMP::ForRowsStatus(0, left.RowCount(), [&](index face) -> NumericalStatus
                {
                    real errorLR = 0, errorRL = 0, normLR = 0, normRL = 0;
                    for (index i = 0; i < count * count; ++i)
                        if (!std::isfinite(left(face, i)) || !std::isfinite(right(face, i))) return {NumericalError::InvalidInput, 0, face};
                    for (index i = 0; i < count; ++i) for (index j = 0; j < count; ++j)
                    {
                        real lr = 0, rl = 0;
                        for (index k = 0; k < count; ++k)
                        { lr += left(face, i + count * k) * right(face, k + count * j); rl += right(face, i + count * k) * left(face, k + count * j); }
                        normLR += lr * lr; normRL += rl * rl; lr -= i == j; rl -= i == j;
                        errorLR += lr * lr; errorRL += rl * rl;
                    }
                    return std::isfinite(errorLR) && std::isfinite(errorRL) && std::isfinite(normLR) && std::isfinite(normRL) &&
                           errorLR <= 1e-20 * std::min(normLR, real(count)) && errorRL <= 1e-20 * std::min(normRL, real(count))
                        ? NumericalStatus{} : NumericalStatus{NumericalError::InvalidInput, 0, face};
                });
                status(0, 0) = status(0, 0) || !result; }, R::Read(transform.forward), R::Read(transform.inverse), R::ReadWrite(work.deviceStatus));
    }
#ifndef DNDS_USE_CUDA
    void LaunchCartesianLimiter(R::ExecutionContext, CartesianLimiterView<2>, R::ArrayView<int>, index)
    {
        DNDS_check_throw_info(false, "Cartesian CUDA limiter unavailable");
    }
    void LaunchCartesianLimiter(R::ExecutionContext, CartesianLimiterView<3>, R::ArrayView<int>, index)
    {
        DNDS_check_throw_info(false, "Cartesian CUDA limiter unavailable");
    }
#endif
}
