#include "CFV/Detail/CartesianReconstruction.hpp"
#include "CFV/Detail/CartesianReconstructionKernels.hpp"
#include "CFV/Detail/CartesianBasisRead.hpp"
#include "CFV/Detail/ReconstructionDeviceKernels.hpp"
#include "DNDS/Runtime/Execution/EagerArrayBatch.hpp"
#include "DNDS/Runtime/Execution/CUDAExecution.hpp"
#include "DNDS/Core/NumericalStatus.hpp"

namespace DNDS::CFV::Detail
{
    namespace R = Runtime;
    namespace
    {
        template <class T>
        void CheckShape(const R::Array<T> &array, index rows, index width, R::Device device)
        {
            DNDS_check_throw_info(array.IsValid() && array.GetDevice() == device && !array.Layout().IsVariable() &&
                                      array.RowCount() == rows && index(array.Layout().Width()) == width,
                                  "Cartesian reconstruction operand shape/placement mismatch");
        }
        void CheckWorkspace(const std::shared_ptr<const ReconstructionData> &data, const ReconstructionWorkspace &work)
        {
            DNDS_check_throw_info(work.plan == data && work.components > 0,
                                  "Cartesian reconstruction workspace belongs to another plan/profile");
            data->metrics.ValidateField(work.temporary, data->n * work.components);
            DNDS_check_throw_info(work.temporary.Owned().GetDevice() == data->metrics.Device(), "Cartesian workspace device mismatch");
            CheckShape(work.deviceStatus, 1, 1, data->metrics.Device());
        }
        void CheckInputs(const std::shared_ptr<const ReconstructionData> &data, const FVField &mean, const FVField &input, index components)
        {
            data->metrics.ValidateField(mean, components);
            data->metrics.ValidateField(input, data->n * components);
            for (const auto *array : {&mean.Owned(), &mean.Ghost(), &input.Owned(), &input.Ghost()})
                DNDS_check_throw_info(array->GetDevice() == data->metrics.Device(), "Cartesian reconstruction input device mismatch");
        }
        void CheckStream(const std::shared_ptr<const ReconstructionData> &data, R::EagerEngine &engine, const R::ExecutionStream &stream)
        {
            data->metrics.Validate();
            DNDS_check_throw_info(engine.Owns(stream) && stream.Context().device == data->metrics.Device(),
                                  "Cartesian reconstruction needs a matching managed execution stream");
        }
        void Disjoint(const R::Array<real> &output, const R::Array<real> &input)
        {
            DNDS_check_throw_info(output.Identity() != input.Identity() &&
                                      !Algebra::Detail::Overlaps(output.Storage(), input.Storage()),
                                  "Cartesian reconstruction output aliases input");
        }

        template <int dim>
        struct Read
        {
            std::shared_ptr<const ReconstructionData> owner;
            FiniteVolumeRead geometry;
            typename CartesianReconstructionBank<dim>::Read bank;
            std::optional<CartesianSweepStorage::Read> sweeps;
            R::Array<CartesianRadialReconstructionParameters>::ReadLease radialParameters;
            R::Array<real>::ReadLease radialBoundaryWeights;
            std::optional<typename R::Array<CartesianReconstructionLaunchView<dim>>::ReadLease> launchDescriptor;
            R::Array<LocalIndex>::ReadLease boundaries;
            R::Array<index>::ReadLease selected;
            R::Array<Math::CartesianTaylorBasisParameters>::ReadLease basis;
            std::optional<R::Array<WorkerRowRanges>::ReadLease> workers;
            std::optional<R::Array<LocalIndex>::ReadLease> positions;
            CartesianReconstructionKernelView<dim> view;

            Read(std::shared_ptr<const ReconstructionData> data, R::ExecutionContext context, ReconstructionRegion region)
                : owner(std::move(data)), geometry(owner->metrics.AcquireRead(context)),
                  bank(std::get<CartesianReconstructionBank<dim>>(owner->Cartesian()->bank).AcquireRead(context)),
                  radialParameters(owner->Cartesian()->radialParameters.Read(context)),
                  radialBoundaryWeights(owner->Cartesian()->radialBoundaryWeights.Read(context)),
                  boundaries(owner->Cartesian()->boundaryFaces.Read(context)),
                  selected((region == ReconstructionRegion::Core ? owner->Cartesian()->core : owner->Cartesian()->dependent).Read(context)),
                  basis(owner->Cartesian()->basis.Read(context))
            {
                geometry.VisitTyped([&](const auto &values)
                                    {
                    if constexpr (std::is_same_v<std::decay_t<decltype(values)>, CartesianFiniteVolumeView<dim>>)
                        view.geometry = values; });
                view.bank = bank.View();
                if (owner->capabilities.sweeps)
                {
                    launchDescriptor.emplace(std::get<R::Array<CartesianReconstructionLaunchView<dim>>>(owner->Cartesian()->launchDescriptor).Read(context));
                    view.launchDescriptor = launchDescriptor->View();
                }
                view.radialParameters = radialParameters.View();
                view.radialBoundaryWeights = radialBoundaryWeights.View();
                if (owner->Cartesian()->sweeps)
                {
                    sweeps.emplace(owner->Cartesian()->sweeps->AcquireRead(context));
                    view.sweep = sweeps->View();
                }
                std::get<CartesianReconstructionBank<dim>>(owner->Cartesian()->bank).ValidateFor(view.geometry.NumericalTopology());
                view.boundaryFaces = boundaries.View();
                view.selected = selected.View();
                view.basis = basis.View();
                view.all = region == ReconstructionRegion::All;
                view.resetStatus = region != ReconstructionRegion::HaloDependent;
                view.count = view.all ? owner->metrics.NumCell() : view.selected.RowCount();
                view.relaxation = owner->settings.jacobiRelax;
                view.cudaSweepThreads = owner->settings.cudaSweep.threads;
                view.cudaSweepBlocks = owner->settings.cudaSweep.gridBlocks;
                view.quantizedSweepMaps = owner->Cartesian()->sweepPrecision == ReconstructionMatrixPrecision::FP32;
                view.sor = owner->settings.SORInstead;
                view.coreFirst = !view.all || owner->settings.coreFirst;
                view.core = region == ReconstructionRegion::Core;
                if (view.sor)
                {
                    const auto &payload = *owner->Cartesian();
                    workers.emplace(payload.sorWorkers.Read(context));
                    positions.emplace(payload.sorPositions.Read(context));
                    const auto ranges = workers->template View<R::FixedRows<1>>();
                    const auto order = positions->template View<R::FixedRows<1>>();
                    view.workers = {ranges.data, ranges.RowCount()};
                    view.coreFirstPosition = {order.data, order.RowCount()};
                    view.coreCount = payload.sorCoreCount;
                    view.count = view.workers.size();
                }
            }
            void Complete(R::ExecutionContext context)
            {
                const auto done = R::Completion::Record(context);
                geometry.Complete(done);
                bank.Complete(done);
                if (sweeps)
                    sweeps->Complete(done);
                radialParameters.Complete(done);
                radialBoundaryWeights.Complete(done);
                if (launchDescriptor)
                    launchDescriptor->Complete(done);
                boundaries.Complete(done);
                selected.Complete(done);
                basis.Complete(done);
                if (workers)
                    workers->Complete(done);
                if (positions)
                    positions->Complete(done);
            }
        };

        template <int dim>
        void SubmitSweep(const std::shared_ptr<const ReconstructionData> &data, R::EagerEngine &engine,
                         const R::ExecutionStream &stream, const FVField &mean, const FVField &input,
                         ReconstructionWorkspace &work, const ReconstructionBoundaryValues &boundary, ReconstructionRegion region,
                         const FVField *target, const R::Array<real> *alpha, ReconstructionDeviceKernel kernel)
        {
            auto retained = std::make_shared<Read<dim>>(data, stream.Context(), region);
            auto view = retained->view;
            view.components = work.components;
            view.kernel = kernel;
            view.limited = target != nullptr;
            using Operand = R::ArrayOperand<real, false>;
            std::vector<Operand> inputs{R::Read(mean.Owned()), R::Read(input.Owned()), R::Read(boundary.values)};
            if (region != ReconstructionRegion::Core)
            {
                inputs.push_back(R::Read(mean.Ghost()));
                inputs.push_back(R::Read(input.Ghost()));
            }
            const index targetSlot = target ? index(inputs.size()) : -1;
            if (target)
            {
                inputs.push_back(R::Read(target->Owned()));
                inputs.push_back(R::Read(*alpha));
            }
            std::vector<R::ArrayOperand<real, true>> outputs{
                view.sor && region == ReconstructionRegion::HaloDependent ? R::ReadWrite(work.temporary.Owned())
                                                                          : R::Write(work.temporary.Owned())};
            R::SubmitArrayBatch(engine, stream, [retained, view, region, targetSlot](R::ExecutionContext context, auto reads, auto writes, auto status) mutable
                                {
                    view.mean = {reads[0], region == ReconstructionRegion::Core ? R::ArrayView<const real>{} : reads[3]};
                    view.coefficients = {reads[1], region == ReconstructionRegion::Core ? R::ArrayView<const real>{} : reads[4]};
                    view.boundary = reads[2];
                    view.output = writes[0];
                    if (targetSlot >= 0)
                    {
                        view.target = reads[targetSlot];
                        view.alpha = reads[targetSlot + 1];
                    }
                    if (context.device == R::Device::Host())
                    {
                        // A failed core worker may leave predecessors unwritten.
                        // Keep the failure sticky and do not consume those rows.
                        if ((view.sor || view.limited) && !view.resetStatus && status(0, 0))
                        {
                            retained->Complete(context);
                            return;
                        }
                        if (view.limited)
                        {
                            const auto valid = OMP::ForRowsStatus(0, view.target.RowCount(), [&](index cell) -> NumericalStatus
                            { return view.ValidPenalty(cell) ? NumericalStatus{} : NumericalStatus{NumericalError::InvalidInput, 0, cell}; });
                            status(0, 0) = valid ? 0 : 1;
                            if (!valid)
                            {
                                retained->Complete(context);
                                return;
                            }
                        }
                        const auto run = [&](auto ordered, auto limited)
                        {
                            return OMP::ForRowsStatus(0, view.count, [&](index row) -> NumericalStatus
                            { return view.template Sweep<decltype(ordered)::value, decltype(limited)::value>(row) ? NumericalStatus{} :
                                     NumericalStatus{NumericalError::InvalidInput, 0, row}; });
                        };
                        const auto policy = [&](auto ordered)
                        { return view.limited ? run(ordered, std::true_type{}) : run(ordered, std::false_type{}); };
                        const auto result = view.sor ? policy(std::true_type{}) : policy(std::false_type{});
                        status(0, 0) = (!view.resetStatus && status(0, 0)) || !result;
                    }
                    else LaunchCartesianSweep(context, view, status);
                    retained->Complete(context); }, std::move(inputs), std::move(outputs), std::make_tuple(R::ReadWrite(work.deviceStatus)));
        }

        template <int dim>
        void SubmitSample(const std::shared_ptr<const ReconstructionData> &data, R::EagerEngine &engine,
                          const R::ExecutionStream &stream, const FVField &mean, const FVField &coefficients,
                          const R::Array<index> &cells, const R::Array<real> &points, R::Array<real> &values,
                          int derivative, R::Array<int> &status)
        {
            const auto &payload = *data->Cartesian();
            const CartesianBasisPublication publication(data->metrics, payload.basis, data->settings.maxOrder, payload.identityAxes,
                                                        payload.referenceFaceBasis, payload.cachedDerivatives, payload.nq);
            auto retained = std::make_shared<CartesianBasisRead>(publication.AcquireRead(stream.Context()));
            CartesianReconstructionKernelView<dim> view;
            retained->VisitTyped([&](const auto &basis)
                                 {
                if constexpr (std::is_same_v<std::decay_t<decltype(basis)>, CartesianPointBasisView<dim>>)
                {
                    view.geometry.mesh = basis.mesh.Geometry();
                    view.basis = basis.parameters;
                    view.sampleActive = basis.active;
                } });
            view.components = mean.Owned().Layout().Width();
            const bool identity = data->Cartesian()->identityAxes;
            R::SubmitArrays(engine, stream, [retained, view, identity, derivative](R::ExecutionContext context, auto mo, auto mg, auto co, auto cg, auto ids, auto coordinates, auto output, auto result) mutable
                            {
                    view.mean = {mo, mg}; view.coefficients = {co, cg}; view.output = output;
                    if (context.device == R::Device::Host())
                    {
                        const auto run = [&](auto frame)
                        {
                            return OMP::ForRowsStatus(0, ids.RowCount(), [&](index row) -> NumericalStatus
                            { return view.template Sample<decltype(frame)::value>(row, ids, coordinates, derivative) ?
                                     NumericalStatus{} : NumericalStatus{NumericalError::InvalidInput, 0, row}; });
                        };
                        const auto success = identity ? run(std::true_type{}) : run(std::false_type{});
                        result(0, 0) = success ? 0 : 1;
                    }
                    else LaunchCartesianSample(context, view, ids, coordinates, derivative, identity, result);
                    retained->Complete(R::Completion::Record(context)); }, R::Read(mean.Owned()), R::Read(mean.Ghost()), R::Read(coefficients.Owned()), R::Read(coefficients.Ghost()), R::Read(cells), R::Read(points), R::Write(values), R::Write(status));
        }
    }

    bool CartesianSupportsKernel(const std::shared_ptr<const ReconstructionData> &data, ReconstructionDeviceKernel kernel)
    {
        if (!data || !data->capabilities.sweeps)
            return false;
        const bool quantized = data->Cartesian()->sweepPrecision == ReconstructionMatrixPrecision::FP32;
        const auto device = data->metrics.Device();
        if (device == R::Device::Host())
            return !quantized && kernel == ReconstructionDeviceKernel::FP64;
#ifndef DNDS_USE_CUDA
        return false;
#else
        if (device.space != R::MemorySpace::CUDA)
            return false;
        // Ordered worker sweeps are an additional Cartesian operation. A
        // warp/CTA Jacobi launch must not silently change their dependency order.
        if (data->settings.SORInstead)
            return !quantized && kernel == ReconstructionDeviceKernel::FP64;
        const auto &storage = data->settings.storage;
        if (kernel == ReconstructionDeviceKernel::FP64 || kernel == ReconstructionDeviceKernel::FP64V2)
            return !quantized;
        if (IsV2Sweep(kernel))
            return !quantized && !storage.inverseTriangle &&
                   (kernel != ReconstructionDeviceKernel::FP64V2MMA || (data->n >= 5 && FP64TensorCoreAvailable(device)));
#    ifndef DNDS_CFV_CUDA_ENABLE_V1_KERNELS
        return false;
#    else
        const bool pipelined = kernel == ReconstructionDeviceKernel::FP64Pipelined ||
                               kernel == ReconstructionDeviceKernel::FP32Pipelined || kernel == ReconstructionDeviceKernel::TF32Pipelined ||
                               kernel == ReconstructionDeviceKernel::FloatFloatPipelined || kernel == ReconstructionDeviceKernel::FP64TensorCoreAsync;
        if (pipelined && !TF32TensorCoreAvailable(device))
            return false;
        if (storage.PackedRawB() || storage.PackedInverse())
            return kernel == ReconstructionDeviceKernel::FP64Pipelined;
        const bool comparison = data->n == 19 && !storage.Raw();
        if (quantized)
            return comparison && (kernel == ReconstructionDeviceKernel::FP32 || kernel == ReconstructionDeviceKernel::FP32Pipelined ||
                                  kernel == ReconstructionDeviceKernel::FP32FullAccumulation ||
#        ifdef DNDS_USE_CCCL_COMPUTE
                                  kernel == ReconstructionDeviceKernel::FP32FloatFloatAccumulation ||
#        endif
                                  ((kernel == ReconstructionDeviceKernel::TF32TensorCore || kernel == ReconstructionDeviceKernel::TF32Pipelined) && TF32TensorCoreAvailable(device)));
        return kernel == ReconstructionDeviceKernel::FP64Pipelined ||
               (comparison && (kernel == ReconstructionDeviceKernel::FP64MatrixShared ||
#        ifdef DNDS_USE_CCCL_COMPUTE
                               kernel == ReconstructionDeviceKernel::FloatFloatPipelined ||
#        endif
                               (kernel == ReconstructionDeviceKernel::FP64TensorCoreAsync && FP64TensorCoreAvailable(device))));
#    endif
#endif
    }

    void CartesianSubmitSweep(const std::shared_ptr<const ReconstructionData> &data, R::EagerEngine &engine,
                              const R::ExecutionStream &stream, const FVField &mean, const FVField &input,
                              ReconstructionWorkspace &work, const ReconstructionBoundaryValues &boundary,
                              ReconstructionRegion region, ReconstructionDeviceKernel kernel,
                              const FVField *target, const R::Array<real> *alpha)
    {
        CheckStream(data, engine, stream);
        DNDS_check_throw_info(CartesianSupportsKernel(data, kernel), "Cartesian reconstruction selector is incompatible with prepared storage, device or build");
        DNDS_check_throw_info((kernel != ReconstructionDeviceKernel::FP64V2SIMT && kernel != ReconstructionDeviceKernel::FP64V2MMA) ||
                                  (work.components >= 4 && work.components <= 7),
                              "forced V2 sweep requires 4..7 components; use automatic V2 or FP64 for general widths");
        CheckWorkspace(data, work);
        CheckInputs(data, mean, input, work.components);
        DNDS_check_throw_info(bool(target) == bool(alpha), "Cartesian limited reconstruction requires target and alpha together");
        DNDS_check_throw_info(!target || kernel == ReconstructionDeviceKernel::FP64 || IsV2Sweep(kernel) ||
                                  kernel == ReconstructionDeviceKernel::FP64Pipelined,
                              "limited Cartesian reconstruction requires FP64, V2 or FP64Pipelined arithmetic, as for unstructured reconstruction");
        DNDS_check_throw_info(region == ReconstructionRegion::All || region == ReconstructionRegion::Core || region == ReconstructionRegion::HaloDependent,
                              "invalid Cartesian reconstruction work region");
        data->workPartition->Validate();
        DNDS_check_throw_info(boundary.plan == data->identity, "Cartesian boundary values belong to another plan");
        CheckShape(boundary.values, data->Cartesian()->boundaryFaces.RowCount() * data->Cartesian()->nq, work.components, data->metrics.Device());
        for (const auto *array : {&mean.Owned(), &mean.Ghost(), &input.Owned(), &input.Ghost(), &boundary.values})
            Disjoint(work.temporary.Owned(), *array);
        if (target)
        {
            data->metrics.ValidateField(*target, data->n * work.components);
            DNDS_check_throw_info(target->Device() == data->metrics.Device(), "Cartesian penalty target device mismatch");
            CheckShape(*alpha, data->metrics.NumCell(), 1, data->metrics.Device());
            for (const auto *array : {&target->Owned(), &target->Ghost(), alpha})
                Disjoint(work.temporary.Owned(), *array);
        }
        if (data->metrics.Dimension() == 2)
            SubmitSweep<2>(data, engine, stream, mean, input, work, boundary, region, target, alpha, kernel);
        else
            SubmitSweep<3>(data, engine, stream, mean, input, work, boundary, region, target, alpha, kernel);
    }

    void CartesianSubmitCommit(const std::shared_ptr<const ReconstructionData> &data, R::EagerEngine &engine,
                               const R::ExecutionStream &stream, FVField &coefficients, ReconstructionWorkspace &work)
    {
        CheckStream(data, engine, stream);
        CheckWorkspace(data, work);
        data->metrics.ValidateField(coefficients, data->n * work.components);
        DNDS_check_throw_info(coefficients.Owned().GetDevice() == data->metrics.Device(), "Cartesian commit device mismatch");
        Disjoint(coefficients.Owned(), work.temporary.Owned());
        auto retained = std::make_shared<FiniteVolumeRead>(data->metrics.AcquireRead(stream.Context()));
        R::ArrayView<const uint8_t> active;
        retained->VisitTyped([&](const auto &view)
                             { if constexpr (!std::is_same_v<std::decay_t<decltype(view)>, FiniteVolumeHostView>) active = view.activeFaces.active; });
        R::SubmitArrays(engine, stream, [data, retained, active](R::ExecutionContext context, auto input, auto output, auto status)
                        {
            if (context.device == R::Device::Host())
            {
                if (!status(0, 0))
                    OMP::ForRows(0, output.RowCount(), [&](index row)
                    { if (active(row, 0)) for (index column = 0; column < output.Width(); ++column) output(row, column) = input(row, column); });
            }
            else LaunchCartesianCommit(context, active, input, output, status);
            retained->Complete(R::Completion::Record(context)); }, R::Read(work.temporary.Owned()), R::Write(coefficients.Owned()), R::Read(work.deviceStatus));
    }

    void CartesianCheckStatus(const std::shared_ptr<const ReconstructionData> &data, const ReconstructionWorkspace &work)
    {
        CheckWorkspace(data, work);
        const auto host = work.deviceStatus.To(R::Device::Host(), {data->metrics.Device(), nullptr});
        const auto read = host.Read();
        DNDS_check_throw_info(read.View()(0, 0) == 0, "Cartesian reconstruction produced an invalid or nonfinite result");
    }

    void CartesianEvaluate(const std::shared_ptr<const ReconstructionData> &data, const FVField &mean, const FVField &coefficients,
                           const R::Array<index> &cells, const R::Array<real> &points, R::Array<real> &values, int derivative)
    {
        data->metrics.Validate();
        const auto device = data->metrics.Device();
        const index components = mean.Owned().Layout().Width();
        CheckInputs(data, mean, coefficients, components);
        DNDS_check_throw_info(derivative >= 0 && derivative <= data->n, "unsupported Cartesian derivative ordinal");
        CheckShape(cells, cells.RowCount(), 1, device);
        CheckShape(points, cells.RowCount(), 3, device);
        CheckShape(values, cells.RowCount(), components, device);
        for (const auto *array : {&mean.Owned(), &mean.Ghost(), &coefficients.Owned(), &coefficients.Ghost(), &points})
            Disjoint(values, *array);
        R::Array<int> status(R::RowLayout::Dense(1, 1), device);
        R::EagerEngine engine;
        const auto stream = device == R::Device::Host() ? engine.CreateCPUStream() : engine.CreateStream(std::make_shared<R::CUDALauncher>(device.ordinal));
        if (data->metrics.Dimension() == 2)
            SubmitSample<2>(data, engine, stream, mean, coefficients, cells, points, values, derivative, status);
        else
            SubmitSample<3>(data, engine, stream, mean, coefficients, cells, points, values, derivative, status);
        engine.Synchronize();
        const auto host = status.To(R::Device::Host(), {device, nullptr});
        const auto read = host.Read();
        DNDS_check_throw_info(read.View()(0, 0) == 0, "Cartesian sampling received an invalid cell or nonfinite result");
    }

#ifndef DNDS_USE_CUDA
    void LaunchCartesianCommit(R::ExecutionContext, R::ArrayView<const uint8_t>, R::ArrayView<const real>,
                               R::ArrayView<real>, R::ArrayView<const int>)
    {
        DNDS_check_throw_info(false, "Cartesian CUDA reconstruction commit unavailable");
    }
    void LaunchCartesianSweep(R::ExecutionContext, CartesianReconstructionKernelView<2>, R::ArrayView<int>)
    {
        DNDS_check_throw_info(false, "Cartesian CUDA reconstruction unavailable");
    }
    void LaunchCartesianSweep(R::ExecutionContext, CartesianReconstructionKernelView<3>, R::ArrayView<int>)
    {
        DNDS_check_throw_info(false, "Cartesian CUDA reconstruction unavailable");
    }
    void LaunchCartesianSample(R::ExecutionContext, CartesianReconstructionKernelView<2>, R::ArrayView<const index>, R::ArrayView<const real>, int, bool, R::ArrayView<int>)
    {
        DNDS_check_throw_info(false, "Cartesian CUDA sampling unavailable");
    }
    void LaunchCartesianSample(R::ExecutionContext, CartesianReconstructionKernelView<3>, R::ArrayView<const index>, R::ArrayView<const real>, int, bool, R::ArrayView<int>)
    {
        DNDS_check_throw_info(false, "Cartesian CUDA sampling unavailable");
    }
#endif
}
