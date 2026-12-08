#include "DNDS/Runtime/Execution/CUDAStream.hpp"
#include "DNDS/Runtime/Execution/KernelArguments.hpp"
#include "CFV/Detail/CartesianReconstructionKernels.hpp"
#include <cuda_runtime.h>

namespace DNDS::CFV::Detail
{
    namespace R = Runtime;
    namespace
    {
        /// Sweep-only projection of the retained shared bank. Matrix, secondary
        /// reconstruction and diagnostic-count descriptors are not operands.
        template <int dim>
        struct SweepBankArguments
        {
            R::ArrayView<const uint32_t> lookup, levelInteractions;
            R::ArrayView<const int32_t> boundaryZones;
            R::ArrayView<const real> inverse, coupling, rule, levelFactors;
            R::ArrayView<const Math::CartesianTaylorBasisParameters> parameters;
            int modes;
            unsigned height;
            const void *identity;
            const void *activityIdentity;
            bool hasInverse, hasCoupling, levelWeighted, directLevels;
            explicit SweepBankArguments(const CartesianReconstructionBankView<dim> &v,
                                        R::ArrayView<const Math::CartesianTaylorBasisParameters> reference)
                : lookup(v.lookup), levelInteractions(v.levelInteractions), boundaryZones(v.boundaryZones), inverse(v.inverse), coupling(v.coupling), rule(v.rule), levelFactors(v.levelFactors), parameters(reference),
                  modes(v.modes), height(v.height), identity(v.publicationIdentity),
                  activityIdentity(v.activityIdentity),
                  hasInverse(v.hasInverse), hasCoupling(v.hasCoupling), levelWeighted(v.levelWeighted), directLevels(v.directLevels) {}
            DNDS_DEVICE_CALLABLE CartesianReconstructionBankView<dim> Expand() const
            {
                CartesianReconstructionBankView<dim> v;
                v.lookup = lookup;
                v.levelInteractions = levelInteractions;
                v.boundaryZones = boundaryZones;
                v.inverse = inverse;
                v.coupling = coupling;
                v.rule = rule;
                v.levelFactors = levelFactors;
                v.basis = parameters(0, 0).basis;
                for (int mode = 0; mode < v.basis.size; ++mode)
                    v.moments[mode] = Math::CartesianTaylorBasisParameters::MonomialMean(v.basis.orders[mode]);
                v.modes = modes;
                v.height = height;
                v.publicationIdentity = identity;
                v.activityIdentity = activityIdentity;
                v.hasInverse = hasInverse;
                v.hasCoupling = hasCoupling;
                v.levelWeighted = levelWeighted;
                v.directLevels = directLevels;
                return v;
            }
        };
        /// Pass only topology used by the sweep. Expanding this borrowed
        /// descriptor makes no allocation and publishes no numerical cache.
        template <int dim>
        struct SweepArguments
        {
            using Mesh = Geom::Cartesian::CartesianMeshKernelView<dim>;
            decltype(Mesh::cellKeys) cellKeys;
            decltype(Mesh::faceKeys) faceKeys;
            decltype(Mesh::cellFaces) cellFaces;
            decltype(Mesh::faceCells) faceCells;
            decltype(Mesh::parentMaps) parentMaps;
            real rootSide;
            unsigned height;
            index owned, local;
            const void *identity;
            CartesianActiveFaceArguments activeFaces;
            SweepBankArguments<dim> bank;
            R::ArrayView<const LocalIndex> boundaries;
            R::ArrayView<const index> selected;
            R::PairReadView<real> mean, coefficients;
            R::ArrayView<const real> boundary, target, alpha;
            R::ArrayView<real> output;
            SpanView<const WorkerRowRanges> workers;
            SpanView<const LocalIndex> coreFirstPosition;
            index components, count, nq, coreCount;
            real relaxation;
            bool all, resetStatus, coreFirst, core;

            explicit SweepArguments(const CartesianReconstructionKernelView<dim> &v)
                : cellKeys(v.geometry.mesh.cellKeys), faceKeys(v.geometry.mesh.faceKeys),
                  cellFaces(v.geometry.mesh.cellFaces), faceCells(v.geometry.mesh.faceCells), parentMaps(v.geometry.mesh.parentMaps),
                  rootSide(v.geometry.mesh.root.side), height(v.geometry.mesh.height), owned(v.geometry.mesh.ownedCells),
                  local(v.geometry.mesh.localCells), identity(v.geometry.mesh.publicationIdentity), activeFaces(v.geometry.activeFaces), bank(v.bank, v.basis),
                  boundaries(v.boundaryFaces), selected(v.selected), mean(v.mean), coefficients(v.coefficients),
                  boundary(v.boundary), target(v.target), alpha(v.alpha), output(v.output), workers(v.workers), coreFirstPosition(v.coreFirstPosition),
                  components(v.components), count(v.count), nq(v.geometry.faceRule.RowCount()), coreCount(v.coreCount),
                  relaxation(v.relaxation), all(v.all), resetStatus(v.resetStatus), coreFirst(v.coreFirst), core(v.core) {}

            DNDS_DEVICE_CALLABLE CartesianReconstructionKernelView<dim> Expand() const
            {
                CartesianReconstructionKernelView<dim> v;
                v.geometry.mesh.cellKeys = cellKeys;
                v.geometry.mesh.faceKeys = faceKeys;
                v.geometry.mesh.cellFaces = cellFaces;
                v.geometry.mesh.faceCells = faceCells;
                v.geometry.mesh.parentMaps = parentMaps;
                v.geometry.mesh.root.side = rootSide;
                v.geometry.mesh.height = height;
                v.geometry.mesh.ownedCells = owned;
                v.geometry.mesh.localCells = local;
                v.geometry.mesh.publicationIdentity = identity;
                v.geometry.activeFaces = activeFaces.Expand();
                // Sweep uses only the shared rule count; Injection uses bank.rule.
                v.geometry.faceRule.rows = nq;
                v.bank = bank.Expand();
                v.boundaryFaces = boundaries;
                v.selected = selected;
                v.mean = mean;
                v.coefficients = coefficients;
                v.boundary = boundary;
                v.target = target;
                v.alpha = alpha;
                v.output = output;
                v.workers = workers;
                v.coreFirstPosition = coreFirstPosition;
                v.components = components;
                v.count = count;
                v.coreCount = coreCount;
                v.relaxation = relaxation;
                v.all = all;
                v.resetStatus = resetStatus;
                v.coreFirst = coreFirst;
                v.core = core;
                return v;
            }
        };

        template <int dim>
        struct SampleArguments
        {
            using Mesh = Geom::Cartesian::CartesianMeshKernelView<dim>;
            decltype(Mesh::cellKeys) keys;
            decltype(Mesh::root) root;
            unsigned height;
            index local;
            R::ArrayView<const Math::CartesianTaylorBasisParameters> basis;
            R::ArrayView<const uint8_t> active;
            R::PairReadView<real> mean, coefficients;
            R::ArrayView<real> output;
            index components;
            explicit SampleArguments(const CartesianReconstructionKernelView<dim> &v)
                : keys(v.geometry.mesh.cellKeys), root(v.geometry.mesh.root), height(v.geometry.mesh.height),
                  local(v.geometry.mesh.localCells), basis(v.basis), active(v.sampleActive), mean(v.mean), coefficients(v.coefficients),
                  output(v.output), components(v.components) {}
            DNDS_DEVICE_CALLABLE CartesianReconstructionKernelView<dim> Expand() const
            {
                CartesianReconstructionKernelView<dim> v;
                v.geometry.mesh.cellKeys = keys;
                v.geometry.mesh.root = root;
                v.geometry.mesh.height = height;
                v.geometry.mesh.localCells = local;
                v.basis = basis;
                v.sampleActive = active;
                v.mean = mean;
                v.coefficients = coefficients;
                v.output = output;
                v.components = components;
                return v;
            }
        };

        __global__ void ValidatePenalty(R::ArrayView<const uint8_t> active, R::ArrayView<const real> target, R::ArrayView<const real> alpha, R::ArrayView<int> status)
        {
            for (index cell = index(blockIdx.x) * blockDim.x + threadIdx.x; cell < target.RowCount(); cell += index(gridDim.x) * blockDim.x)
                if (active(cell, 0) && !CartesianPenaltyValid(target, alpha, cell))
                    atomicExch(&status(0, 0), 1);
        }
        __global__ void CommitActive(R::ArrayView<const uint8_t> active, R::ArrayView<const real> input,
                                     R::ArrayView<real> output, R::ArrayView<const int> status)
        {
            if (status(0, 0))
                return;
            for (index row = index(blockIdx.x) * blockDim.x + threadIdx.x; row < output.RowCount(); row += index(gridDim.x) * blockDim.x)
                if (active(row, 0))
                    for (index column = 0; column < output.Width(); ++column)
                        output(row, column) = input(row, column);
        }
        template <int dim, bool Ordered, bool Limited>
        __global__ void Sweep(SweepArguments<dim> arguments, R::ArrayView<int> status)
        {
            const auto view = arguments.Expand();
            // Earlier core failure leaves the entire sweep unusable. A stream
            // dependency makes that status visible before dependent execution.
            if constexpr (Ordered || Limited)
                if ((Limited || !view.resetStatus) && atomicAdd(&status(0, 0), 0))
                    return;
            // For SOR one thread processes one immutable logical worker at a
            // time. CUDA block dimensions do not change the mathematical order.
            for (index row = index(blockIdx.x) * blockDim.x + threadIdx.x; row < view.count; row += index(gridDim.x) * blockDim.x)
                if (!view.template Sweep<Ordered, Limited>(row))
                    atomicExch(&status(0, 0), 1);
        }
        template <int dim, bool IdentityFrame>
        __global__ void Sample(SampleArguments<dim> arguments, R::ArrayView<const index> cells,
                               R::ArrayView<const real> points, int derivative, R::ArrayView<int> status)
        {
            const auto view = arguments.Expand();
            for (index row = index(blockIdx.x) * blockDim.x + threadIdx.x; row < cells.RowCount(); row += index(gridDim.x) * blockDim.x)
                if (!view.template Sample<IdentityFrame>(row, cells, points, derivative))
                    atomicExch(&status(0, 0), 1);
        }
        template <int dim>
        void LaunchSweep(R::ExecutionContext context, const CartesianReconstructionKernelView<dim> &view, R::ArrayView<int> status)
        {
            R::CheckKernelArgumentBudget<SweepArguments<dim>, decltype(status)>();
            const auto stream = R::CUDAStream(context);
            if (view.resetStatus)
                DNDS_check_throw_info(cudaMemsetAsync(status.data, 0, sizeof(int), stream) == cudaSuccess, "Cartesian status initialization failed");
            if (view.limited && view.target.RowCount())
            {
                R::CheckKernelArgumentBudget<decltype(view.geometry.activeFaces.active), decltype(view.target), decltype(view.alpha), decltype(status)>();
                ValidatePenalty<<<unsigned(std::min<index>(256, (view.target.RowCount() + 127) / 128)), 128, 0, stream>>>(view.geometry.activeFaces.active, view.target, view.alpha, status);
            }
            if (view.count)
            {
                const unsigned blocks = unsigned(std::min<index>(256, (view.count + 127) / 128));
                const auto launch = [&](auto ordered)
                {
                    if (view.limited)
                        Sweep<dim, decltype(ordered)::value, true><<<blocks, 128, 0, stream>>>(SweepArguments<dim>(view), status);
                    else
                        Sweep<dim, decltype(ordered)::value, false><<<blocks, 128, 0, stream>>>(SweepArguments<dim>(view), status);
                };
                if (view.sor)
                    launch(std::true_type{});
                else
                    launch(std::false_type{});
            }
            DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "Cartesian reconstruction CUDA launch failed");
        }
        template <int dim>
        void LaunchSample(R::ExecutionContext context, const CartesianReconstructionKernelView<dim> &view,
                          R::ArrayView<const index> cells, R::ArrayView<const real> points, int derivative,
                          bool identity, R::ArrayView<int> status)
        {
            R::CheckKernelArgumentBudget<SampleArguments<dim>, decltype(cells), decltype(points), int, decltype(status)>();
            const auto stream = R::CUDAStream(context);
            DNDS_check_throw_info(cudaMemsetAsync(status.data, 0, sizeof(int), stream) == cudaSuccess, "Cartesian sample status initialization failed");
            if (cells.RowCount())
            {
                const unsigned blocks = unsigned(std::min<index>(256, (cells.RowCount() + 127) / 128));
                if (identity)
                    Sample<dim, true><<<blocks, 128, 0, stream>>>(SampleArguments<dim>(view), cells, points, derivative, status);
                else
                    Sample<dim, false><<<blocks, 128, 0, stream>>>(SampleArguments<dim>(view), cells, points, derivative, status);
            }
            DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "Cartesian sampling CUDA launch failed");
        }
    }
    void LaunchCartesianSweep(R::ExecutionContext context, CartesianReconstructionKernelView<2> view, R::ArrayView<int> status)
    {
        LaunchSweep(context, view, status);
    }
    void LaunchCartesianSweep(R::ExecutionContext context, CartesianReconstructionKernelView<3> view, R::ArrayView<int> status)
    {
        LaunchSweep(context, view, status);
    }
    void LaunchCartesianCommit(R::ExecutionContext context, R::ArrayView<const uint8_t> active,
                               R::ArrayView<const real> input, R::ArrayView<real> output, R::ArrayView<const int> status)
    {
        R::ValidateViewDevices(context.device, active, input, output, status);
        R::CheckKernelArgumentBudget<decltype(active), decltype(input), decltype(output), decltype(status)>();
        if (output.RowCount())
            CommitActive<<<unsigned(std::min<index>(256, (output.RowCount() + 127) / 128)), 128, 0, R::CUDAStream(context)>>>(active, input, output, status);
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "Cartesian active reconstruction commit launch failed");
    }
    void LaunchCartesianSample(R::ExecutionContext context, CartesianReconstructionKernelView<2> view,
                               R::ArrayView<const index> cells, R::ArrayView<const real> points, int derivative, bool identity, R::ArrayView<int> status)
    {
        LaunchSample(context, view, cells, points, derivative, identity, status);
    }
    void LaunchCartesianSample(R::ExecutionContext context, CartesianReconstructionKernelView<3> view,
                               R::ArrayView<const index> cells, R::ArrayView<const real> points, int derivative, bool identity, R::ArrayView<int> status)
    {
        LaunchSample(context, view, cells, points, derivative, identity, status);
    }
}
