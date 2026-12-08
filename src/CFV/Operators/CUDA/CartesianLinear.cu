#include "CFV/Detail/CartesianLinearKernels.hpp"
#include "DNDS/Runtime/Execution/CUDAStream.hpp"
#include "DNDS/Runtime/Execution/KernelArguments.hpp"
#include <cuda_runtime.h>

namespace DNDS::CFV::Detail
{
    namespace R = Runtime;
    namespace
    {
        /// Pass only key/incidence geometry used by these original operators.
        template <int dim>
        struct Arguments
        {
            using Mesh = Geom::Cartesian::CartesianMeshKernelView<dim>;
            decltype(Mesh::cellKeys) cells, faces;
            decltype(Mesh::cellFaces) cellFaces, faceCells;
            decltype(Mesh::parentMaps) parents;
            real rootSide;
            unsigned height;
            index owned, local;
            const void *identity;
            CartesianActiveFaceArguments activeFaces;
            CartesianReconstructionBankView<dim> bank;
            R::ArrayView<const LocalIndex> boundaries;
            R::PairReadView<real> input;
            R::ArrayView<const real> rhs, boundary;
            R::ArrayView<real> output;
            index components, nq;
            explicit Arguments(const CartesianLinearView<dim> &v)
                : cells(v.mesh.cellKeys), faces(v.mesh.faceKeys), cellFaces(v.mesh.cellFaces), faceCells(v.mesh.faceCells),
                  parents(v.mesh.parentMaps), rootSide(v.mesh.root.side), height(v.mesh.height), owned(v.mesh.ownedCells), local(v.mesh.localCells),
                  identity(v.mesh.publicationIdentity), activeFaces(v.activeFaces), bank(v.bank), boundaries(v.boundaryFaces), input(v.input), rhs(v.rhs),
                  boundary(v.boundary), output(v.output), components(v.components), nq(v.nq) {}
            DNDS_DEVICE_CALLABLE CartesianLinearView<dim> Expand() const
            {
                CartesianLinearView<dim> v;
                v.mesh.cellKeys = cells;
                v.mesh.faceKeys = faces;
                v.mesh.cellFaces = cellFaces;
                v.mesh.faceCells = faceCells;
                v.mesh.parentMaps = parents;
                v.mesh.root.side = rootSide;
                v.mesh.height = height;
                v.mesh.ownedCells = owned;
                v.mesh.localCells = local;
                v.mesh.publicationIdentity = identity;
                v.activeFaces = activeFaces.Expand();
                v.bank = bank;
                v.boundaryFaces = boundaries;
                v.input = input;
                v.rhs = rhs;
                v.boundary = boundary;
                v.output = output;
                v.components = components;
                v.nq = nq;
                return v;
            }
        };
        template <int dim, CartesianLinearOperation operation>
        __global__ void Evaluate(Arguments<dim> arguments, R::ArrayView<int> status)
        {
            const auto view = arguments.Expand();
            for (index row = index(blockIdx.x) * blockDim.x + threadIdx.x; row < view.mesh.ownedCells; row += index(gridDim.x) * blockDim.x)
                if (!view.template Evaluate<operation>(row))
                    atomicExch(&status(0, 0), 1);
        }
        template <int dim>
        void Launch(R::ExecutionContext context, CartesianLinearView<dim> view, CartesianLinearOperation operation, R::ArrayView<int> status)
        {
            DNDS_check_throw_info(context.device.space == R::MemorySpace::CUDA, "Cartesian linear operation requires a CUDA stream");
            view.mesh.ValidateDevice(context.device);
            view.activeFaces.ValidateDevice(context.device);
            view.bank.ValidateDevice(context.device);
            R::ValidateViewDevices(context.device, view.boundaryFaces, view.input, view.rhs, view.boundary, view.output, status);
            R::CheckKernelArgumentBudget<Arguments<dim>, decltype(status)>();
            const auto stream = R::CUDAStream(context);
            DNDS_check_throw_info(cudaMemsetAsync(status.data, 0, sizeof(int), stream) == cudaSuccess, "Cartesian linear status initialization failed");
            if (!view.mesh.ownedCells)
                return;
            const auto blocks = unsigned(std::min<index>(1024, (view.mesh.ownedCells + 127) / 128));
            const Arguments<dim> arguments(view);
            switch (operation)
            {
            case CartesianLinearOperation::Apply:
                Evaluate<dim, CartesianLinearOperation::Apply><<<blocks, 128, 0, stream>>>(arguments, status);
                break;
            case CartesianLinearOperation::RightHandSide:
                Evaluate<dim, CartesianLinearOperation::RightHandSide><<<blocks, 128, 0, stream>>>(arguments, status);
                break;
            case CartesianLinearOperation::Residual:
                Evaluate<dim, CartesianLinearOperation::Residual><<<blocks, 128, 0, stream>>>(arguments, status);
                break;
            case CartesianLinearOperation::Inverse:
                Evaluate<dim, CartesianLinearOperation::Inverse><<<blocks, 128, 0, stream>>>(arguments, status);
                break;
            }
            DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "Cartesian linear operation launch failed");
        }
    }
    void LaunchCartesianLinear(R::ExecutionContext context, CartesianLinearView<2> view, CartesianLinearOperation operation, R::ArrayView<int> status)
    {
        Launch(context, view, operation, status);
    }
    void LaunchCartesianLinear(R::ExecutionContext context, CartesianLinearView<3> view, CartesianLinearOperation operation, R::ArrayView<int> status)
    {
        Launch(context, view, operation, status);
    }
}
