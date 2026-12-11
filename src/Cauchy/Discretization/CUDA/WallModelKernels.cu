#include "Cauchy/Discretization/CUDA/WallModelKernels.hpp"
#include "DNDS/Runtime/Execution/CUDAStream.hpp"

namespace DNDS::Cauchy::CUDA
{
    namespace R = Runtime;
    template <class T>
    using Rows = R::ArrayView<const T, R::AccessBoundsChecks, R::FixedRows<1>>;
    using Means = R::ArrayView<const real, R::AccessBoundsChecks, R::UniformTableRows>;

    namespace
    {
        __device__ real Dot(const Vector3 &a, const Vector3 &b)
        {
            return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        }

        template <class Select>
        __device__ void ApplyOnFace(const RHSGeometry &g, WallModel::RayRow ray,
                                    RHSFaceOutputs output, bool produceLow, Select select)
        {
            index face = ray.face;
            if (face < 0)
            {
                face = UnInitIndex;
                for (const auto candidate : g.stencil.topology.CellFaces(ray.parent))
                {
                    if (g.stencil.topology.GetFaceZone(candidate) == ray.zone &&
                        g.stencil.topology.FaceCells(candidate)[1] == UnInitIndex)
                    {
                        DNDS_HD_assert(face == UnInitIndex);
                        face = candidate;
                    }
                }
            }
            DNDS_HD_assert(face != UnInitIndex);
            const auto route = g.stencil.routing(face, 0);
            const auto &condition = g.conditions(route.zoneSlot, 0);
            const index row = route.auxiliaryFace;
            const auto first = g.faceOffsets(face, 0);
            const auto points = g.faceOffsets(face + 1, 0) - first;
            DNDS_HD_assert(row >= 0 && condition.isothermal && condition.kind == BoundaryKind::NoSlipWall && points > 0);
            if (!output.status(row, 0))
                return;
            // The closure supplies one integrated traction and heat per face.
            // On a modal face, the first quadrature sample is not its center.
            const auto sample = points == 1 ? g.FaceAnchor(row)
                                            : g.stencil.FaceSample(face, 0, first, FaceEvaluationLocation::Center);
            Vector3 normal = sample.normal;
            const real magnitude = std::sqrt(Dot(normal, normal));
            DNDS_HD_assert(magnitude > 0);
            for (int d = 0; d < 3; ++d)
                normal[d] /= magnitude;
            const auto model = select(normal, condition.temperature, sample.ownPoint);
            if (!(model.height > 0))
                return;

            // high/low store minus the outward integrated face flux. The
            // stationary mirrored wall has zero convective tangential and
            // energy flux. Preserve normal momentum and mass exactly.
            real normalMomentum = 0;
            for (int d = 0; d < 3; ++d)
                normalMomentum += output.high(row, 1 + d) * normal[d];
            const real area = g.stencil.metric.GetFaceArea(face);
            Vector3 momentumChange{};
            for (int d = 0; d < 3; ++d)
            {
                const real next = normalMomentum * normal[d] - model.shear * model.direction[d] * area;
                momentumChange[d] = next - output.high(row, 1 + d);
                output.high(row, 1 + d) = next;
                if (produceLow)
                    output.low(row, 1 + d) += momentumChange[d];
            }
            if (output.wallForce.RowCount())
            {
                if (points == 1)
                    for (int d = 0; d < 3; ++d)
                        output.wallForce(sample.boundaryPoint, d) = -output.high(row, 1 + d);
                else
                {
                    DNDS_HD_assert(g.stencil.quadratureBoundaryValues && route.boundaryBegin >= 0);
                    real totalWeight = 0;
                    for (index q = 0; q < points; ++q)
                        totalWeight += g.quadrature(first + q, 6);
                    const real inverseWeight = 1 / totalWeight;
                    for (index q = 0; q < points; ++q)
                    {
                        const real weight = g.quadrature(first + q, 6) * inverseWeight;
                        for (int d = 0; d < 3; ++d)
                            output.wallForce(route.boundaryBegin + q, d) -= weight * momentumChange[d];
                    }
                }
            }
            const real energy = -area * model.heat;
            if (produceLow)
                output.low(row, 4) += energy - output.high(row, 4);
            output.high(row, 4) = energy;
        }

        __device__ WallModel::MixedSegment ReduceMixed(WallModel::MixedControls controls, const PerfectGas &gas, WallModel::WallReference wall,
                                                       int begin, int end, Rows<WallModel::PointRow> points, Means means,
                                                       Means gradient)
        {
            const auto gasColumn = WallModel::ColumnGas(gas);
            return WallModel::EvaluateMixedSegment(end - begin, controls, gasColumn, wall, [&](int j)
                                                   { return points(begin + j, 0); }, [&](index j)
                                                   { return WallModel::ReadState(means, j); }, [&](const WallModel::CellState &u)
                                                   { return WallModel::CellPressure(gas, u); }, [&](index j, const WallModel::CellState &u, real p, real h, WallModel::StationFlux equilibrium)
                                                   { return WallModel::EvaluateShort(gasColumn, controls, wall, u, p, h, gas.gamma, [&](int col)
                                                                                     { return gradient(j, col); }, false, equilibrium); });
        }

        __device__ WallModel::MixedStation ReduceEquilibrium(const PerfectGas &gas, WallModel::WallReference wall,
                                                             int begin, int end, Rows<WallModel::PointRow> points, Means means)
        {
            return WallModel::EvaluateEquilibriumSegment(end - begin, WallModel::ColumnGas(gas), wall, [&](int j)
                                                         { return points(begin + j, 0); }, [&](index j)
                                                         { return WallModel::ReadState(means, j); }, [&](const WallModel::CellState &u)
                                                         { return WallModel::CellPressure(gas, u); });
        }

        template <bool EquilibriumOnly>
        __global__ void WallDonors(WallModel::MixedControls controls, Rows<WallModel::DonorRow> tasks,
                                   Rows<WallModel::PointRow> points, Rows<RHSKernelParameters> physics, Means means,
                                   Means gradient, WMWriteRows output)
        {
            const auto i = index(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= tasks.RowCount())
                return;
            const auto task = tasks(i, 0);
            const auto &gas = physics(0, 0).physics.gas;
            if constexpr (EquilibriumOnly)
                WallModel::WriteStation(output, i, 0, ReduceEquilibrium(gas, task.wall, task.begin, task.end, points, means));
            else
                WallModel::WriteMixed(output, i, ReduceMixed(controls, gas, task.wall, task.begin, task.end, points, means, gradient));
        }

        template <bool EquilibriumOnly>
        __global__ void ApplyWall(Rows<RHSGeometry> geometry, Rows<RHSKernelParameters> physics, WallModel::MixedControls controls,
                                  WallModel::WallRows rows, Means means, Means gradient, Means received, RHSFaceOutputs output,
                                  bool produceLow)
        {
            const auto i = index(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= rows.local.RowCount() + rows.exchanged.RowCount())
                return;
            const bool local = i < rows.local.RowCount();
            const auto row = local ? i : i - rows.local.RowCount();
            const auto ray = local ? rows.local(row, 0) : rows.exchanged(row, 0);
            const auto wall = local ? rows.localReference(row, 0) : rows.exchangedReference(row, 0);
            const auto &g = geometry(0, 0);
            const auto &gas = physics(0, 0).physics.gas;
            ApplyOnFace(g, ray, output, produceLow, [&](Vector3 normal, real temperature, const Vector3 &point)
                        {
                DNDS_HD_assert(std::abs(std::abs(WallModel::Dot(normal, wall.normal)) - 1) < 1e-8 && std::abs(temperature - wall.temperature) < 1e-8);
                if constexpr (EquilibriumOnly)
                {
                    WallModel::MixedStation best;
                    if (local)
                        best = ReduceEquilibrium(gas, wall, ray.begin, ray.end, rows.points, means);
                    else
                        for (int j = ray.begin; j < ray.end; ++j)
                            WallModel::PreferBand(best, WallModel::ReadStation(received, j, 0));
                    if (best.equilibrium.height > 0)
                        return best.equilibrium;
                }
                real height = 0;
                for (int d = 0; d < 3; ++d)
                    height += (g.cellBary(ray.parent, d) - point[d]) * wall.normal[d];
                const auto gasColumn = WallModel::ColumnGas(gas);
                const auto state = WallModel::ReadState(means, ray.parent);
                const auto p = WallModel::CellPressure(gas, state);
                const auto molecular = WallModel::MatchStation<false>(gasColumn, wall, state, p, height,
                                                                      {WallModel::Damping::Molecular});
                if constexpr (EquilibriumOnly)
                    return molecular;
                else
                {
                    if (!(molecular.height > 0))
                        return molecular;
                    WallModel::MixedSegment selected;
                    if (local)
                        selected = ReduceMixed(controls, gas, wall, ray.begin, ray.end, rows.points, means, gradient);
                    else
                        for (int j = ray.begin; j < ray.end; ++j)
                            WallModel::MergeMixedSegment(selected, WallModel::ReadMixed(received, j));
                    WallModel::ShortColumn first;
                    if (controls.NeedsShortColumn() && !(selected.closest.height > 0))
                        first = WallModel::EvaluateShort(gasColumn, controls, wall, state, p, height, gas.gamma,
                            [&](int col) { return gradient(ray.parent, col); });
                    WallModel::MixedWallState wallState;
                    if (controls.lambdaOverride > 0 && controls.NeedsShortColumn())
                    {
                        const auto laminar = WallModel::EvaluateShort(gasColumn, controls, wall, state, p, height, gas.gamma,
                            [&](int col) { return gradient(ray.parent, col); }, true);
                        wallState.forcedMolecularConfidence = laminar.confidence;
                        wallState.forcedMolecular = laminar.turbulent;
                    }
                    return WallModel::BlendWall(selected, molecular, first, wallState, controls);
                } });
        }
    }

    void EvaluateWallDonors(R::ExecutionContext context, WallModel::MixedControls controls, Rows<WallModel::DonorRow> tasks,
                            Rows<WallModel::PointRow> points, Rows<RHSKernelParameters> physics, Means means,
                            Means gradient, WMWriteRows output)
    {
        constexpr int block = 64;
        const auto grid = (tasks.RowCount() + block - 1) / block;
        if (controls.PureEquilibrium())
            WallDonors<true><<<grid, block, 0, R::CUDAStream(context)>>>(controls, tasks, points, physics, means, {}, output);
        else
            WallDonors<false><<<grid, block, 0, R::CUDAStream(context)>>>(controls, tasks, points, physics, means, gradient, output);
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "wall-column donor evaluation launch failed");
    }

    void ApplyWallModel(R::ExecutionContext context, const RHSGeometryPublication &geometry, WallModel::MixedControls controls,
                        Rows<RHSKernelParameters> physics, WallModel::WallRows rows, Means means, Means gradient, Means received,
                        RHSFaceOutputs output, bool produceLow)
    {
        constexpr int block = 64;
        const auto count = rows.local.RowCount() + rows.exchanged.RowCount();
        if (!count)
            return;
        const auto grid = (count + block - 1) / block;
        if (controls.PureEquilibrium())
            ApplyWall<true><<<grid, block, 0, R::CUDAStream(context)>>>(geometry.View(), physics, controls, rows, means, {}, received, output, produceLow);
        else
            ApplyWall<false><<<grid, block, 0, R::CUDAStream(context)>>>(geometry.View(), physics, controls, rows, means, gradient, received, output, produceLow);
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "wall-column flux application launch failed");
    }
}
