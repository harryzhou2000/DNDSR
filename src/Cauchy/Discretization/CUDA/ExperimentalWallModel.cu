#include "Cauchy/Discretization/CUDA/ExperimentalWallModel.hpp"
#include "Cauchy/Boundary/EquilibriumWallColumn.hpp"
#include "DNDS/Runtime/Execution/CUDAStream.hpp"

namespace DNDS::Cauchy::CUDA
{
    namespace R = Runtime;
    template <class T>
    using Rows = R::ArrayView<const T, R::AccessBoundsChecks, R::FixedRows<1>>;
    using Means = R::ArrayView<const real, R::AccessBoundsChecks, R::UniformTableRows>;

    namespace
    {
        struct Match
        {
            WallModel::ColumnFlux flux;
            Vector3 direction{};
        };

        __device__ real Dot(const Vector3 &a, const Vector3 &b)
        {
            return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        }

        __device__ bool Stable(const Match &a, const Match &b, const Match &c)
        {
            if (!a.flux.converged || !b.flux.converged || !c.flux.converged ||
                Dot(a.direction, b.direction) < .9 || Dot(a.direction, c.direction) < .9 ||
                Dot(b.direction, c.direction) < .9)
                return false;
            const auto spread = [](real x, real y, real z, real floor)
            {
                return std::max({x, y, z}) - std::min({x, y, z}) <=
                       .25 * std::max({std::abs(x), std::abs(y), std::abs(z), floor});
            };
            return spread(a.flux.shear, b.flux.shear, c.flux.shear, 1e-5) &&
                   spread(a.flux.heatIntoWall, b.flux.heatIntoWall, c.flux.heatIntoWall, 1e-4);
        }

        __device__ bool StablePair(const Match &a, const Match &b)
        {
            const auto spread = [](real x, real y, real floor)
            {
                return std::abs(x - y) <= .25 * std::max({std::abs(x), std::abs(y), floor});
            };
            return a.flux.converged && b.flux.converged && Dot(a.direction, b.direction) >= .9 &&
                   spread(a.flux.shear, b.flux.shear, 1e-5) &&
                   spread(a.flux.heatIntoWall, b.flux.heatIntoWall, 1e-4);
        }

        __device__ bool WallPressure(Means means, index cell, const PerfectGas &gas, FlowState &state,
                                     real &pLowest, real &pHighest, real &pressure)
        {
            bool finite = true;
            for (int j = 0; j < 5; ++j)
            {
                state[j] = means(cell, j);
                finite &= std::isfinite(state[j]);
            }
            if (!finite || state[0] <= 0)
                return false;
            pressure = gas.Pressure(state);
            if (!(pressure > 0 && std::isfinite(pressure)))
                return false;
            pLowest = std::min(pLowest, pressure);
            pHighest = std::max(pHighest, pressure);
            return pHighest <= 1.12 * pLowest;
        }

        __device__ Match SampleWall(const WallRayFace &ray, Rows<WallRayPoint> points, Rows<std::int32_t> guards, Means means,
                                    const PerfectGas &gas, real wallTemperature, const Vector3 &normal, int compactWindow)
        {
            const WallModel::GasProperties model{gas.gasConstant, gas.gamma * gas.gasConstant / (gas.gamma - 1),
                                                 gas.prandtl, gas.viscosity, gas.viscosityReferenceTemperature,
                                                 gas.sutherlandConstant, gas.viscosityModel == Physics::Transport::ViscosityModel::Sutherland};
            Match previous, older;
            real pLowest = veryLargeReal, pHighest = 0;
            index guardBegin = compactWindow && ray.begin ? points(ray.begin - 1, 0).guardEnd : 0;
            for (index i = ray.begin; i < ray.end; ++i)
            {
                const auto &point = points(i, 0);
                FlowState state;
                real pressure;
                const bool legacySpan = !compactWindow && point.guardEnd >= 0;
                if (legacySpan || (compactWindow && point.guardEnd > guardBegin))
                {
                    // Pressure extrema include every crossed cell, while a
                    // missing cell breaks the consecutive matching window.
                    for (index j = legacySpan ? point.slot : guardBegin; j < point.guardEnd; ++j)
                        if (!WallPressure(means, guards(j, 0), gas, state, pLowest, pHighest, pressure))
                            return {};
                    older = {};
                    previous = {};
                    if (legacySpan)
                        continue;
                    guardBegin = point.guardEnd;
                }
                if (!WallPressure(means, point.slot, gas, state, pLowest, pHighest, pressure))
                    break;
                if (point.height <= 0)
                {
                    older = {};
                    previous = {};
                    continue;
                }
                Match current;
                const Vector3 velocity{state[1] / state[0], state[2] / state[0], state[3] / state[0]};
                const real un = Dot(velocity, normal);
                Vector3 direction{};
                for (int d = 0; d < 3; ++d)
                    direction[d] = velocity[d] - un * normal[d];
                const real speed = std::sqrt(Dot(direction, direction));
                if (speed >= .035 && std::abs(un) <= .35 * speed)
                {
                    for (int d = 0; d < 3; ++d)
                        current.direction[d] = direction[d] / speed;
                    const real temperature = pressure / (state[0] * gas.gasConstant);
                    current.flux = WallModel::SolveColumn(model, {}, {point.height, pressure,
                                                                          wallTemperature, temperature, speed});
                    if (compactWindow == 2 && StablePair(previous, current))
                        return previous;
                    if (compactWindow != 2 && Stable(older, previous, current))
                        return older;
                }
                older = previous;
                previous = current;
            }
            return {};
        }

        template <class Select>
        __device__ void ApplyOnFace(const RHSGeometry &g, index parent, int zone,
                                    RHSFaceOutputs output, bool produceLow, Select select)
        {
            index face = UnInitIndex;
            for (const auto candidate : g.stencil.topology.CellFaces(parent))
            {
                if (g.stencil.topology.GetFaceZone(candidate) == zone &&
                    g.stencil.topology.FaceCells(candidate)[1] == UnInitIndex)
                {
                    DNDS_HD_assert(face == UnInitIndex);
                    face = candidate;
                }
            }
            DNDS_HD_assert(face != UnInitIndex);
            const auto route = g.stencil.routing(face, 0);
            const auto &condition = g.conditions(route.zoneSlot, 0);
            const index row = route.auxiliaryFace;
            DNDS_HD_assert(row >= 0 && condition.isothermal && condition.kind == BoundaryKind::NoSlipWall &&
                           g.faceOffsets(face + 1, 0) - g.faceOffsets(face, 0) == 1);
            if (!output.status(row, 0))
                return;
            const auto sample = g.FaceAnchor(row);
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
            for (int d = 0; d < 3; ++d)
            {
                const real next = normalMomentum * normal[d] - model.shear * model.direction[d] * area;
                const real change = next - output.high(row, 1 + d);
                output.high(row, 1 + d) = next;
                if (produceLow)
                    output.low(row, 1 + d) += change;
                if (output.wallForce.RowCount())
                    output.wallForce(sample.boundaryPoint, d) = -next;
            }
            const real energy = -area * model.heat;
            if (produceLow)
                output.low(row, 4) += energy - output.high(row, 4);
            output.high(row, 4) = energy;
        }

        __global__ void Apply(Rows<RHSGeometry> geometry, Rows<RHSKernelParameters> parameters,
                              Rows<WallRayFace> rays, Rows<WallRayPoint> points, Rows<std::int32_t> guards, Means means,
                              RHSFaceOutputs output, bool produceLow, int compactWindow)
        {
            const index i = index(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= rays.RowCount())
                return;
            const auto &ray = rays(i, 0);
            ApplyOnFace(geometry(0, 0), ray.parent, ray.zone, output, produceLow, [&](Vector3 normal, real temperature, const Vector3 &)
            {
                const auto model = SampleWall(ray, points, guards, means, parameters(0, 0).physics.gas, temperature, normal, compactWindow);
                return WallModel::StationFlux{model.flux.converged ? 1. : 0., model.flux.shear, model.flux.heatIntoWall, model.direction};
            });
        }

        using WriteRows = R::ArrayView<real, R::AccessBoundsChecks, R::UniformTableRows>;

        __global__ void EvaluateDonors(WallModel::ExchangeMode mode, int window, Rows<WallModel::DonorRow> tasks,
                                       Rows<WallModel::PointRow> cells, Rows<RHSKernelParameters> physics, Means means, WriteRows output)
        {
            const index i = index(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i < tasks.RowCount())
                WallModel::EvaluateDonor(i, mode, window, tasks(i, 0), cells, physics(0, 0).physics.gas, means, output);
        }

        __global__ void ApplyExchanged(Rows<RHSGeometry> geometry, Rows<RHSKernelParameters> physics, WallModel::ExchangeMode mode,
                                       int window, WallModel::WallRows rows, Means means, Means received, RHSFaceOutputs output, bool produceLow)
        {
            const index i = index(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= rows.local.RowCount() + rows.exchanged.RowCount())
                return;
            const bool local = i < rows.local.RowCount();
            const index row = local ? i : i - rows.local.RowCount();
            const auto ray = local ? rows.local(row, 0) : rows.exchanged(row, 0);
            const auto ref = local ? rows.localReference(row, 0) : rows.exchangedReference(row, 0);
            ApplyOnFace(geometry(0, 0), ray.parent, ray.zone, output, produceLow, [&](Vector3 normal, real temperature, const Vector3 &)
            {
                DNDS_HD_assert(std::abs(std::abs(WallModel::Dot(normal, ref.normal)) - 1) < 1e-8 &&
                               std::abs(temperature - ref.temperature) < 1e-8);
                return WallModel::SelectWall(local, mode, window, ray, rows, ref, physics(0, 0).physics.gas, means, received);
            });
        }

        __device__ WallModel::MixedSegment ReduceMixed(WallModel::MixedControls controls, const PerfectGas &gas, WallModel::WallReference wall,
                                                       int begin, int end, Rows<WallModel::PointRow> points, Means means,
                                                       Means gradient)
        {
            const auto gasColumn = WallModel::ColumnGas(gas);
            return WallModel::EvaluateMixedSegment(end - begin, controls, gasColumn, wall,
                [&](int j) { return points(begin + j, 0); }, [&](index j) { return WallModel::ReadState(means, j); },
                [&](const WallModel::CellState &u) { return WallModel::CellPressure(gas, u); },
                [&](index j, const WallModel::CellState &u, real p, real h)
                { return WallModel::EvaluateShort(gasColumn, controls, wall, u, p, h, gas.gamma, [&](int col) { return gradient(j, col); }); });
        }

        __global__ void MixedDonors(WallModel::MixedControls controls, Rows<WallModel::DonorRow> tasks, Rows<WallModel::PointRow> points,
                                    Rows<RHSKernelParameters> physics, Means means, Means gradient, WriteRows output)
        {
            const index i = index(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i < tasks.RowCount())
            {
                const auto task = tasks(i, 0);
                const auto reduced = ReduceMixed(controls, physics(0, 0).physics.gas, task.wall, task.begin, task.end, points,
                                                 means, gradient);
                WallModel::WriteMixed(output, i, reduced);
            }
        }

        __global__ void ApplyMixed(Rows<RHSGeometry> geometry, Rows<RHSKernelParameters> physics, WallModel::MixedControls controls,
                                   WallModel::WallRows rows, Means means, Means gradient, Means received, RHSFaceOutputs output, bool produceLow)
        {
            const index i = index(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= rows.local.RowCount() + rows.exchanged.RowCount())
                return;
            const bool local = i < rows.local.RowCount();
            const index row = local ? i : i - rows.local.RowCount();
            const auto ray = local ? rows.local(row, 0) : rows.exchanged(row, 0);
            const auto wall = local ? rows.localReference(row, 0) : rows.exchangedReference(row, 0);
            const auto &g = geometry(0, 0);
            const auto &gas = physics(0, 0).physics.gas;
            ApplyOnFace(g, ray.parent, ray.zone, output, produceLow, [&](Vector3 normal, real temperature, const Vector3 &point)
            {
                DNDS_HD_assert(std::abs(std::abs(WallModel::Dot(normal, wall.normal)) - 1) < 1e-8 && std::abs(temperature - wall.temperature) < 1e-8);
                WallModel::MixedSegment selected;
                if (local)
                    selected = ReduceMixed(controls, gas, wall, ray.begin, ray.end, rows.points, means, gradient);
                else
                    for (int j = ray.begin; j < ray.end; ++j)
                    {
                        const auto segment = WallModel::ReadMixed(received, j);
                        if (controls.PureEquilibrium())
                            WallModel::AddWindow(selected, segment.band);
                        else
                            WallModel::MergeMixedSegment(selected, segment);
                    }
                if (controls.PureEquilibrium() && selected.band.equilibrium.height > 0)
                    return selected.band.equilibrium;
                double height = 0;
                for (int d = 0; d < 3; ++d)
                    height += (g.cellBary(ray.parent, d) - point[d]) * wall.normal[d];
                const auto gasColumn = WallModel::ColumnGas(gas);
                const auto state = WallModel::ReadState(means, ray.parent);
                const auto p = WallModel::CellPressure(gas, state);
                const auto molecular = WallModel::MatchStation<false>(gasColumn, wall, state, p, height,
                                                                       {WallModel::Damping::Molecular});
                if (!(molecular.height > 0) || controls.PureEquilibrium())
                    return molecular;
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
            });
        }
    }

    void ApplyExperimentalWallModel(R::ExecutionContext context,
                                     const RHSGeometryPublication &geometry, Rows<RHSKernelParameters> parameters,
                                     Rows<WallRayFace> rays, Rows<WallRayPoint> points, Rows<std::int32_t> guards, Means means,
                                     RHSFaceOutputs output, bool produceLow, int compactWindow)
    {
        constexpr int block = 64;
        Apply<<<(rays.RowCount() + block - 1) / block, block, 0, R::CUDAStream(context)>>>
            (geometry.View(), parameters, rays, points, guards, means, output, produceLow, compactWindow);
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "experimental wall-model launch failed");
    }

    void EvaluateWallDonors(R::ExecutionContext context, WallModel::ExchangeMode mode, int window,
                            Rows<WallModel::DonorRow> tasks, Rows<WallModel::PointRow> cells,
                            Rows<RHSKernelParameters> physics, Means means, WriteRows output)
    {
        constexpr int block = 64;
        if (tasks.RowCount())
            EvaluateDonors<<<(tasks.RowCount() + block - 1) / block, block, 0, R::CUDAStream(context)>>>
                (mode, window, tasks, cells, physics, means, output);
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "experimental wall donor evaluation launch failed");
    }

    void ApplyExchangedWallModel(R::ExecutionContext context, const RHSGeometryPublication &geometry,
                                 Rows<RHSKernelParameters> physics, WallModel::ExchangeMode mode, int window, WallModel::WallRows rows,
                                 Means means, Means received, RHSFaceOutputs output, bool produceLow)
    {
        constexpr int block = 64;
        const auto count = rows.local.RowCount() + rows.exchanged.RowCount();
        if (count)
            ApplyExchanged<<<(count + block - 1) / block, block, 0, R::CUDAStream(context)>>>
                (geometry.View(), physics, mode, window, rows, means, received, output, produceLow);
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "experimental wall application launch failed");
    }

    void EvaluateMixedWallDonors(R::ExecutionContext context, WallModel::MixedControls controls,
                                 Rows<WallModel::DonorRow> tasks, Rows<WallModel::PointRow> points,
                                 Rows<RHSKernelParameters> parameters, Means means, Means gradient, WriteRows output)
    {
        constexpr int block = 64;
        if (tasks.RowCount())
            MixedDonors<<<(tasks.RowCount() + block - 1) / block, block, 0, R::CUDAStream(context)>>>(controls, tasks, points, parameters, means, gradient, output);
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "mixed wall interval flux launch failed");
    }

    void ApplyMixedWallModel(R::ExecutionContext context, const RHSGeometryPublication &geometry, WallModel::MixedControls controls,
                             Rows<RHSKernelParameters> parameters, WallModel::WallRows rows, Means means, Means gradient,
                             Means received, RHSFaceOutputs output, bool produceLow)
    {
        constexpr int block = 64;
        const auto count = rows.local.RowCount() + rows.exchanged.RowCount();
        if (count)
            ApplyMixed<<<(count + block - 1) / block, block, 0, R::CUDAStream(context)>>>(geometry.View(), parameters, controls, rows, means, gradient, received, output, produceLow);
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "mixed wall flux application launch failed");
    }
}
