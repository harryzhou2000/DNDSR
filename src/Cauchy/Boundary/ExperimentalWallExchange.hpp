#pragma once

#include "Cauchy/Boundary/ExperimentalWallMatching.hpp"
#include "Cauchy/Boundary/MixedWallColumn.hpp"
#include "Cauchy/Physics/PerfectGas.hpp"
#include "DNDS/Runtime/Communication/RowTransfer.hpp"
#include <filesystem>
#include <fstream>
#include <unordered_map>

namespace DNDS::Cauchy::WallModel
{
    enum class ExchangeMode : std::int64_t
    {
        DenseDonor = 1,
        SparseWall = 2,
        SparseWallSampledPressure = 3,
        SparseWallFirstValid = 4,
        MixedDense = 5,
        MixedSparse = 6
    };

    constexpr bool IsMixedWall(ExchangeMode mode)
    {
        return mode == ExchangeMode::MixedDense || mode == ExchangeMode::MixedSparse;
    }

    constexpr bool UsesSegments(ExchangeMode mode) { return mode == ExchangeMode::DenseDonor || IsMixedWall(mode); }

    struct RayRow
    {
        std::int32_t parent, zone, begin, end;
    };

    struct PointRow
    {
        // Sparse walls use a negative -(receive slot + 1) for remote states.
        // For sampled pressure the second field encodes adjacency only.
        static constexpr std::int32_t SampledAdjacent = -1, SampledGap = -2;
        std::int32_t slot, guardEnd;
        double height;
    };

    struct RangeRow
    {
        // Sparse walls use negative begin for remote pressure and omit end.
        std::int32_t begin, end;
    };

    struct DonorRow
    {
        // Sparse donors use begin == end to send the mean state at begin.
        std::int32_t begin, end;
        WallReference wall;
    };

    template <class T>
    using Records = Runtime::ArrayView<const T, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>>;

    struct WallRows
    {
        Records<RayRow> local, exchanged;
        Records<PointRow> points;
        Records<RangeRow> ranges;
        Records<std::int32_t> guards;
        Records<WallReference> localReference, exchangedReference;
    };

    DNDS_DEVICE_CALLABLE inline GasProperties ColumnGas(const PerfectGas &gas)
    {
        return {gas.gasConstant, gas.gamma * gas.gasConstant / (gas.gamma - 1), gas.prandtl, gas.viscosity,
                gas.viscosityReferenceTemperature, gas.sutherlandConstant,
                gas.viscosityModel == Physics::Transport::ViscosityModel::Sutherland};
    }

    DNDS_DEVICE_CALLABLE inline real CellPressure(const PerfectGas &gas, const CellState &state)
    {
        for (real value : state)
            if (!std::isfinite(value))
                return 0;
        return state[0] > 0 ? gas.Pressure(state) : 0;
    }

    template <class View>
    DNDS_DEVICE_CALLABLE CellState ReadState(View means, index row)
    {
        return {means(row, 0), means(row, 1), means(row, 2), means(row, 3), means(row, 4)};
    }

    template <class Means, class Output>
    DNDS_DEVICE_CALLABLE void EvaluateDonor(index i, ExchangeMode mode, int window, DonorRow task,
                                           Records<PointRow> cells, const PerfectGas &gas, Means means, Output output)
    {
        const auto load = [&](index slot) { return ReadState(means, slot); };
        const auto pressure = [&](const CellState &state) { return CellPressure(gas, state); };
        if (mode == ExchangeMode::DenseDonor)
        {
            const auto at = [&](int j) { return cells(task.begin + j, 0); };
            WriteSegment(output, i, EvaluateSegment(task.end - task.begin, window, ColumnGas(gas), task.wall, at, load, pressure));
        }
        else if (task.begin == task.end)
        {
            const auto state = load(cells(task.begin, 0).slot);
            for (int j = 0; j < 5; ++j)
                output(i, j) = state[j];
        }
        else
        {
            PressureRange range;
            for (index j = task.begin; j < task.end; ++j)
                range.Add(pressure(load(cells(j, 0).slot)));
            output(i, 0) = range.low;
            output(i, 1) = range.high;
            for (int j = 2; j < 5; ++j)
                output(i, j) = 0;
        }
    }

    template <class Means, class Payload>
    DNDS_DEVICE_CALLABLE StationFlux SelectWall(bool local, ExchangeMode mode, int window, const RayRow &ray,
                                                const WallRows &rows, WallReference wall, const PerfectGas &gas,
                                                Means means, Payload received)
    {
        const auto load = [&](index slot) { return ReadState(means, slot); };
        const auto pressure = [&](const CellState &state) { return CellPressure(gas, state); };
        if (mode == ExchangeMode::DenseDonor)
        {
            if (local)
            {
                const auto at = [&](int j) { return rows.points(ray.begin + j, 0); };
                return EvaluateSegment(ray.end - ray.begin, window, ColumnGas(gas), wall, at, load, pressure).internal.flux;
            }
            const auto at = [&](int j) { return ReadSegment(received, ray.begin + j); };
            const auto length = [&](int j) { return rows.ranges(ray.begin + j, 0).begin; };
            return SelectSegments(ray.end - ray.begin, window, at, length);
        }
        const auto candidateState = [&](PointRow point)
        { return point.slot >= 0 ? load(point.slot) : ReadState(received, -1 - index(point.slot)); };
        if (mode == ExchangeMode::SparseWallFirstValid)
        {
            for (index i = ray.begin; i < ray.end; ++i)
            {
                const auto point = rows.points(i, 0);
                const auto state = candidateState(point);
                const auto match = MatchStation<false>(ColumnGas(gas), wall, state, pressure(state), point.height);
                if (match.height > 0)
                    return match;
            }
            return {};
        }
        PressureRange prefix;
        MatchWindow matching;
        const bool sampledPressure = mode == ExchangeMode::SparseWallSampledPressure;
        index cursor = !sampledPressure && ray.begin ? rows.points(ray.begin - 1, 0).guardEnd : 0;
        for (index i = ray.begin; i < ray.end; ++i)
        {
            const auto point = rows.points(i, 0);
            if (sampledPressure ? point.guardEnd == PointRow::SampledGap : cursor < point.guardEnd)
                matching = {};
            for (; cursor < point.guardEnd; ++cursor)
            {
                const auto range = rows.ranges(cursor, 0);
                if (range.begin < 0)
                {
                    const index donor = -1 - index(range.begin);
                    prefix.Merge({received(donor, 0), received(donor, 1)});
                }
                else
                    for (index j = range.begin; j < range.end; ++j)
                        prefix.Add(pressure(load(rows.guards(j, 0))));
            }
            const auto state = candidateState(point);
            const real p = pressure(state);
            prefix.Add(p);
            if (!prefix.Allows())
                break;
            const auto match = matching.Extend(MatchStation(ColumnGas(gas), wall, state, p, point.height), window);
            if (match.height > 0)
                return match;
        }
        return {};
    }

    struct WallTables
    {
        Runtime::Array<RayRow> local, exchanged;
        Runtime::Array<PointRow> points;
        Runtime::Array<RangeRow> ranges;
        Runtime::Array<std::int32_t> guards;
        Runtime::Array<WallReference> localReference, exchangedReference;
        Runtime::Array<DonorRow> tasks;
        Runtime::Array<PointRow> cells;
        ExchangeMode mode{};
        int window = 3;
        std::optional<Runtime::RowTransferPlan> route;

        int Width() const
        {
            if (IsMixedWall(mode))
                return MixedSegmentWidth;
            return mode == ExchangeMode::DenseDonor ? int(sizeof(SegmentFlux) / sizeof(real)) : 5;
        }

        /// File ordinals encode matching per-peer order only. Every referenced
        /// original ID is resolved within this rank's prepared owned rows.
        template <class IdAt, class ValidateRay>
        static WallTables Read(const std::filesystem::path &directory, const MPIInfo &mpi,
                               const std::shared_ptr<Runtime::CommunicationContext> &communication,
                               index owned, IdAt idAt, ValidateRay validateRay,
                               Runtime::ExecutionContext placement = {})
        {
            WallTables data;
            std::vector<std::vector<index>> send(mpi.size), receive(mpi.size);
            index receiveCount = 0;
            communication->LocalStage([&]
            {
                std::ifstream stream(directory / ("rank-" + std::to_string(mpi.rank) + ".wm1"), std::ios::binary);
                const auto read = [&](auto &record)
                {
                    stream.read(reinterpret_cast<char *>(&record), sizeof(record));
                    DNDS_check_throw_info(stream, "incomplete WM1 rank archive");
                };
                std::array<char, 8> tag{};
                std::array<std::int64_t, 13> sizes{};
                read(tag);
                read(sizes);
                const auto narrow = [](index i)
                {
                    DNDS_check_throw_info(i >= INT32_MIN && i <= INT32_MAX, "WM1 rank archive exceeds 32-bit local range");
                    return static_cast<std::int32_t>(i);
                };
                const auto [ranks, rank, mode, window, nOwned, nLocalRay, nRemoteRay, nPoint, nRange, nGuard, nTask, nCell, nReceive] = sizes;
                DNDS_check_throw_info(std::string(tag.data(), tag.size()) == "DNDSWMP1" && ranks == mpi.size && rank == mpi.rank &&
                                          nOwned == owned && mode >= 1 && mode <= 6 && (window == 2 || (window == 3 && mode <= 4)),
                                      "WM1 rank archive disagrees with the active partition or selection rule");
                for (auto i : sizes)
                    DNDS_check_throw_info(i >= 0 && i <= INT32_MAX, "invalid WM1 rank archive extent");
                data.mode = ExchangeMode(mode);
                const bool firstValid = data.mode == ExchangeMode::SparseWallFirstValid;
                const bool candidateOnly = data.mode == ExchangeMode::SparseWallSampledPressure || firstValid;
                DNDS_check_throw_info(!candidateOnly || (nRange == 0 && nGuard == 0),
                                      "candidate-only WM1 archive should have no pressure-only rows");
                data.window = static_cast<int>(window);
                receiveCount = nReceive;
                std::unordered_map<index, std::int32_t> slots;
                const auto request = [&](index id)
                {
                    DNDS_check_throw_info(id >= 0, "negative WM1 persistent cell ID");
                    slots.try_emplace(id, -1);
                };
                struct StoredRay
                {
                    index id, zone, begin, end;
                    WallReference wall;
                };
                struct StoredPoint
                {
                    index id, guardEnd;
                    double height;
                };
                static_assert(sizeof(StoredRay) == 64 && sizeof(StoredPoint) == 24 && sizeof(WallReference) == 32);
                std::vector<StoredRay> local(nLocalRay), remote(nRemoteRay);
                for (auto *rays : {&local, &remote})
                    for (auto &row : *rays)
                    {
                        read(row);
                        request(row.id);
                    }
                std::vector<StoredPoint> points(nPoint), cells(nCell);
                for (auto *rows : {&points, &cells})
                    for (auto &row : *rows)
                    {
                        read(row);
                        if (rows == &cells || row.id >= 0)
                            request(row.id);
                    }
                std::vector<RangeRow> ranges(nRange);
                for (auto &row : ranges)
                {
                    std::array<index, 2> pair;
                    read(pair);
                    row = {narrow(pair[0]), narrow(pair[1])};
                }
                std::vector<index> guards(nGuard);
                for (auto &id : guards)
                {
                    read(id);
                    request(id);
                }
                std::vector<DonorRow> tasks(nTask);
                for (auto &row : tasks)
                {
                    std::array<index, 2> bounds;
                    read(bounds);
                    read(row.wall);
                    row.begin = narrow(bounds[0]);
                    row.end = narrow(bounds[1]);
                    DNDS_check_throw_info(row.begin >= 0 && row.end >= row.begin && row.end <= nCell &&
                                              (row.end > row.begin || (!UsesSegments(data.mode) && row.begin < nCell)) &&
                                              (!candidateOnly || row.begin == row.end),
                                          "invalid WM1 source task range");
                }
                const auto peerRows = [&](auto &lists, index limit)
                {
                    std::vector<bool> seen(limit);
                    index used = 0;
                    for (auto &rows : lists)
                    {
                        index count;
                        read(count);
                        DNDS_check_throw_info(count >= 0 && count <= limit - used, "invalid WM1 peer extent");
                        rows.resize(count);
                        for (auto &row : rows)
                        {
                            read(row);
                            DNDS_check_throw_info(row >= 0 && row < limit && !seen[row], "invalid or duplicate WM1 peer row");
                            seen[row] = true;
                        }
                        used += count;
                    }
                    DNDS_check_throw_info(used == limit, "incomplete WM1 peer schedule");
                };
                peerRows(send, nTask);
                peerRows(receive, nReceive);
                DNDS_check_throw_info(stream.peek() == std::char_traits<char>::eof(), "unexpected WM1 rank archive data");
                for (index i = 0; i < owned; ++i)
                    if (auto found = slots.find(idAt(i)); found != slots.end())
                        found->second = narrow(i);
                const auto slot = [&](index id)
                {
                    const auto found = slots.find(id);
                    DNDS_check_throw_info(found != slots.end() && found->second >= 0, "WM1 archive cell is absent from this rank's owned mesh");
                    return found->second;
                };
                const auto place = [&](const auto &rows)
                {
                    using T = typename std::decay_t<decltype(rows)>::value_type;
                    Runtime::Array<T> result(Runtime::RowLayout::Dense(rows.size(), 1));
                    {
                        auto write = result.Write();
                        if (!rows.empty())
                            std::copy(rows.begin(), rows.end(), write.View().data);
                    }
                    return placement.device == Runtime::Device::Host() ? result : result.To(placement.device, placement);
                };
                const auto validateReference = [](WallReference wall)
                {
                    DNDS_check_throw_info(std::isfinite(wall.temperature) && wall.temperature > 0 &&
                                              std::abs(Dot(wall.normal, wall.normal) - 1) < 1e-10,
                                          "invalid WM1 wall reference");
                };
                const auto makeRays = [&](auto &rows, index extent, auto &reference, bool allowEmpty = false)
                {
                    std::vector<RayRow> result;
                    std::vector<WallReference> walls;
                    index previous = 0;
                    for (auto row : rows)
                    {
                        DNDS_check_throw_info(row.begin == previous && (allowEmpty ? row.end >= row.begin : row.end > row.begin) && row.end <= extent,
                                              "noncontiguous WM1 ray row");
                        const auto ray = RayRow{slot(row.id), narrow(row.zone), narrow(row.begin), narrow(row.end)};
                        validateReference(row.wall);
                        validateRay(ray, row.wall);
                        result.push_back(ray);
                        walls.push_back(row.wall);
                        previous = row.end;
                    }
                    DNDS_check_throw_info(previous == extent, "incomplete WM1 ray extent");
                    reference = place(walls);
                    return place(result);
                };
                const bool dense = UsesSegments(data.mode);
                data.local = makeRays(local, dense ? nPoint : 0, data.localReference, IsMixedWall(data.mode));
                data.exchanged = makeRays(remote, dense ? nReceive : nPoint, data.exchangedReference);
                const index incoming = nReceive;
                const auto placePoints = [&](const auto &rows, bool sparse)
                {
                    std::vector<PointRow> result;
                    for (auto row : rows)
                    {
                        DNDS_check_throw_info(std::isfinite(row.height) && row.height >= 0 &&
                                                  (row.id >= 0 || (sparse && row.id >= -incoming)),
                                              "invalid WM1 sample");
                        result.push_back({row.id >= 0 ? slot(row.id) : narrow(row.id), narrow(row.guardEnd), row.height});
                    }
                    return place(result);
                };
                index previous = 0;
                for (auto row : points)
                {
                    if (IsMixedWall(data.mode))
                        DNDS_check_throw_info(row.height > 0 && (row.guardEnd == PointRow::SampledAdjacent || row.guardEnd == PointRow::SampledGap),
                                              "invalid mixed wall sample or adjacency flag");
                    else if (dense)
                        DNDS_check_throw_info(row.guardEnd == -1, "dense WM1 sample has a pressure offset");
                    else if (candidateOnly)
                        DNDS_check_throw_info(row.height > 0 && (row.guardEnd == PointRow::SampledAdjacent ||
                                                                  (!firstValid && row.guardEnd == PointRow::SampledGap)),
                                              "invalid WM1 candidate-only matching record");
                    else
                        DNDS_check_throw_info(row.height > 0 && row.guardEnd >= previous && row.guardEnd <= nRange,
                                              "invalid WM1 pressure prefix");
                    previous = row.guardEnd;
                }
                if (!dense && !candidateOnly)
                    DNDS_check_throw_info(previous == nRange, "unaddressed WM1 pressure prefix rows");
                for (auto row : ranges)
                    DNDS_check_throw_info(dense ? row.begin > 0 && row.end == 0 :
                                              (row.begin < 0 ? row.begin >= -nReceive && row.end == 0 : row.end > row.begin && row.end <= nGuard),
                                          "invalid WM1 received segment or local pressure range");
                DNDS_check_throw_info(!dense || nRange == nReceive, "WM1 dense ray segment count differs from its receive extent");
                if (dense)
                    for (auto row : tasks)
                        validateReference(row.wall);
                if (IsMixedWall(data.mode))
                    for (auto row : cells)
                        DNDS_check_throw_info(row.height > 0 && (row.guardEnd == PointRow::SampledAdjacent || row.guardEnd == PointRow::SampledGap),
                                              "invalid mixed wall donor sample or adjacency flag");
                data.points = placePoints(points, !dense);
                data.cells = placePoints(cells, false);
                data.tasks = place(tasks);
                data.ranges = place(ranges);
                std::vector<std::int32_t> localGuards;
                localGuards.reserve(guards.size());
                for (auto id : guards)
                    localGuards.push_back(slot(id));
                data.guards = place(localGuards);
            });
            index agreement[4]{index(data.mode), -index(data.mode), data.window, -data.window};
            MPI_Allreduce(MPI_IN_PLACE, agreement, 4, DNDS_MPI_INDEX, MPI_MIN, mpi.comm);
            DNDS_check_throw_info(agreement[0] == -agreement[1] && agreement[2] == -agreement[3], "WM1 rank archives disagree on selection mode");
            data.route = Runtime::RowTransferPlan::Known(communication, data.tasks.RowCount(), receiveCount,
                                                          std::move(send), std::move(receive));
            return data;
        }
    };
}
