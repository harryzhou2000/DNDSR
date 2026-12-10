#pragma once

#include "Cauchy/Boundary/EquilibriumWallColumn.hpp"
#include <cstdint>
#include <limits>

namespace DNDS::Cauchy::WallModel
{
#ifdef __CUDACC__
#define DNDS_WM_CALLABLE __host__ __device__
#else
#define DNDS_WM_CALLABLE
#endif

    using CellState = std::array<double, 5>;
    using Direction = std::array<double, 3>;

    struct WallReference
    {
        Direction normal;
        double temperature;
    };

    struct PressureRange
    {
        double low = std::numeric_limits<double>::infinity(), high = 0;

        DNDS_WM_CALLABLE void Add(double p)
        {
            if (!(p > 0 && std::isfinite(p)))
                low = 0;
            else
            {
                low = std::min(low, p);
                high = std::max(high, p);
            }
        }
        DNDS_WM_CALLABLE void Merge(PressureRange other)
        {
            low = std::min(low, other.low);
            high = std::max(high, other.high);
        }
        DNDS_WM_CALLABLE bool Allows(PressureRange next = {std::numeric_limits<double>::infinity(), 0}) const
        {
            const double minimum = std::min(low, next.low);
            return minimum > 0 && std::max(high, next.high) <= 1.12 * minimum;
        }
    };

    struct StationFlux
    {
        double height = 0;
        double shear = 0, heat = 0;
        Direction direction{};
    };

    DNDS_WM_CALLABLE inline double Dot(Direction left, Direction right)
    {
        return left[0] * right[0] + left[1] * right[1] + left[2] * right[2];
    }

    template <bool checkTangency = true>
    DNDS_WM_CALLABLE inline StationFlux MatchStation(const GasProperties &gas, WallReference wall,
                                                     const CellState &state, double pressure, double height,
                                                     const ColumnOptions &options = {})
    {
        if (!(height > 0 && pressure > 0 && std::isfinite(pressure)))
            return {};
        Direction velocity{state[1] / state[0], state[2] / state[0], state[3] / state[0]};
        const double normalVelocity = Dot(velocity, wall.normal);
        for (int d = 0; d < 3; ++d)
            velocity[d] -= normalVelocity * wall.normal[d];
        const double speed = std::sqrt(Dot(velocity, velocity));
        if constexpr (checkTangency)
            if (!(speed >= .035 && std::abs(normalVelocity) <= .35 * speed))
                return {};
        if (speed > 0)
            for (auto &v : velocity)
                v /= speed;
        else
            velocity = {};
        const double temperature = pressure / (state[0] * gas.gasConstant);
        const auto flux = SolveColumn(gas, options, {height, pressure, wall.temperature, temperature, speed});
        return flux.converged ? StationFlux{height, flux.shear, flux.heatIntoWall, velocity} : StationFlux{};
    }

    struct MatchWindow
    {
        StationFlux older{}, previous{};

        DNDS_WM_CALLABLE StationFlux Extend(StationFlux current, int width)
        {
            const auto directionsAgree = [](StationFlux a, StationFlux b)
            { return a.height > 0 && b.height > 0 && Dot(a.direction, b.direction) >= .9; };
            const auto spread = [width](double a, double b, double c, double floor)
            {
                if (width == 2)
                    a = b;
                return std::max({a, b, c}) - std::min({a, b, c}) <=
                       .25 * std::max({std::abs(a), std::abs(b), std::abs(c), floor});
            };
            const bool stable = directionsAgree(previous, current) &&
                                (width == 2 || (directionsAgree(older, previous) && directionsAgree(older, current))) &&
                                spread(older.shear, previous.shear, current.shear, 1e-5) &&
                                spread(older.heat, previous.heat, current.heat, 1e-4);
            const auto choice = stable ? (width == 2 ? previous : older) : StationFlux{};
            older = previous;
            previous = current;
            return choice;
        }
    };

    /// The payload is an all-double record; the schedule supplies its segment
    /// length and ordering. An unset height encodes an ineligible station.
    struct SegmentFlux
    {
        struct PrefixFlux
        {
            PressureRange pressure{};
            StationFlux flux{};
        };
        PressureRange pressure{};
        PrefixFlux internal{}, head[2]{};
        StationFlux tail[2]{};
    };
    static_assert(sizeof(SegmentFlux) == 38 * sizeof(double));

    template <class View>
    DNDS_WM_CALLABLE void WriteFlux(View output, std::int64_t row, int offset, StationFlux flux)
    {
        output(row, offset) = flux.height;
        output(row, offset + 1) = flux.shear;
        output(row, offset + 2) = flux.heat;
        for (int d = 0; d < 3; ++d)
            output(row, offset + 3 + d) = flux.direction[d];
    }

    template <class View>
    DNDS_WM_CALLABLE StationFlux ReadFlux(View input, std::int64_t row, int offset)
    {
        return {input(row, offset), input(row, offset + 1), input(row, offset + 2),
                {input(row, offset + 3), input(row, offset + 4), input(row, offset + 5)}};
    }

    template <class View>
    DNDS_WM_CALLABLE void WriteSegment(View output, std::int64_t row, SegmentFlux segment)
    {
        output(row, 0) = segment.pressure.low;
        output(row, 1) = segment.pressure.high;
        const auto prefix = [&](int at, SegmentFlux::PrefixFlux value)
        {
            output(row, at) = value.pressure.low;
            output(row, at + 1) = value.pressure.high;
            WriteFlux(output, row, at + 2, value.flux);
        };
        prefix(2, segment.internal);
        for (int i = 0; i < 2; ++i)
        {
            prefix(10 + 8 * i, segment.head[i]);
            WriteFlux(output, row, 26 + 6 * i, segment.tail[i]);
        }
    }

    template <class View>
    DNDS_WM_CALLABLE SegmentFlux ReadSegment(View input, std::int64_t row)
    {
        SegmentFlux result;
        result.pressure = {input(row, 0), input(row, 1)};
        const auto prefix = [&](int at) -> SegmentFlux::PrefixFlux
        { return {{input(row, at), input(row, at + 1)}, ReadFlux(input, row, at + 2)}; };
        result.internal = prefix(2);
        for (int i = 0; i < 2; ++i)
        {
            result.head[i] = prefix(10 + 8 * i);
            result.tail[i] = ReadFlux(input, row, 26 + 6 * i);
        }
        return result;
    }

    template <class PointAt, class StateAt, class PressureOf>
    DNDS_WM_CALLABLE SegmentFlux EvaluateSegment(int count, int width, const GasProperties &gas, WallReference wall,
                                                  PointAt pointAt, StateAt stateAt, PressureOf pressureOf)
    {
        SegmentFlux result;
        MatchWindow window;
        for (int i = 0; i < count; ++i)
        {
            const auto point = pointAt(i);
            const auto state = stateAt(point.slot);
            const double p = pressureOf(state);
            result.pressure.Add(p);
            if (i < width - 1)
                result.head[i].pressure = result.pressure;
            if (!result.pressure.Allows())
                break;
            auto value = MatchStation(gas, wall, state, p, point.height);
            if (i < width - 1)
                result.head[i].flux = value;
            const auto match = window.Extend(value, width);
            if (match.height > 0)
            {
                result.internal = {result.pressure, match};
                break;
            }
        }
        result.tail[0] = window.older;
        result.tail[1] = window.previous;
        return result;
    }

    template <class SegmentAt, class CountAt>
    DNDS_WM_CALLABLE StationFlux SelectSegments(int count, int width, SegmentAt at, CountAt countAt)
    {
        PressureRange preceding;
        MatchWindow window;
        for (int i = 0; i < count; ++i)
        {
            const auto segment = at(i);
            const int length = countAt(i);
            for (int j = 0; j < std::min(length, width - 1); ++j)
            {
                if (!preceding.Allows(segment.head[j].pressure))
                    return {};
                const auto match = window.Extend(segment.head[j].flux, width);
                if (match.height > 0)
                    return match;
            }
            if (segment.internal.flux.height > 0)
                return preceding.Allows(segment.internal.pressure) ? segment.internal.flux : StationFlux{};
            preceding.Merge(segment.pressure);
            if (!preceding.Allows())
                return {};
            if (length >= width - 1)
                window = {segment.tail[0], segment.tail[1]};
        }
        return {};
    }
}

#undef DNDS_WM_CALLABLE
