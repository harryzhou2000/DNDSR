#pragma once

#include "DistanceStack.hpp"
#include "Geom/DyadicTree/DistributedDyadicTree.hpp"

namespace DNDS::Geom::TreeOverset
{
    /// Outward arithmetic for finite data. No infinities or tag arithmetic are
    /// admitted. The represented trace is the exact convex constraint applied
    /// to the supplied binary corner values, not its rounded representative.
    namespace Q1Arithmetic
    {
        using Interval = ElementsGeometry::ScalarInterval;
        inline real Down(real x) { return std::nextafter(x, -std::numeric_limits<real>::infinity()); }
        inline real Up(real x) { return std::nextafter(x, std::numeric_limits<real>::infinity()); }
        inline Interval Add(Interval a, Interval b) { return {Down(a.lower + b.lower), Up(a.upper + b.upper)}; }
        inline Interval Sub(Interval a, Interval b) { return {Down(a.lower - b.upper), Up(a.upper - b.lower)}; }
        inline Interval Mul(Interval a, Interval b)
        {
            const std::array<real, 4> values{a.lower * b.lower, a.lower * b.upper, a.upper * b.lower, a.upper * b.upper};
            return {Down(*std::min_element(values.begin(), values.end())), Up(*std::max_element(values.begin(), values.end()))};
        }
        inline bool Finite(Interval a) { return std::isfinite(a.lower) && std::isfinite(a.upper) && a.lower <= a.upper; }
        inline real AbsUpper(Interval a) { return std::max(std::abs(a.lower), std::abs(a.upper)); }
    }

    struct Q1Value
    {
        bool finite = false;
        ElementsGeometry::ScalarInterval represented{};
        /// Error against the supplied true-distance target. It is separate
        /// from represented-field evaluation error and never omitted or used
        /// as an unproved zero. Synthetic constraints add spatial variation.
        real sourceError = 0;
    };

    /// 2x2 bilinear / 2x2x2 trilinear pieces, with x as the fastest index.
    template <int dim>
    struct PiecewiseQ1
    {
        static constexpr unsigned NodeCount = dim == 2 ? 9 : 27;
        using Key = DyadicTree::DyadicNodeKey<dim>;
        using Node = std::array<uint64_t, dim>;
        std::array<Q1Value, NodeCount> values{};

        static std::array<unsigned, dim> Digits(unsigned slot)
        {
            std::array<unsigned, dim> result;
            for (auto &digit : result)
            {
                digit = slot % 3;
                slot /= 3;
            }
            return result;
        }
        static unsigned Slot(const std::array<unsigned, dim> &digits)
        {
            unsigned result = 0, factor = 1;
            for (auto digit : digits)
            {
                result += factor * digit;
                factor *= 3;
            }
            return result;
        }
        /// Doubled lattice keys represent half-knots even at maximum depth.
        static Node Position(Key key, unsigned height, unsigned slot)
        {
            const auto digits = Digits(slot);
            const auto side = uint64_t(1) << (height - key.level);
            Node result;
            for (int axis = 0; axis < dim; ++axis)
                result[axis] = 2 * uint64_t(key.anchor[axis]) + digits[axis] * side;
            return result;
        }
        static bool Contains(Key key, unsigned height, const Node &node)
        {
            const auto side = uint64_t(1) << (height - key.level);
            for (int axis = 0; axis < dim; ++axis)
                if (node[axis] < 2 * uint64_t(key.anchor[axis]) || node[axis] > 2 * (uint64_t(key.anchor[axis]) + side))
                    return false;
            return true;
        }
        bool Finite() const
        {
            return std::all_of(values.begin(), values.end(), [](const auto &v)
                               { return v.finite && Q1Arithmetic::Finite(v.represented) && std::isfinite(v.sourceError); });
        }
        /// Query box in normalized root coordinates; intersect all subpieces
        /// touched by the enclosure, including exact shared-knot locations.
        Q1Value Evaluate(Key key, const ElementsGeometry::QueryBox &point, unsigned height) const
        {
            using namespace Q1Arithmetic;
            Q1Value result;
            real lower = std::numeric_limits<real>::infinity(), upper = -lower, error = 0;
            bool touched = false;
            const real rootScale = std::ldexp(real(1), -int(height));
            const real halfSide = std::ldexp(real(1), -int(key.level) - 1);
            for (unsigned piece = 0; piece < (1u << dim); ++piece)
            {
                std::array<Interval, dim> xi;
                bool intersects = true;
                for (int axis = 0; axis < dim; ++axis)
                {
                    const real lo = key.anchor[axis] * rootScale + ((piece >> axis) & 1u) * halfSide;
                    const real a = std::max(lo, point.lower[axis]), b = std::min(lo + halfSide, point.upper[axis]);
                    if (a > b)
                    {
                        intersects = false;
                        break;
                    }
                    xi[axis] = Mul(Sub({a, b}, {lo, lo}), {1 / halfSide, 1 / halfSide});
                    xi[axis].lower = std::max(real(0), xi[axis].lower);
                    xi[axis].upper = std::min(real(1), xi[axis].upper);
                }
                if (!intersects)
                    continue;
                touched = true;
                Interval sum{};
                for (unsigned corner = 0; corner < (1u << dim); ++corner)
                {
                    Interval weight{1, 1};
                    std::array<unsigned, dim> digits;
                    for (int axis = 0; axis < dim; ++axis)
                    {
                        digits[axis] = ((piece >> axis) & 1u) + ((corner >> axis) & 1u);
                        weight = Mul(weight, (corner >> axis) & 1u ? xi[axis] : Sub({1, 1}, xi[axis]));
                    }
                    // A structurally zero coefficient cannot require a value
                    // on the other side of a finite/tagged trace boundary.
                    bool zero = false;
                    for (int axis = 0; axis < dim; ++axis)
                        zero = zero || (((corner >> axis) & 1u) ? xi[axis].upper == 0 : xi[axis].lower == 1);
                    if (zero)
                        continue;
                    const auto &value = values[Slot(digits)];
                    if (!value.finite)
                        return {};
                    sum = Add(sum, Mul(weight, value.represented));
                    error = std::max(error, value.sourceError);
                }
                lower = std::min(lower, sum.lower);
                upper = std::max(upper, sum.upper);
            }
            if (touched && FiniteInterval(lower, upper))
                result = {true, {lower, upper}, error};
            return result;
        }
        static bool FiniteInterval(real lower, real upper) { return Q1Arithmetic::Finite({lower, upper}); }
        /// Conservative Lipschitz constant for the gap in normalized L-infinity
        /// distance. Sum of component slope bounds avoids a rounded square root.
        real GapLipschitz(const PiecewiseQ1 &other, unsigned level) const
        {
            DNDS_check_throw_info(Finite() && other.Finite(), "Q1 slope requires finite patches");
            using namespace Q1Arithmetic;
            real total = 0;
            for (int axis = 0; axis < dim; ++axis)
            {
                real maximum = 0;
                for (unsigned slot = 0; slot < NodeCount; ++slot)
                {
                    auto digits = Digits(slot);
                    if (digits[axis] == 2)
                        continue;
                    ++digits[axis];
                    const auto next = Slot(digits);
                    const auto a = Sub(other.values[slot].represented, values[slot].represented);
                    const auto b = Sub(other.values[next].represented, values[next].represented);
                    maximum = std::max(maximum, Up(std::ldexp(AbsUpper(Sub(b, a)), int(level) + 1)));
                }
                total = Up(total + maximum);
            }
            return total;
        }
    };
}
