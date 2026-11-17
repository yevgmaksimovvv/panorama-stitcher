#pragma once
#include <algorithm>
#include <cmath>
#include <limits>
namespace panorama::detail {
static_assert(std::numeric_limits<double>::is_iec559);
struct Interval {
    double lo, hi;
};
inline double down(double x) { return std::nextafter(x, -std::numeric_limits<double>::infinity()); }
inline double up(double x) { return std::nextafter(x, std::numeric_limits<double>::infinity()); }
inline Interval entire_interval() {
    return {-std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()};
}
inline Interval interval(double x) { return {x, x}; }
inline Interval operator+(Interval a, Interval b) {
    const auto lo = a.lo + b.lo, hi = a.hi + b.hi;
    return std::isnan(lo) || std::isnan(hi) ? entire_interval() : Interval{down(lo), up(hi)};
}
inline Interval operator-(Interval a, Interval b) { return a + Interval{-b.hi, -b.lo}; }
inline Interval operator*(Interval a, Interval b) {
    const double v[]{a.lo * b.lo, a.lo * b.hi, a.hi * b.lo, a.hi * b.hi};
    for (auto x : v)
        if (std::isnan(x))
            return entire_interval();
    const auto [lo, hi] = std::minmax_element(std::begin(v), std::end(v));
    return {down(*lo), up(*hi)};
}
inline Interval operator/(Interval a, Interval b) {
    if (b.lo <= 0 && b.hi >= 0)
        return entire_interval();
    return a * Interval{down(1 / b.hi), up(1 / b.lo)};
}
inline Interval square(Interval a) {
    const auto low = a.lo <= 0 && a.hi >= 0 ? 0 : std::min(a.lo * a.lo, a.hi * a.hi);
    return {std::max(0., down(low)), up(std::max(a.lo * a.lo, a.hi * a.hi))};
}
inline Interval square_root(Interval a) {
    if (a.lo < 0 || std::isnan(a.hi))
        return entire_interval();
    return {std::max(0., down(std::sqrt(a.lo))), up(std::sqrt(a.hi))};
}
inline Interval absolute(Interval a) {
    return {a.lo <= 0 && a.hi >= 0 ? 0 : std::min(std::abs(a.lo), std::abs(a.hi)),
            std::max(std::abs(a.lo), std::abs(a.hi))};
}
inline Interval quadratic_range(double k, double b, double half) {
    const auto evaluate = [&](Interval x) { return interval(k) * square(x) + interval(b) * x; };
    auto left = evaluate(interval(-half)), right = evaluate(interval(half));
    Interval out{std::min(left.lo, right.lo), std::max(left.hi, right.hi)};
    if (k != 0) {
        auto root = interval(-b) / (interval(2) * interval(k));
        root.lo = std::max(root.lo, -half);
        root.hi = std::min(root.hi, half);
        if (root.lo <= root.hi) {
            const auto value = evaluate(root);
            out.lo = std::min(out.lo, value.lo);
            out.hi = std::max(out.hi, value.hi);
        }
    }
    return out;
}
} // namespace panorama::detail
