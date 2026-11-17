#include "panorama/projective_lens.hpp"
#include "panorama/detail/rounded_interval.hpp"
#include <bit>
#include <stdexcept>
namespace panorama {
namespace {
using namespace detail;
Homography normalize(Homography h) {
    double maximum = 0;
    for (auto v : h) {
        if (!std::isfinite(v))
            throw std::invalid_argument("Nonfinite projective lens matrix");
        maximum = std::max(maximum, std::abs(v));
    }
    if (!maximum)
        throw std::invalid_argument("Zero projective lens matrix");
    int exponent = 0;
    std::frexp(maximum, &exponent);
    for (auto &v : h)
        v = std::ldexp(v, -exponent);
    return h;
}
ProjectiveLensCertificate certify(SeriesFrame f, const Homography &h, double beta, double r2,
                                   Point2d padding = {}) {
    ProjectiveLensCertificate out;
    double ex=f.width/2.,ey=f.height/2.,maximum_rho=1;
    if (padding.x>0 || padding.y>0) {
        ex=up(ex+padding.x);ey=up(ey+padding.y);
        const auto squared=interval(ex)*interval(ex)+interval(ey)*interval(ey);
        maximum_rho=(squared/interval(r2)).hi;
        const auto effective=interval(beta)*interval(maximum_rho);
        if (!division_lens_domain_supported(squared.hi,beta>=0?effective.hi:effective.lo)) {
            out.status="unproved_deformed_lens_disk";
            return out;
        }
    }
    const auto a = interval(h[6]) * interval((f.width - 1) / 2.) +
                   interval(h[7]) * interval((f.height - 1) / 2.) + interval(h[8]);
    const auto k = a * interval(beta) / interval(r2), d = interval(1) + interval(beta) * Interval{0, maximum_rho};
    out.minimum_lens_denominator = d.lo;
    if (!(d.lo > 0)) {
        out.status = "unproved_lens_denominator";
        return out;
    }
    auto range = Interval{std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()};
    for (auto aa : {a.lo, a.hi})
        for (auto kk : {k.lo, k.hi}) {
            const auto value = interval(aa) + quadratic_range(kk, h[6], ex) + quadratic_range(kk, h[7], ey);
            range.lo = std::min(range.lo, value.lo);
            range.hi = std::max(range.hi, value.hi);
        }
    const auto scale =
        (interval(std::abs(h[6])) * (interval((f.width - 1) / 2.) * interval(d.hi) + interval(ex)) +
         interval(std::abs(h[7])) *
             (interval((f.height - 1) / 2.) * interval(d.hi) + interval(ey)) +
         interval(std::abs(h[8])) * interval(d.hi))
            .hi;
    const auto guard =
        up((projective_relative_projection_limit + 64 * std::numeric_limits<double>::epsilon()) * scale) +
        std::numeric_limits<double>::denorm_min();
    range = range + Interval{-guard, guard};
    out.numerator_lower = range.lo;
    out.numerator_upper = range.hi;
    out.pole_free = range.lo > 0 || range.hi < 0;
    if (!out.pole_free) {
        out.status = "unproved_source_projective_denominator";
        return out;
    }
    const auto det = interval(h[0]) * (interval(h[4]) * interval(h[8]) - interval(h[5]) * interval(h[7])) -
                     interval(h[1]) * (interval(h[3]) * interval(h[8]) - interval(h[5]) * interval(h[6])) +
                     interval(h[2]) * (interval(h[3]) * interval(h[7]) - interval(h[4]) * interval(h[6]));
    if (!(det.lo > 0 || det.hi < 0)) {
        out.status = "unproved_source_projective_determinant";
        return out;
    }
    out.reverses_orientation = (det.lo > 0) != (range.lo > 0);
    out.injective = true;
    out.status = "certified_projective_division_source";
    return out;
}
bool inside(const ProjectiveLensSource &s, Point2d p) {
    return p.x >= -.5 && p.y >= -.5 && p.x <= s.width() - .5 && p.y <= s.height() - .5;
}
std::optional<Point2d> from_ideal(const ProjectiveLensSource &target, Point2d ideal) {
    if (target.division_coefficient() == 0) {
        const auto e = 64 * std::numeric_limits<double>::epsilon() *
                       std::max({1., double(target.width()), double(target.height()), std::abs(ideal.x),
                                 std::abs(ideal.y)});
        if (ideal.x < -.5 - e || ideal.y < -.5 - e || ideal.x > target.width() - .5 + e ||
            ideal.y > target.height() - .5 + e)
            return {};
        return Point2d{std::clamp(ideal.x, -.5, target.width() - .5),
                       std::clamp(ideal.y, -.5, target.height() - .5)};
    }
    const auto centre = target.centre();
    const Point2d offset{ideal.x - centre.x, ideal.y - centre.y};
    const auto limit = std::sqrt(target.radius_squared()) / (1 + target.division_coefficient());
    const auto uncertainty = 64 * std::numeric_limits<double>::epsilon() *
                             std::max({1., limit, std::abs(offset.x), std::abs(offset.y)});
    if (std::hypot(offset.x, offset.y) > limit + uncertainty)
        return {};
    const auto native =
        division_native_offset(offset, target.radius_squared(), target.division_coefficient());
    if (!native)
        throw std::runtime_error("Acquired projective lens inverse is numerically unproved");
    Point2d p{centre.x + native->offset.x, centre.y + native->offset.y};
    const auto roundoff =
        64 * std::numeric_limits<double>::epsilon() *
        std::max({1., double(target.width()), double(target.height()), std::abs(p.x), std::abs(p.y)});
    if (p.x < -.5 - roundoff || p.y < -.5 - roundoff || p.x > target.width() - .5 + roundoff ||
        p.y > target.height() - .5 + roundoff)
        return {};
    return Point2d{std::clamp(p.x, -.5, target.width() - .5), std::clamp(p.y, -.5, target.height() - .5)};
}
std::optional<Point2d> pair_map(const ProjectiveLensSource &a, const ProjectiveLensSource &b,
                                const Homography &h, Point2d p) {
    if (!std::isfinite(p.x) || !std::isfinite(p.y))
        throw std::invalid_argument("Nonfinite projective lens pair point");
    if (!inside(a, p))
        return {};
    std::optional<Point2d> ideal = p;
    if (a.division_coefficient() != 0) {
        const auto c = a.centre();
        ideal = division_ideal_offset({p.x - c.x, p.y - c.y}, a.radius_squared(), a.division_coefficient());
        if (ideal) {
            ideal->x += c.x;
            ideal->y += c.y;
        }
    }
    const auto q = ideal ? project(h, *ideal) : std::nullopt;
    return q ? from_ideal(b, *q) : std::nullopt;
}
} // namespace
ProjectiveLensSource::ProjectiveLensSource(SeriesFrame frame, const Homography &h, double beta)
    : frame_(frame), beta_(beta), h_(normalize(h)) {
    if (frame.width < 2 || frame.height < 2 || frame.width > 32'000'000 / frame.height)
        throw std::invalid_argument("Invalid projective lens source dimensions");
    centre_ = {(frame.width - 1) / 2., (frame.height - 1) / 2.};
    radius_squared_ = frame.width * double(frame.width) / 4 + frame.height * double(frame.height) / 4;
    validate_division_lens(radius_squared_, beta);
    const auto inverse = invert_homography(h_);
    if (!inverse)
        throw std::invalid_argument("Singular projective lens matrix");
    inverse_ = *inverse;
    certificate_ = certify(frame, h_, beta, radius_squared_);
}
ProjectiveLensCertificate ProjectiveLensSource::certificate_with_native_padding(Point2d padding) const {
    if (!std::isfinite(padding.x)||!std::isfinite(padding.y)||padding.x<0||padding.y<0)
        throw std::invalid_argument("Invalid projective lens chart padding");
    if (padding.x==0 && padding.y==0) return certificate_;
    return certify(frame_,h_,beta_,radius_squared_,padding);
}
std::optional<Point2d> ProjectiveLensSource::original_to_reference(Point2d p) const {
    if (!std::isfinite(p.x) || !std::isfinite(p.y))
        throw std::invalid_argument("Nonfinite projective lens source point");
    if (!inside(*this, p))
        return {};
    if (!certificate_.injective)
        throw std::runtime_error("Projective lens source domain is unproved");
    const auto ideal = division_ideal_offset({p.x - centre_.x, p.y - centre_.y}, radius_squared_, beta_);
    const auto q = ideal ? project(h_, {ideal->x + centre_.x, ideal->y + centre_.y}) : std::nullopt;
    if (!q)
        throw std::runtime_error("Certified projective lens forward query is unresolved");
    return q;
}
std::optional<Point2d> ProjectiveLensSource::reference_to_original(Point2d p) const {
    if (!std::isfinite(p.x) || !std::isfinite(p.y))
        throw std::invalid_argument("Nonfinite projective lens chart point");
    if (!certificate_.injective)
        throw std::runtime_error("Projective lens inverse domain is unproved");
    const auto ideal = project(inverse_, p);
    if (!ideal)
        throw std::runtime_error("Projective lens inverse query is unresolved");
    return from_ideal(*this, *ideal);
}
ProjectiveLensBounds ProjectiveLensSource::reference_bounds(std::size_t count) const {
    if (!certificate_.injective || count < 1 || count > 256)
        throw std::invalid_argument("Unproved source or invalid boundary-bound work budget");
    using namespace detail;
    std::array<Interval, 3> a;
    for (unsigned r = 0; r < 3; ++r)
        a[r] = interval(h_[3 * r]) * interval(centre_.x) + interval(h_[3 * r + 1]) * interval(centre_.y) +
               interval(h_[3 * r + 2]);
    ProjectiveLensBounds out{INFINITY, INFINITY, -INFINITY, -INFINITY};
    // The map is a diffeomorphism: either coordinate has nonzero gradient
    // inside. Its extrema therefore lie on the boundary. Interval edge
    // enclosures, not sampled corners, conservatively contain the full image.
    for (unsigned edge = 0; edge < 4; ++edge)
        for (std::size_t k = 0; k < count; ++k) {
            const double hx = width() / 2., hy = height() / 2.;
            Interval x, y;
            if (edge < 2) {
                x = interval(edge ? hx : -hx);
                y = {down(-hy + 2 * hy * k / count), up(-hy + 2 * hy * (k + 1) / count)};
            } else {
                y = interval(edge == 2 ? -hy : hy);
                x = {down(-hx + 2 * hx * k / count), up(-hx + 2 * hx * (k + 1) / count)};
            }
            const auto d =
                interval(1) + interval(beta_) * (square(x) + square(y)) / interval(radius_squared_);
            std::array<Interval, 3> q;
            for (unsigned r = 0; r < 3; ++r)
                q[r] = a[r] * d + interval(h_[3 * r]) * x + interval(h_[3 * r + 1]) * y;
            q[2].lo = std::max(q[2].lo, certificate_.numerator_lower);
            q[2].hi = std::min(q[2].hi, certificate_.numerator_upper);
            const auto xx = q[0] / q[2], yy = q[1] / q[2];
            out.left = std::min(out.left, xx.lo);
            out.right = std::max(out.right, xx.hi);
            out.top = std::min(out.top, yy.lo);
            out.bottom = std::max(out.bottom, yy.hi);
        }
    if (!std::isfinite(out.left) || !std::isfinite(out.right) || !std::isfinite(out.top) ||
        !std::isfinite(out.bottom))
        throw std::runtime_error("Source boundary enclosure is numerically unresolved");
    return out;
}
std::optional<Point2d> map_projective_lens_pair(const ProjectiveLensSource &a, const ProjectiveLensSource &b,
                                                Point2d p) {
    return ProjectiveLensPair(a, b).forward(p);
}
ProjectiveLensPair::ProjectiveLensPair(const ProjectiveLensSource &a, const ProjectiveLensSource &b)
    : first_(a), second_(b) {
    if (!a.certificate().injective || !b.certificate().injective)
        throw std::invalid_argument("Projective lens pair lacks full-source proof");
    const auto forward = multiply_homographies(b.inverse_homography(), a.homography()),
               backward = multiply_homographies(a.inverse_homography(), b.homography());
    if (!forward || !backward)
        throw std::invalid_argument("Unresolved projective lens relative pose");
    forward_ = *forward;
    backward_ = *backward;
}
std::optional<Point2d> ProjectiveLensPair::forward(Point2d p) const {
    return pair_map(first_, second_, forward_, p);
}
std::optional<Point2d> ProjectiveLensPair::backward(Point2d p) const {
    return pair_map(second_, first_, backward_, p);
}
std::uint64_t projective_lens_fingerprint(const ProjectiveLensSource &s) {
    std::uint64_t hash = 14695981039346656037ULL;
    const auto add = [&](std::uint64_t n) {
        for (unsigned b = 0; b < 8; ++b) {
            hash ^= (n >> (8 * b)) & 255;
            hash *= 1099511628211ULL;
        }
    };
    const auto scalar = [&](double x) { add(std::bit_cast<std::uint64_t>(x == 0 ? 0. : x)); };
    add(s.width());
    add(s.height());
    for (auto v : s.homography())
        scalar(v);
    scalar(s.division_coefficient());
    return hash;
}
} // namespace panorama
