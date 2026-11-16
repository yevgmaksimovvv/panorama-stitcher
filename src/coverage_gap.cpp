#include "panorama/coverage_gap.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace panorama {
namespace {
std::optional<CoverageGapSourceProof> mesh_enclosure(const ForwardSourceMesh &mesh,Point2d p,Point2d q,double a,double b) {
    for(const auto&plane:mesh.support_planes()) {
        const long double start=static_cast<long double>(plane.normal.x)*p.x+static_cast<long double>(plane.normal.y)*p.y;
        const long double slope=static_cast<long double>(plane.normal.x)*(static_cast<long double>(q.x)-p.x)+
                                static_cast<long double>(plane.normal.y)*(static_cast<long double>(q.y)-p.y);
        const auto first=start+a*slope,second=start+b*slope;
        const auto error=256*std::numeric_limits<long double>::epsilon()*
            (std::abs(static_cast<long double>(plane.normal.x)*p.x)+std::abs(static_cast<long double>(plane.normal.y)*p.y)+
             std::abs(slope)+std::abs(plane.upper_bound)+1);
        const auto lower=std::nextafter(double(std::min(first,second)-error),-INFINITY),
                   upper=std::nextafter(double(std::max(first,second)+error),INFINITY);
        if(lower>plane.upper_bound) {
            CoverageGapSourceProof out;out.outside_side=4;out.separating_plane=plane;
            out.minimum_projection=lower;out.maximum_projection=upper;return out;
        }
    }
    return {};
}
std::optional<CoverageGapSourceProof> enclosure(const CoverageGapView &view, Point2d p, Point2d q, double a,
                                                double b) {
    const auto &h = view.chart_to_source;
    const auto dx = q.x - p.x, dy = q.y - p.y;
    const double x0 = h[0] * p.x + h[1] * p.y + h[2], x1 = h[0] * dx + h[1] * dy,
                 y0 = h[3] * p.x + h[4] * p.y + h[5], y1 = h[3] * dx + h[4] * dy,
                 d0 = h[6] * p.x + h[7] * p.y + h[8], d1 = h[6] * dx + h[7] * dy;
    const auto da = d0 + a * d1, db = d0 + b * d1;
    if (!std::isfinite(da) || !std::isfinite(db) || da * db <= 0)
        return {};
    CoverageGapSourceProof out;
    constexpr double roundoff = 1e-12;
    if (!view.deformation) {
        const auto ua = ((x0 + a * x1) / da + .5) / view.width, ub = ((x0 + b * x1) / db + .5) / view.width,
                   va = ((y0 + a * y1) / da + .5) / view.height, vb = ((y0 + b * y1) / db + .5) / view.height;
        out.min_u = std::min(ua, ub) - roundoff;
        out.max_u = std::max(ua, ub) + roundoff;
        out.min_v = std::min(va, vb) - roundoff;
        out.max_v = std::max(va, vb) + roundoff;
    } else {
        const auto mid = (a + b) / 2, d = d0 + mid * d1;
        const Point2d before{((x0 + mid * x1) / d + .5) / view.width,
                             ((y0 + mid * y1) / d + .5) / view.height};
        const auto point = invert_local_point(*view.deformation, before, roundoff);
        if (!point)
            return {};
        const auto denominator = std::min(std::abs(da), std::abs(db));
        const auto ux = std::abs(std::fma(x1, d0, -x0 * d1)) / view.width,
                   vy = std::abs(std::fma(y1, d0, -y0 * d1)) / view.height;
        const auto base_slope=std::hypot(ux,vy)/(denominator*denominator);
        const auto slope=view.deformation->lipschitz_bound<1
            ? base_slope/(1-view.deformation->lipschitz_bound)
            : base_slope*local_inverse_lipschitz_bound(*view.deformation);
        const auto radius = slope * (b - a) / 2 * (1 + 1e-12) + 2 * roundoff;
        out.min_u = point->x - radius;
        out.max_u = point->x + radius;
        out.min_v = point->y - radius;
        out.max_v = point->y + radius;
    }
    if (!std::isfinite(out.min_u) || !std::isfinite(out.max_u) || !std::isfinite(out.min_v) ||
        !std::isfinite(out.max_v))
        return {};
    return out;
}
} // namespace
CoverageGapProof prove_coverage_gap(Point2d p, Point2d q, std::span<const CoverageGapView> views,
                                    std::size_t maximum_intervals, std::size_t maximum_depth) {
    if (views.empty() || views.size() > 15 || !maximum_intervals || maximum_intervals > 65536 ||
        !maximum_depth || maximum_depth > 24 || !std::isfinite(p.x) || !std::isfinite(p.y) ||
        !std::isfinite(q.x) || !std::isfinite(q.y))
        throw std::invalid_argument("Invalid continuous coverage proof budget");
    for (const auto &view : views) {
        if (view.width < 2 || view.height < 2 || !invert_homography(view.chart_to_source))
            throw std::invalid_argument("Invalid coverage-proof source geometry");
        if (view.deformation)
            (void)local_displacement(*view.deformation, {.5, .5});
        if(view.mesh && (view.deformation || !view.mesh->certificate().injective ||
           view.mesh->width()!=view.width || view.mesh->height()!=view.height))
            throw std::invalid_argument("Invalid whole-source mesh coverage context");
    }
    struct Interval {
        double a, b;
        std::size_t depth;
    };
    std::vector<Interval> pending{{0, 1, 0}};
    CoverageGapProof out;
    while (!pending.empty() && out.intervals < maximum_intervals) {
        const auto range = pending.back();
        pending.pop_back();
        ++out.intervals;
        bool covered = false, all_outside = true;
        std::vector<CoverageGapSourceProof> proof;
        for (const auto &view : views) {
            if(view.mesh) {
                const Point2d a{p.x+range.a*(q.x-p.x),p.y+range.a*(q.y-p.y)},
                              b{p.x+range.b*(q.x-p.x),p.y+range.b*(q.y-p.y)};
                if(view.mesh->contains_reference_segment(a,b)) {covered=true;break;}
                const auto bounds=mesh_enclosure(*view.mesh,p,q,range.a,range.b);
                if(bounds)proof.push_back(*bounds);else all_outside=false;
                continue;
            }
            const auto bounds = enclosure(view, p, q, range.a, range.b);
            if (!bounds) {
                all_outside = false;
                continue;
            }
            auto value = *bounds;
            if (value.min_u >= 0 && value.max_u < 1 && value.min_v >= 0 && value.max_v < 1) {
                covered = true;
                break;
            }
            if (value.max_u < 0)
                value.outside_side = 0;
            else if (value.min_u >= 1)
                value.outside_side = 1;
            else if (value.max_v < 0)
                value.outside_side = 2;
            else if (value.min_v >= 1)
                value.outside_side = 3;
            else
                all_outside = false;
            proof.push_back(value);
        }
        if (covered)
            continue;
        if (all_outside && proof.size() == views.size()) {
            out.proved = true;
            out.status = "outside_every_estimated_source_footprint";
            out.begin = range.a;
            out.end = range.b;
            out.sources = std::move(proof);
            return out;
        }
        if (range.depth >= maximum_depth)
            continue;
        const auto mid = (range.a + range.b) / 2;
        pending.push_back({mid, range.b, range.depth + 1});
        pending.push_back({range.a, mid, range.depth + 1});
    }
    out.status = pending.empty() ? "no_unobserved_interval_proved" : "coverage_proof_work_budget";
    return out;
}
} // namespace panorama
