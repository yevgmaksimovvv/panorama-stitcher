#include "panorama/inverse_mesh.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace panorama {
namespace {
struct P {
    long double x, y;
};
P operator+(P a, P b) { return {a.x + b.x, a.y + b.y}; }
P operator-(P a, P b) { return {a.x - b.x, a.y - b.y}; }
P operator*(P a, long double s) { return {a.x * s, a.y * s}; }
P wide(Point2d p) { return {p.x, p.y}; }
long double cross(P a, P b) { return a.x * b.y - a.y * b.x; }
// Conservative roundoff guard for double input coordinates accumulated in
// long double. Ambiguous collinearity is refused, never labelled disjoint.
long double guard(P a, P b) {
    return 128 * std::numeric_limits<long double>::epsilon() *
           (std::abs(a.x * b.y) + std::abs(a.y * b.x) + 1);
}
int side(P a, P b, P c) {
    const auto u = b - a, v = c - a;
    const auto d = cross(u, v), e = guard(u, v);
    return d > e ? 1 : d < -e ? -1 : 0;
}
bool disjoint(P a, P b, P c, P d) {
    if (std::max(a.x, b.x) < std::min(c.x, d.x) || std::max(c.x, d.x) < std::min(a.x, b.x) ||
        std::max(a.y, b.y) < std::min(c.y, d.y) || std::max(c.y, d.y) < std::min(a.y, b.y))
        return true;
    const auto s = side(a, b, c), t = side(a, b, d), u = side(c, d, a), v = side(c, d, b);
    return (s && s == t) || (u && u == v);
}
int winding(std::span<const P> b, P p) {
    int n = 0;
    for (std::size_t i = 0; i < b.size(); ++i) {
        const auto a = b[i], q = b[(i + 1) % b.size()];
        if (a.y <= p.y && q.y > p.y && side(a, q, p) > 0)
            ++n;
        if (a.y > p.y && q.y <= p.y && side(a, q, p) < 0)
            --n;
    }
    return n;
}
struct Cell {
    P a, b, c, d;
    P value(long double u, long double v) const { return a + b * u + c * v + d * (u * v); }
    P du(long double v) const { return b + d * v; }
    P dv(long double u) const { return c + d * u; }
};
Cell cell(const MeshDomain &g, std::span<const Point2d> p, std::size_t x, std::size_t y) {
    const auto a = wide(p[y * g.columns + x]), b = wide(p[y * g.columns + x + 1]),
               c = wide(p[(y + 1) * g.columns + x]), d = wide(p[(y + 1) * g.columns + x + 1]);
    return {a, b - a, c - a, d - b - c + a};
}
} // namespace
InverseMesh::InverseMesh(MeshDomain g, std::size_t width, std::size_t height, std::span<const Point2d> p)
    : domain_(g), width_(width), height_(height) {
    if (g.columns < 2 || g.rows < 2 || g.columns > 1025 || g.rows > 1025 || g.columns * g.rows > 1'000'000 ||
        p.size() != g.columns * g.rows || bool(width) != bool(height) ||
        (height && width > 32'000'000 / height) || !std::isfinite(g.left) || !std::isfinite(g.right) ||
        !std::isfinite(g.top) || !std::isfinite(g.bottom) || g.right <= g.left || g.bottom <= g.top ||
        std::max({std::abs(g.left), std::abs(g.right), std::abs(g.top), std::abs(g.bottom)}) > 1e9)
        throw std::invalid_argument("Invalid inverse mesh dimensions/domain");
    for (auto q : p)
        if (!std::isfinite(q.x) || !std::isfinite(q.y) || std::max(std::abs(q.x), std::abs(q.y)) > 1e9)
            throw std::invalid_argument("Invalid inverse mesh native vertex");
    vertices_.assign(p.begin(), p.end());
    long double minimum = std::numeric_limits<long double>::infinity();
    for (std::size_t y = 0; y + 1 < g.rows; ++y)
        for (std::size_t x = 0; x + 1 < g.columns; ++x) {
            const auto q = cell(g, p, x, y);
            bool positive = true;
            for (long double u : {0.L, 1.L})
                for (long double v : {0.L, 1.L}) {
                    const auto a = q.du(v), b = q.dv(u);
                    const auto lower = cross(a, b) - guard(a, b);
                    positive = positive && lower > 0;
                    minimum = std::min(minimum, lower);
                }
            certificate_.rejected_cells += !positive;
        }
    certificate_.minimum_jacobian =
        double(minimum * (g.columns - 1) * (g.rows - 1) / ((g.right - g.left) * (g.bottom - g.top)));
    if (certificate_.rejected_cells) {
        certificate_.status = "unproved_mesh_cell_orientation";
        return;
    }
    std::vector<P> boundary;
    for (std::size_t x = 0; x < g.columns; ++x)
        boundary.push_back(wide(p[x]));
    for (std::size_t y = 1; y < g.rows; ++y)
        boundary.push_back(wide(p[y * g.columns + g.columns - 1]));
    for (std::size_t x = g.columns - 1; x-- > 0;)
        boundary.push_back(wide(p[(g.rows - 1) * g.columns + x]));
    for (std::size_t y = g.rows - 1; --y > 0;)
        boundary.push_back(wide(p[y * g.columns]));
    // At most 4096 segments; the bound is fixed before inspecting geometry.
    for (std::size_t a = 0; a < boundary.size(); ++a)
        for (std::size_t b = a + 1; b < boundary.size(); ++b)
            if (b != a + 1 && !(a == 0 && b + 1 == boundary.size()) &&
                !disjoint(boundary[a], boundary[(a + 1) % boundary.size()], boundary[b],
                          boundary[(b + 1) % boundary.size()])) {
                certificate_.status = "unproved_mesh_boundary_simplicity";
                return;
            }
    certificate_.injective = true;
    // Conservative AABB bins accelerate inverse queries. Every point in a
    // bilinear patch is in the convex hull of its four vertices. Index work is
    // bounded; exhaustion drops the acceleration, never geometric evidence.
    bin_left_ = p[0].x;
    bin_top_ = p[0].y;
    double right = bin_left_, bottom = bin_top_;
    for (auto q : p) {
        bin_left_ = std::min(bin_left_, q.x);
        right = std::max(right, q.x);
        bin_top_ = std::min(bin_top_, q.y);
        bottom = std::max(bottom, q.y);
    }
    bin_width_ = right - bin_left_;
    bin_height_ = bottom - bin_top_;
    bin_columns_ =
        std::min<std::size_t>(256, std::max<std::size_t>(1, std::size_t(std::ceil(bin_width_ / 32))));
    bin_rows_ =
        std::min<std::size_t>(256, std::max<std::size_t>(1, std::size_t(std::ceil(bin_height_ / 32))));
    bins_.resize(bin_columns_ * bin_rows_);
    std::size_t links = 0;
    for (std::size_t y = 0; y + 1 < g.rows && !bins_.empty(); ++y)
        for (std::size_t x = 0; x + 1 < g.columns; ++x) {
            const auto q = cell(g, p, x, y);
            double ax = right, bx = bin_left_, ay = bottom, by = bin_top_;
            for (long double u : {0.L, 1.L})
                for (long double v : {0.L, 1.L}) {
                    const auto a = q.value(u, v);
                    ax = std::min(ax, double(a.x));
                    bx = std::max(bx, double(a.x));
                    ay = std::min(ay, double(a.y));
                    by = std::max(by, double(a.y));
                }
            const auto ix = [&](double a) {
                return std::min(bin_columns_ - 1,
                                std::size_t(std::max(0., (a - bin_left_) / bin_width_ * bin_columns_)));
            };
            const auto iy = [&](double a) {
                return std::min(bin_rows_ - 1,
                                std::size_t(std::max(0., (a - bin_top_) / bin_height_ * bin_rows_)));
            };
            const auto x0 = ix(std::nextafter(ax, -INFINITY)), x1 = ix(std::nextafter(bx, INFINITY)),
                       y0 = iy(std::nextafter(ay, -INFINITY)), y1 = iy(std::nextafter(by, INFINITY));
            const auto extra = (x1 - x0 + 1) * (y1 - y0 + 1);
            if (links + extra > 4'000'000) {
                bins_.clear();
                break;
            }
            links += extra;
            for (auto yy = y0; yy <= y1; ++yy)
                for (auto xx = x0; xx <= x1; ++xx)
                    bins_[yy * bin_columns_ + xx].push_back(y * (g.columns - 1) + x);
        }
    if (!width) {
        certificate_.status = "injective_coordinate_patch";
        return;
    }
    const std::array<P, 4> source{
        {{-.5L, -.5L}, {width - .5L, -.5L}, {width - .5L, height - .5L}, {-.5L, height - .5L}}};
    bool enclosed = true;
    for (auto corner : source)
        enclosed = enclosed && winding(boundary, corner) == 1;
    for (std::size_t a = 0; a < boundary.size() && enclosed; ++a)
        for (unsigned b = 0; b < 4; ++b)
            enclosed = enclosed && disjoint(boundary[a], boundary[(a + 1) % boundary.size()], source[b],
                                            source[(b + 1) % 4]);
    certificate_.complete_source = enclosed;
    certificate_.status =
        enclosed ? "injective_complete_source_mesh" : "injective_mesh_source_coverage_unproved";
}
std::optional<Point2d> InverseMesh::source_point(Point2d p) const {
    if (!std::isfinite(p.x) || !std::isfinite(p.y))
        throw std::invalid_argument("Nonfinite mesh query");
    const auto &g = domain_;
    if (!certificate_.injective || p.x < g.left || p.x > g.right || p.y < g.top || p.y > g.bottom)
        return {};
    const auto u = (p.x - g.left) / (g.right - g.left) * (g.columns - 1),
               v = (p.y - g.top) / (g.bottom - g.top) * (g.rows - 1);
    const auto x = std::min(std::size_t(u), g.columns - 2), y = std::min(std::size_t(v), g.rows - 2);
    const auto q = cell(g, vertices_, x, y).value(u - x, v - y);
    return Point2d{double(q.x), double(q.y)};
}
std::optional<Point2d> InverseMesh::reference_point(Point2d p, std::size_t iterations) const {
    return inverse_query(p, iterations).point;
}
MeshInverseQuery InverseMesh::inverse_query(Point2d p, std::size_t iterations) const {
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || !iterations || iterations > 256)
        throw std::invalid_argument("Invalid inverse mesh query/budget");
    if (!certificate_.injective)
        return {{}, false, "uncertified_mesh"};
    MeshInverseQuery query{{}, false, "outside_mesh"};
    const auto &g = domain_;
    std::vector<std::size_t> fallback;
    std::span<const std::size_t> candidates;
    if (!bins_.empty()) {
        if (p.x < bin_left_ - 1e-9 || p.y < bin_top_ - 1e-9 || p.x > bin_left_ + bin_width_ + 1e-9 ||
            p.y > bin_top_ + bin_height_ + 1e-9)
            return query;
        const auto x = std::min(bin_columns_ - 1,
                                std::size_t(std::max(0., (p.x - bin_left_) / bin_width_ * bin_columns_))),
                   y = std::min(bin_rows_ - 1,
                                std::size_t(std::max(0., (p.y - bin_top_) / bin_height_ * bin_rows_)));
        candidates = bins_[y * bin_columns_ + x];
    } else {
        fallback.resize((g.rows - 1) * (g.columns - 1));
        for (std::size_t i = 0; i < fallback.size(); ++i)
            fallback[i] = i;
        candidates = fallback;
    }
    for (const auto id : candidates) {
        const auto y = id / (g.columns - 1), x = id % (g.columns - 1);
        const auto q = cell(g, vertices_, x, y);
        const auto corners = std::array{q.value(0, 0), q.value(1, 0), q.value(0, 1), q.value(1, 1)};
        long double lo_x = corners[0].x, hi_x = lo_x, lo_y = corners[0].y, hi_y = lo_y;
        for (auto a : corners) {
            lo_x = std::min(lo_x, a.x);
            hi_x = std::max(hi_x, a.x);
            lo_y = std::min(lo_y, a.y);
            hi_y = std::max(hi_y, a.y);
        }
        if (p.x < lo_x - 1e-9L || p.x > hi_x + 1e-9L || p.y < lo_y - 1e-9L || p.y > hi_y + 1e-9L)
            continue;
        // Convex quadrilateral membership before Newton. Shared cell edges
        // are admitted by both cells; the global degree certificate makes the
        // two exact solutions the same reference coordinate.
        const std::array<P, 4> quad{corners[0], corners[1], corners[3], corners[2]};
        bool inside = true;
        for (unsigned k = 0; k < 4; ++k) {
            const auto edge = quad[(k + 1) % 4] - quad[k];
            inside = inside && cross(edge, wide(p) - quad[k]) >= -1e-9L * (std::hypot(edge.x, edge.y) + 1);
        }
        if (!inside)
            continue;
        query.inside = true;
        query.status = "inverse_iteration_budget";
        long double u = .5L, v = .5L;
        for (std::size_t i = 0; i < iterations; ++i) {
            const auto residual = q.value(u, v) - wide(p), a = q.du(v), b = q.dv(u);
            const auto det = cross(a, b);
            if (det <= guard(a, b))
                break;
            const auto du = cross(residual, b) / det, dv = cross(a, residual) / det;
            // Newton is a numerical solver, NOT the injectivity proof.
            u -= du;
            v -= dv;
            if (!std::isfinite(u) || !std::isfinite(v) || std::abs(u) > 4 || std::abs(v) > 4)
                break;
            const auto r = q.value(u, v) - wide(p);
            if (u >= -1e-12L && u <= 1 + 1e-12L && v >= -1e-12L && v <= 1 + 1e-12L &&
                std::hypot(r.x, r.y) < 1e-9L) {
                // Roundoff at exact shared/boundary vertices is bounded in
                // native coordinates below; do not extrapolate a cell.
                const auto cu = std::clamp(u, 0.L, 1.L), cv = std::clamp(v, 0.L, 1.L);
                const Point2d result{g.left + double(x + cu) / (g.columns - 1) * (g.right - g.left),
                                     g.top + double(y + cv) / (g.rows - 1) * (g.bottom - g.top)};
                const auto check = source_point(result);
                if (check && std::hypot(check->x - p.x, check->y - p.y) <= 1e-7)
                    return {result, true, "inverse_position_measured", id};
            }
        }
    }
    return query;
}
ForwardSourceMesh::ForwardSourceMesh(std::size_t width, std::size_t height, std::size_t columns,
                                     std::size_t rows, std::span<const Point2d> points)
    : width_(width), height_(height),
      mesh_({-.5, -.5, double(width) - .5, double(height) - .5, columns, rows}, points) {
    if (!width || !height || width > 32'000'000 / height)
        throw std::invalid_argument("Invalid source mesh dimensions");
    if (!mesh_.certificate().injective)
        return;
    const auto add_plane = [&](Point2d n) {
        long double upper = -std::numeric_limits<long double>::infinity();
        for (auto p : points) {
            const long double a = static_cast<long double>(n.x) * p.x,
                              b = static_cast<long double>(n.y) * p.y;
            const auto error =
                128 * std::numeric_limits<long double>::epsilon() * (std::abs(a) + std::abs(b) + 1);
            upper = std::max(upper, a + b + error);
        }
        planes_.push_back({n, std::nextafter(double(upper), INFINITY)});
    };
    for (auto n : {Point2d{1, 0}, Point2d{-1, 0}, Point2d{0, 1}, Point2d{0, -1}})
        add_plane(n);
    std::vector<Point2d> boundary;
    for (std::size_t x = 0; x < columns; ++x)
        boundary.push_back(points[x]);
    for (std::size_t y = 1; y < rows; ++y)
        boundary.push_back(points[y * columns + columns - 1]);
    for (std::size_t x = columns - 1; x-- > 0;)
        boundary.push_back(points[(rows - 1) * columns + x]);
    for (std::size_t y = rows - 1; --y > 0;)
        boundary.push_back(points[y * columns]);
    const auto budget = std::min<std::size_t>(512, std::max<std::size_t>(1, 8'000'000 / points.size()));
    const auto stride = (boundary.size() + budget - 1) / budget;
    for (std::size_t i = 0; i < boundary.size(); i += stride) {
        const auto a = boundary[i], b = boundary[(i + 1) % boundary.size()];
        const auto length = std::hypot(b.x - a.x, b.y - a.y);
        if (length > 0)
            add_plane({(b.y - a.y) / length, (a.x - b.x) / length});
    }
}
bool ForwardSourceMesh::contains_reference_segment(Point2d a, Point2d b) const {
    const auto first = query_reference(a), second = query_reference(b);
    if (!first.point || !second.point || first.cell != second.cell)
        return false;
    const auto &g = domain();
    const auto x = first.cell % (g.columns - 1), y = first.cell / (g.columns - 1);
    const auto p = vertices();
    const std::array<Point2d, 4> quad{p[y * g.columns + x], p[y * g.columns + x + 1],
                                      p[(y + 1) * g.columns + x + 1], p[(y + 1) * g.columns + x]};
    for (unsigned k = 0; k < 4; ++k)
        for (auto query : {a, b}) {
            const auto edge = wide(quad[(k + 1) % 4]) - wide(quad[k]), r = wide(query) - wide(quad[k]);
            if (!(cross(edge, r) > guard(edge, r)))
                return false;
        }
    return true;
}
std::optional<Point2d> source_mesh_original_coordinate(const ForwardSourceMesh &mesh, Point2d reference,
                                                       std::size_t iterations) {
    if (!mesh.certificate().injective)
        throw std::invalid_argument("Uncertified source mesh cannot sample originals");
    const auto result = mesh.query_reference(reference, iterations);
    if (result.inside && !result.point)
        throw std::runtime_error("Source mesh inverse exhausted; coverage unknown");
    return result.point;
}
std::optional<Point2d> map_source_mesh_pair(const ForwardSourceMesh &source, const ForwardSourceMesh &target,
                                            Point2d original) {
    const auto r = source.original_to_reference(original);
    return r ? source_mesh_original_coordinate(target, *r) : std::nullopt;
}
bool same_source_mesh(const ForwardSourceMesh &a, const ForwardSourceMesh &b) {
    const auto &x = a.domain();
    const auto &y = b.domain();
    if (a.width() != b.width() || a.height() != b.height() || x.columns != y.columns || x.rows != y.rows ||
        x.left != y.left || x.right != y.right || x.top != y.top || x.bottom != y.bottom ||
        a.vertices().size() != b.vertices().size())
        return false;
    for (std::size_t i = 0; i < a.vertices().size(); ++i)
        if (a.vertices()[i].x != b.vertices()[i].x || a.vertices()[i].y != b.vertices()[i].y)
            return false;
    return a.certificate().injective && b.certificate().injective;
}
} // namespace panorama
