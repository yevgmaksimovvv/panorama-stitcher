#include "panorama/native_coverage_union.hpp"
#include "panorama/native_area_fragments.hpp"
#include "panorama/native_projective_source.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <numeric>
#include <set>
#include <stdexcept>

namespace panorama {
namespace {
struct P {
    long double x, y;
};
P sub(P a, P b) { return {a.x - b.x, a.y - b.y}; }
long double cross(P a, P b) { return a.x * b.y - a.y * b.x; }
bool less(P a, P b) { return a.x < b.x || (a.x == b.x && a.y < b.y); }
bool equal(P a, P b) { return a.x == b.x && a.y == b.y; }
struct Polygon {
    std::array<P, 12> points{};
    std::size_t size = 0;
    void push(P p) {
        if (size == points.size())
            throw std::logic_error("Coverage polygon capacity exceeded");
        points[size++] = p;
    }
};
Polygon clip(const Polygon &in, unsigned axis, long double bound, bool lower) {
    Polygon out;
    if (!in.size)
        return out;
    const auto coordinate = [axis](P p) { return axis ? p.y : p.x; };
    auto previous = in.points[in.size - 1];
    auto a = coordinate(previous) - bound;
    bool inside_a = lower ? a >= 0 : a <= 0;
    for (std::size_t i = 0; i < in.size; ++i) {
        const auto p = in.points[i];
        const auto b = coordinate(p) - bound;
        const bool inside_b = lower ? b >= 0 : b <= 0;
        if (inside_a != inside_b) {
            const auto t = a / (a - b);
            P q{std::lerp(previous.x, p.x, t), std::lerp(previous.y, p.y, t)};
            (axis ? q.y : q.x) = bound;
            out.push(q);
        }
        if (inside_b)
            out.push(p);
        previous = p;
        a = b;
        inside_a = inside_b;
    }
    return out;
}
Polygon clipped(std::array<Point2d, 4> quad, long double x, long double y) {
    Polygon p;
    for (auto q : quad)
        p.push({static_cast<long double>(q.x) - x, static_cast<long double>(q.y) - y});
    return clip(clip(clip(clip(p, 0, -.5L, true), 0, .5L, false), 1, -.5L, true), 1, .5L, false);
}
long double area(const Polygon &p) {
    if (p.size < 3)
        return 0;
    long double sum = 0;
    const auto o = p.points[0];
    for (std::size_t i = 1; i + 1 < p.size; ++i)
        sum += cross(sub(p.points[i], o), sub(p.points[i + 1], o));
    if (sum < -1e-12L)
        throw std::logic_error("Certified coverage polygon lost orientation");
    return std::max(0.L, sum / 2);
}
bool full_box(const std::array<Point2d, 4> &quad, long double x, long double y) {
    std::array<P, 4> p;
    for (unsigned i = 0; i < 4; ++i)
        p[i] = {static_cast<long double>(quad[i].x) - x, static_cast<long double>(quad[i].y) - y};
    for (unsigned i = 0; i < 4; ++i)
        for (auto corner : std::array<P, 4>{{{-.5L, -.5L}, {.5L, -.5L}, {.5L, .5L}, {-.5L, .5L}}}) {
            const auto u = sub(p[(i + 1) % 4], p[i]), v = sub(corner, p[i]);
            const auto guard = 128 * std::numeric_limits<long double>::epsilon() *
                               (std::abs(u.x * v.y) + std::abs(u.y * v.x) + 1);
            if (cross(u, v) <= guard)
                return false;
        }
    return true;
}
void canonical(Polygon &p) {
    Polygon q;
    for (std::size_t i = 0; i < p.size; ++i)
        if (!q.size || !equal(p.points[i], q.points[q.size - 1]))
            q.push(p.points[i]);
    if (q.size > 1 && equal(q.points[0], q.points[q.size - 1]))
        --q.size;
    p = q;
    if (p.size) {
        const auto first =
            std::size_t(std::min_element(p.points.begin(), p.points.begin() + std::ptrdiff_t(p.size), less) -
                        p.points.begin());
        std::rotate(p.points.begin(), p.points.begin() + std::ptrdiff_t(first),
                    p.points.begin() + std::ptrdiff_t(p.size));
    }
}
bool polygon_less(const Polygon &a, const Polygon &b) {
    for (std::size_t i = 0; i < std::min(a.size, b.size); ++i) {
        if (less(a.points[i], b.points[i]))
            return true;
        if (less(b.points[i], a.points[i]))
            return false;
    }
    return a.size < b.size;
}
bool polygon_equal(const Polygon &a, const Polygon &b) {
    if (a.size != b.size)
        return false;
    for (std::size_t i = 0; i < a.size; ++i)
        if (!equal(a.points[i], b.points[i]))
            return false;
    return true;
}
struct Segment {
    P a, b;
    std::size_t polygon;
};
struct SliceInterval {
    long double lower, upper;
    std::size_t polygon;
};
template <class Visitor>
void sweep_polygons(const std::vector<Polygon> &polygons, std::size_t &pairs, std::size_t maximum_pairs,
                    Visitor &&visitor) {
    std::vector<long double> events;
    std::vector<Segment> segments;
    for (std::size_t i = 0; i < polygons.size(); ++i) {
        const auto &p = polygons[i];
        for (std::size_t j = 0; j < p.size; ++j) {
            auto a = p.points[j], b = p.points[(j + 1) % p.size];
            events.push_back(a.x);
            if (a.x == b.x)
                continue;
            if (a.x > b.x)
                std::swap(a, b);
            segments.push_back({a, b, i});
        }
    }
    for (std::size_t i = 0; i < segments.size(); ++i)
        for (std::size_t j = i + 1; j < segments.size(); ++j) {
            const auto &a = segments[i], &b = segments[j];
            if (a.polygon == b.polygon)
                continue;
            if (++pairs > maximum_pairs)
                throw std::length_error("Native coverage segment-pair work budget exhausted");
            if (std::max(a.a.x, b.a.x) > std::min(a.b.x, b.b.x) ||
                std::max(std::min(a.a.y, a.b.y), std::min(b.a.y, b.b.y)) >
                    std::min(std::max(a.a.y, a.b.y), std::max(b.a.y, b.b.y)))
                continue;
            const auto u = sub(a.b, a.a), v = sub(b.b, b.a), e = sub(b.a, a.a);
            const auto denominator = cross(u, v);
            if (!denominator)
                continue;
            const auto t = cross(e, v) / denominator, s = cross(e, u) / denominator;
            if (t > 0 && t < 1 && s > 0 && s < 1)
                events.push_back(std::lerp(a.a.x, a.b.x, t));
        }
    std::sort(events.begin(), events.end());
    events.erase(std::unique(events.begin(), events.end()), events.end());
    std::vector<SliceInterval> intervals;
    for (std::size_t slab = 1; slab < events.size(); ++slab) {
        const auto left = events[slab - 1], right = events[slab];
        if (right <= left)
            continue;
        // Evaluate the TWO limits of the same open slab. Choosing segments
        // that span the ENTIRE slab excludes polygons that only touch an end.
        // Trapezoid integration also retains triangles narrower than one
        // representable global midpoint coordinate.
        for (const auto x : {left, right}) {
            intervals.clear();
            for (std::size_t polygon = 0; polygon < polygons.size(); ++polygon) {
                long double low = INFINITY, high = -INFINITY;
                for (const auto &e : segments)
                    if (e.polygon == polygon && e.a.x <= left && e.b.x >= right) {
                        const auto y = std::lerp(e.a.y, e.b.y, (x - e.a.x) / (e.b.x - e.a.x));
                        low = std::min(low, y);
                        high = std::max(high, y);
                    }
                if (high > low)
                    intervals.push_back({low, high, polygon});
            }
            visitor((right - left) / 2, intervals);
        }
    }
}
long double union_area(std::vector<Polygon> polygons, NativeCoverageUnion &result,
                       const NativeCoverageBudget &budget) {
    for (auto &p : polygons)
        canonical(p);
    std::sort(polygons.begin(), polygons.end(), polygon_less);
    polygons.erase(std::unique(polygons.begin(), polygons.end(), polygon_equal), polygons.end());
    if (polygons.empty())
        return 0;
    if (polygons.size() == 1)
        return area(polygons[0]);
    long double total = 0;
    sweep_polygons(polygons, result.segment_pairs, budget.maximum_segment_pairs,
                   [&](long double width, auto &intervals) {
                       std::sort(intervals.begin(), intervals.end(), [](const auto &a, const auto &b) {
                           return a.lower < b.lower || (a.lower == b.lower && a.upper < b.upper);
                       });
                       long double length = 0;
                       if (!intervals.empty()) {
                           auto low = intervals[0].lower, high = intervals[0].upper;
                           for (std::size_t i = 1; i < intervals.size(); ++i) {
                               if (intervals[i].lower <= high)
                                   high = std::max(high, intervals[i].upper);
                               else {
                                   length += high - low;
                                   low = intervals[i].lower;
                                   high = intervals[i].upper;
                               }
                           }
                           length += high - low;
                       }
                       total += width * length;
                   });
    if (total < -1e-12L || total > 1 + 1e-10L)
        throw std::logic_error("Native union coverage left the unit output box");
    return std::clamp(total, 0.L, 1.L);
}
} // namespace

std::optional<NativeSharedAreaWitness> native_shared_area_witness(
        std::span<const std::reference_wrapper<const ForwardSourceMesh>> meshes,
        const NativeAreaRegion &region,std::size_t &remaining_work) {
    if (meshes.empty() || meshes.size()>15 || !region.width || !region.height ||
        region.width>2 || region.height>2 || !std::isfinite(region.x) || !std::isfinite(region.y))
        throw std::invalid_argument("Invalid local shared-area query");
    constexpr std::size_t maximum_pieces=2*NativeCoverageBudget{}.maximum_polygons_per_pixel;
    using Piece=std::vector<P>;
    constexpr long double min_x=-.5L,min_y=-.5L;
    const long double max_x=region.width-.5L,max_y=region.height-.5L;
    std::vector<Piece> candidates{{{min_x,min_y},{max_x,min_y},{max_x,max_y},{min_x,max_y}}};
    const auto area=[](const Piece &points) {
        long double total=0;
        for (std::size_t i=1;i+1<points.size();++i)
            total+=cross(sub(points[i],points[0]),sub(points[i+1],points[0]));
        return total/2;
    };
    const auto clip_side=[](const Piece &input,P a,P b) {
        Piece output;
        if (input.empty())
            return output;
        const auto edge=sub(b,a);
        auto old=input.back();
        auto distance=cross(edge,sub(old,a));
        for (const auto p:input) {
            const auto next=cross(edge,sub(p,a));
            if ((distance>=0)!=(next>=0)) {
                const auto fraction=distance/(distance-next);
                output.push_back({std::lerp(old.x,p.x,fraction),std::lerp(old.y,p.y,fraction)});
            }
            if (next>=0)
                output.push_back(p);
            old=p;
            distance=next;
        }
        return output;
    };
    const auto local=[&](Point2d point) {
        return P{static_cast<long double>(point.x)-region.x,static_cast<long double>(point.y)-region.y};
    };
    for (const auto &entry:meshes) {
        const auto &mesh=entry.get();
        if (!mesh.certificate().injective)
            throw std::invalid_argument("Shared-area query needs a certified mesh");
        const auto grid=mesh.domain();
        const auto vertex=mesh.vertices();
        std::vector<Piece> next;
        for (std::size_t y=0;y+1<grid.rows;++y) {
            for (std::size_t x=0;x+1<grid.columns;++x) {
                if (!remaining_work)
                    return {};
                --remaining_work;
                const auto p=y*grid.columns+x;
                const std::array q{local(vertex[p]),local(vertex[p+1]),
                                   local(vertex[p+grid.columns+1]),local(vertex[p+grid.columns])};
                const auto xx=std::ranges::minmax(q,{},&P::x), yy=std::ranges::minmax(q,{},&P::y);
                if (xx.max.x<=min_x || xx.min.x>=max_x || yy.max.y<=min_y || yy.min.y>=max_y)
                    continue;
                for (const auto &candidate:candidates) {
                    if (!remaining_work)
                        return {};
                    --remaining_work;
                    auto piece=candidate;
                    for (std::size_t side=0;side<q.size() && !piece.empty();++side)
                        piece=clip_side(piece,q[side],q[(side+1)%q.size()]);
                    if (area(piece)>0) {
                        if (next.size()>=maximum_pieces)
                            return {};
                        next.push_back(std::move(piece));
                    }
                }
            }
        }
        if (next.empty())
            return {};
        candidates=std::move(next);
    }
    const auto &piece=*std::ranges::max_element(candidates,{},area);
    P centre{};
    for (const auto p:piece) {
        centre.x+=p.x;
        centre.y+=p.y;
    }
    const auto world=Point2d{double(region.x+centre.x/piece.size()),double(region.y+centre.y/piece.size())};
    return NativeSharedAreaWitness{world,double(area(piece))};
}

NativeCoverageUnion rasterize_native_coverage_union(std::span<const ForwardSourceMesh> meshes,
                                                    const NativeAreaRegion &r,
                                                    const NativeCoverageBudget &budget) {
    if (meshes.empty() || meshes.size() > 15 || !r.width || !r.height || !budget.maximum_pixels ||
        budget.maximum_pixels > 32'000'000 || r.width > budget.maximum_pixels / r.height ||
        !budget.maximum_mesh_cells || budget.maximum_mesh_cells > 1'000'000 || !budget.maximum_box_queries ||
        !budget.maximum_links || !budget.maximum_polygons_per_pixel ||
        budget.maximum_polygons_per_pixel > 1024 || !budget.maximum_segment_pairs || !std::isfinite(r.x) ||
        !std::isfinite(r.y) || std::max(std::abs(r.x), std::abs(r.y)) > 1e9 || r.x + r.width > 1e9 ||
        r.y + r.height > 1e9)
        throw std::invalid_argument("Invalid native coverage geometry, region or work budget");
    NativeCoverageUnion out;
    out.region = r;
    const auto count = r.width * r.height;
    out.coverage.resize(count);
    const auto missing = std::numeric_limits<std::uint32_t>::max();
    std::vector<std::uint32_t> slots(count, missing);
    std::vector<std::vector<std::uint32_t>> buckets;
    std::vector<std::array<Point2d, 4>> cells;
    for (const auto &mesh : meshes) {
        if (!mesh.certificate().injective)
            throw std::invalid_argument("Native coverage requires a certified source mesh");
        const auto &d = mesh.domain();
        const auto vertices = mesh.vertices();
        if ((d.columns - 1) * (d.rows - 1) > budget.maximum_mesh_cells - cells.size())
            throw std::length_error("Native coverage mesh-cell work budget exhausted");
        for (std::size_t y = 0; y + 1 < d.rows; ++y)
            for (std::size_t x = 0; x + 1 < d.columns; ++x) {
                const auto id = std::uint32_t(cells.size());
                cells.push_back({vertices[y * d.columns + x], vertices[y * d.columns + x + 1],
                                 vertices[(y + 1) * d.columns + x + 1], vertices[(y + 1) * d.columns + x]});
                const auto &q = cells.back();
                double minx = q[0].x, maxx = minx, miny = q[0].y, maxy = miny;
                for (auto p : q) {
                    minx = std::min(minx, p.x);
                    maxx = std::max(maxx, p.x);
                    miny = std::min(miny, p.y);
                    maxy = std::max(maxy, p.y);
                }
                // Conservative QUERY box only: x+.5 can round across an integer
                // even when a genuine sub-ulp corner sliver crosses that pixel.
                // Exact polygon clipping below still decides acquired coverage.
                const auto ax = std::size_t(std::clamp(std::floor(minx - r.x + .5) - 1, 0., double(r.width))),
                           bx = std::size_t(std::clamp(std::ceil(maxx - r.x + .5) + 1, 0., double(r.width))),
                           ay =
                               std::size_t(std::clamp(std::floor(miny - r.y + .5) - 1, 0., double(r.height))),
                           by = std::size_t(std::clamp(std::ceil(maxy - r.y + .5) + 1, 0., double(r.height)));
                for (std::size_t yy = ay; yy < by; ++yy)
                    for (std::size_t xx = ax; xx < bx; ++xx) {
                        if (++out.box_queries > budget.maximum_box_queries)
                            throw std::length_error("Native coverage box-query work budget exhausted");
                        const auto pixel = yy * r.width + xx;
                        if (out.coverage[pixel] == 1)
                            continue;
                        const long double px = static_cast<long double>(r.x) + xx,
                                          py = static_cast<long double>(r.y) + yy;
                        if (full_box(q, px, py)) {
                            out.coverage[pixel] = 1;
                            if (slots[pixel] != missing)
                                buckets[slots[pixel]].clear();
                            continue;
                        }
                        if (area(clipped(q, px, py)) <= 0)
                            continue;
                        if (slots[pixel] == missing) {
                            slots[pixel] = std::uint32_t(buckets.size());
                            buckets.emplace_back();
                        }
                        auto &bucket = buckets[slots[pixel]];
                        if (bucket.size() >= budget.maximum_polygons_per_pixel ||
                            ++out.links > budget.maximum_links)
                            throw std::length_error("Native coverage polygon-link work budget exhausted");
                        bucket.push_back(id);
                    }
            }
    }
    long double sum = 0;
    std::vector<Polygon> polygons;
    for (std::size_t p = 0; p < count; ++p) {
        if (out.coverage[p] != 1 && slots[p] != missing) {
            const auto &bucket = buckets[slots[p]];
            polygons.clear();
            for (auto id : bucket)
                polygons.push_back(clipped(cells[id], static_cast<long double>(r.x) + p % r.width,
                                           static_cast<long double>(r.y) + p / r.width));
            out.maximum_polygons = std::max(out.maximum_polygons, polygons.size());
            out.coverage[p] = double(union_area(polygons, out, budget));
        }
        sum += out.coverage[p];
        out.covered_pixels += out.coverage[p] > 0;
        out.fractional_pixels += out.coverage[p] > 0 && out.coverage[p] < 1;
    }
    out.acquired_union_area = double(sum);
    return out;
}
std::vector<NativeAreaFragment>
collect_native_area_fragments(const RgbImage &image, const ForwardSourceMesh &mesh, const NativeAreaRegion &r,
                              std::span<const std::uint8_t> selected, std::size_t source,
                              const NativeAreaBudget &budget, std::size_t maximum_fragments) {
    const auto native_area = checked_area(image.width, image.height);
    if (!native_area || native_area > 32'000'000 || image.pixels.size() != 3 * native_area ||
        image.width != mesh.width() || image.height != mesh.height() || !mesh.certificate().injective ||
        !r.width || !r.height || !budget.maximum_pixels || budget.maximum_pixels > 32'000'000 ||
        r.width > budget.maximum_pixels / r.height || selected.size() != r.width * r.height || source >= 15 ||
        !maximum_fragments || maximum_fragments > 2'000'000 || !budget.maximum_pieces ||
        !budget.maximum_contributions || !std::isfinite(r.x) || !std::isfinite(r.y) ||
        std::max(std::abs(r.x), std::abs(r.y)) > 1e9 || r.x + r.width > 1e9 || r.y + r.height > 1e9)
        throw std::invalid_argument("Invalid native fragment capture context or work budget");
    std::vector<std::uint32_t> prefix((r.width + 1) * (r.height + 1));
    for (std::size_t y = 0; y < r.height; ++y)
        for (std::size_t x = 0; x < r.width; ++x) {
            const auto v = selected[y * r.width + x];
            if (v > 1)
                throw std::invalid_argument("Invalid native fragment selection mask");
            prefix[(y + 1) * (r.width + 1) + x + 1] = v + prefix[(y + 1) * (r.width + 1) + x] +
                                                      prefix[y * (r.width + 1) + x + 1] -
                                                      prefix[y * (r.width + 1) + x];
        }
    std::vector<NativeAreaFragment> out;
    if (!prefix.back())
        return out;
    const auto bounds = [&](const auto &q) {
        double lx = q[0].x, rx = lx, ty = q[0].y, by = ty;
        for (auto p : q) {
            lx = std::min(lx, p.x);
            rx = std::max(rx, p.x);
            ty = std::min(ty, p.y);
            by = std::max(by, p.y);
        }
        return std::array<std::size_t, 4>{
            std::size_t(std::clamp(std::floor(lx - r.x + .5) - 1, 0., double(r.width))),
            std::size_t(std::clamp(std::floor(ty - r.y + .5) - 1, 0., double(r.height))),
            std::size_t(std::clamp(std::ceil(rx - r.x + .5) + 1, 0., double(r.width))),
            std::size_t(std::clamp(std::ceil(by - r.y + .5) + 1, 0., double(r.height)))};
    };
    const auto relevant = [&](const auto &b) {
        return prefix[b[3] * (r.width + 1) + b[2]] + prefix[b[1] * (r.width + 1) + b[0]] -
               prefix[b[3] * (r.width + 1) + b[0]] - prefix[b[1] * (r.width + 1) + b[2]];
    };
    std::array<double, 256> lookup{};
    for (unsigned i = 0; i < 256; ++i)
        lookup[i] = srgb_to_linear(i / 255.);
    const auto &d = mesh.domain();
    const auto vertices = mesh.vertices();
    const double sx = (d.right - d.left) / (d.columns - 1), sy = (d.bottom - d.top) / (d.rows - 1);
    std::size_t pieces = 0, queries = 0;
    for (std::size_t cy = 0; cy + 1 < d.rows; ++cy)
        for (std::size_t cx = 0; cx + 1 < d.columns; ++cx) {
            const std::array<Point2d, 4> cell{
                vertices[cy * d.columns + cx], vertices[cy * d.columns + cx + 1],
                vertices[(cy + 1) * d.columns + cx + 1], vertices[(cy + 1) * d.columns + cx]};
            if (!relevant(bounds(cell)))
                continue;
            const auto left = d.left + cx * sx,
                       right = cx + 2 == d.columns ? d.right : d.left + (cx + 1) * sx, top = d.top + cy * sy,
                       bottom = cy + 2 == d.rows ? d.bottom : d.top + (cy + 1) * sy;
            const auto value = [&](double x, double y) {
                const auto u = std::clamp((x - left) / sx, 0., 1.), v = std::clamp((y - top) / sy, 0., 1.);
                return Point2d{
                    std::lerp(std::lerp(cell[0].x, cell[1].x, u), std::lerp(cell[3].x, cell[2].x, u), v),
                    std::lerp(std::lerp(cell[0].y, cell[1].y, u), std::lerp(cell[3].y, cell[2].y, u), v)};
            };
            const auto x0 = std::size_t(std::max(0., std::floor(left + .5))),
                       y0 = std::size_t(std::max(0., std::floor(top + .5))),
                       x1 = std::min(image.width, std::size_t(std::ceil(right + .5))),
                       y1 = std::min(image.height, std::size_t(std::ceil(bottom + .5)));
            for (std::size_t y = y0; y < y1; ++y)
                for (std::size_t x = x0; x < x1; ++x) {
                    if (++pieces > budget.maximum_pieces)
                        throw std::length_error("Native fragment source-piece work budget exhausted");
                    const auto l = std::max(left, double(x) - .5), rr = std::min(right, double(x) + .5),
                               t = std::max(top, double(y) - .5), b = std::min(bottom, double(y) + .5);
                    if (rr <= l || b <= t)
                        continue;
                    const std::array<Point2d, 4> q{value(l, t), value(rr, t), value(rr, b), value(l, b)};
                    const auto box = bounds(q);
                    if (!relevant(box))
                        continue;
                    for (std::size_t yy = box[1]; yy < box[3]; ++yy)
                        for (std::size_t xx = box[0]; xx < box[2]; ++xx) {
                            if (++queries > budget.maximum_contributions)
                                throw std::length_error("Native fragment output-query work budget exhausted");
                            const auto p = yy * r.width + xx;
                            if (!selected[p])
                                continue;
                            // Translate the CELL before interpolation. Forming
                            // an absolute world coordinate first can round a
                            // genuine corner sliver away at a large origin.
                            const long double px = static_cast<long double>(r.x) + xx,
                                              py = static_cast<long double>(r.y) + yy;
                            Polygon polygon;
                            for (const auto native :
                                 std::array<Point2d, 4>{{{l, t}, {rr, t}, {rr, b}, {l, b}}}) {
                                const long double u = std::clamp((native.x - left) / sx, 0., 1.),
                                                  v = std::clamp((native.y - top) / sy, 0., 1.);
                                const auto rx = [&](unsigned i) {
                                    return static_cast<long double>(cell[i].x) - px;
                                };
                                const auto ry = [&](unsigned i) {
                                    return static_cast<long double>(cell[i].y) - py;
                                };
                                polygon.push(
                                    {std::lerp(std::lerp(rx(0), rx(1), u), std::lerp(rx(3), rx(2), u), v),
                                     std::lerp(std::lerp(ry(0), ry(1), u), std::lerp(ry(3), ry(2), u), v)});
                            }
                            polygon =
                                clip(clip(clip(clip(polygon, 0, -.5L, true), 0, .5L, false), 1, -.5L, true),
                                     1, .5L, false);
                            if (area(polygon) <= 0)
                                continue;
                            if (out.size() >= maximum_fragments)
                                throw std::length_error("Native fragment allocation work budget exhausted");
                            NativeAreaFragment fragment;
                            fragment.pixel = p;
                            fragment.source = source;
                            fragment.native_pixel = y * image.width + x;
                            fragment.vertices = polygon.size;
                            for (std::size_t i = 0; i < polygon.size; ++i)
                                fragment.polygon[i] = {double(polygon.points[i].x),
                                                       double(polygon.points[i].y)};
                            for (unsigned c = 0; c < 3; ++c)
                                fragment.raw_linear_rgb[c] =
                                    lookup[image.pixels[3 * fragment.native_pixel + c]];
                            out.push_back(fragment);
                        }
                }
        }
    return out;
}
std::vector<NativeAreaFragment>
collect_native_area_fragments(const RgbImage &image, const NativeProjectiveSource &model,
                              const NativeAreaRegion &r, std::span<const std::uint8_t> selected,
                              std::size_t source, const NativeAreaBudget &budget,
                              std::size_t maximum_fragments) {
    const auto pixels = checked_area(image.width, image.height);
    if (!pixels || pixels > 32'000'000 || image.pixels.size() != 3 * pixels || image.width != model.width() ||
        image.height != model.height() || !r.width || !r.height || !budget.maximum_pixels ||
        budget.maximum_pixels > 32'000'000 || r.width > budget.maximum_pixels / r.height ||
        selected.size() != r.width * r.height || source >= 15 || !budget.maximum_pieces ||
        !budget.maximum_contributions || !maximum_fragments || maximum_fragments > 2'000'000 ||
        !std::isfinite(r.x) || !std::isfinite(r.y) || std::max(std::abs(r.x), std::abs(r.y)) > 1e9 ||
        r.x + r.width > 1e9 || r.y + r.height > 1e9)
        throw std::invalid_argument("Invalid projective fragment capture context or work budget");
    std::vector<std::uint32_t> prefix((r.width + 1) * (r.height + 1));
    for (std::size_t y = 0; y < r.height; ++y)
        for (std::size_t x = 0; x < r.width; ++x) {
            const auto v = selected[y * r.width + x];
            if (v > 1)
                throw std::invalid_argument("Invalid projective fragment mask");
            prefix[(y + 1) * (r.width + 1) + x + 1] = v + prefix[(y + 1) * (r.width + 1) + x] +
                                                      prefix[y * (r.width + 1) + x + 1] -
                                                      prefix[y * (r.width + 1) + x];
        }
    std::vector<NativeAreaFragment> out;
    if (!prefix.back())
        return out;
    const auto bounds = [&](const auto &q) {
        double lx = q[0].x, rx = lx, ty = q[0].y, by = ty;
        for (auto p : q) {
            lx = std::min(lx, p.x);
            rx = std::max(rx, p.x);
            ty = std::min(ty, p.y);
            by = std::max(by, p.y);
        }
        return std::array<std::size_t, 4>{
            std::size_t(std::clamp(std::floor(lx - r.x + .5) - 1, 0., double(r.width))),
            std::size_t(std::clamp(std::floor(ty - r.y + .5) - 1, 0., double(r.height))),
            std::size_t(std::clamp(std::ceil(rx - r.x + .5) + 1, 0., double(r.width))),
            std::size_t(std::clamp(std::ceil(by - r.y + .5) + 1, 0., double(r.height)))};
    };
    const auto relevant = [&](const auto &b) {
        return prefix[b[3] * (r.width + 1) + b[2]] + prefix[b[1] * (r.width + 1) + b[0]] -
               prefix[b[3] * (r.width + 1) + b[0]] - prefix[b[1] * (r.width + 1) + b[2]];
    };
    std::array<double, 256> lookup{};
    for (unsigned i = 0; i < 256; ++i)
        lookup[i] = srgb_to_linear(i / 255.);
    std::size_t pieces = 0, queries = 0;
    for (std::size_t y = 0; y < image.height; ++y) {
        const std::array<Point2d, 4> row_quad{
            *model.original_to_reference({-.5, double(y) - .5}),
            *model.original_to_reference({double(image.width) - .5, double(y) - .5}),
            *model.original_to_reference({double(image.width) - .5, double(y) + .5}),
            *model.original_to_reference({-.5, double(y) + .5})};
        if (!relevant(bounds(row_quad)))
            continue;
        for (std::size_t x = 0; x < image.width; ++x) {
            if (++pieces > budget.maximum_pieces)
                throw std::length_error("Projective native-piece work budget exhausted");
            const auto world = model.native_pixel_relative_quad(x, y, {0, 0});
            const auto box = bounds(world);
            if (!relevant(box))
                continue;
            for (std::size_t yy = box[1]; yy < box[3]; ++yy)
                for (std::size_t xx = box[0]; xx < box[2]; ++xx) {
                    if (++queries > budget.maximum_contributions)
                        throw std::length_error("Projective fragment output-query budget exhausted");
                    const auto p = yy * r.width + xx;
                    if (!selected[p])
                        continue;
                    auto local = model.native_pixel_relative_quad(x, y, {r.x + xx, r.y + yy});
                    if (model.reverses_orientation())
                        std::reverse(local.begin(), local.end());
                    Polygon polygon;
                    for (auto q : local)
                        polygon.push({q.x, q.y});
                    polygon = clip(clip(clip(clip(polygon, 0, -.5L, true), 0, .5L, false), 1, -.5L, true), 1,
                                   .5L, false);
                    if (area(polygon) <= 0)
                        continue;
                    if (out.size() >= maximum_fragments)
                        throw std::length_error("Projective fragment allocation budget exhausted");
                    NativeAreaFragment fragment;
                    fragment.pixel = p;
                    fragment.source = source;
                    fragment.native_pixel = y * image.width + x;
                    fragment.vertices = polygon.size;
                    for (std::size_t i = 0; i < polygon.size; ++i)
                        fragment.polygon[i] = {double(polygon.points[i].x), double(polygon.points[i].y)};
                    for (unsigned c = 0; c < 3; ++c)
                        fragment.raw_linear_rgb[c] = lookup[image.pixels[3 * fragment.native_pixel + c]];
                    out.push_back(fragment);
                }
        }
    }
    return out;
}
NativeFragmentFusion integrate_native_area_fragments(std::span<const NativeAreaFragment> fragments,
                                                     std::span<const radiometry::ColourMap> maps,
                                                     std::span<const std::size_t> priority,
                                                     const NativeFragmentFusionBudget &budget) {
    if (maps.empty() || maps.size() > 15 || priority.size() != maps.size() || !budget.maximum_fragments ||
        budget.maximum_fragments > 4096 || fragments.size() > budget.maximum_fragments ||
        !budget.maximum_segment_pairs || !budget.maximum_vertical_segments)
        throw std::invalid_argument("Invalid native fragment fusion context or work budget");
    std::array<std::size_t, 15> rank;
    rank.fill(15);
    for (std::size_t i = 0; i < priority.size(); ++i) {
        if (priority[i] >= maps.size() || rank[priority[i]] != 15)
            throw std::invalid_argument("Invalid native fragment source priority");
        rank[priority[i]] = i;
    }
    for (const auto &map : maps)
        for (unsigned c = 0; c < 3; ++c)
            if (!std::isfinite(map.gain[c]) || map.gain[c] <= 0 || !std::isfinite(map.bias[c]))
                throw std::invalid_argument("Invalid native fragment colour map");
    NativeFragmentFusion out;
    out.fragment_count = fragments.size();
    if (fragments.empty())
        return out;
    std::vector<Polygon> polygons;
    for (const auto &f : fragments) {
        if (f.source >= maps.size() || f.pixel != fragments[0].pixel || f.vertices < 3 || f.vertices > 12)
            throw std::invalid_argument("Invalid native fragment source, pixel or polygon");
        Polygon p;
        for (std::size_t i = 0; i < f.vertices; ++i) {
            const auto q = f.polygon[i];
            if (!std::isfinite(q.x) || !std::isfinite(q.y) || std::abs(q.x) > .5 + 1e-12 ||
                std::abs(q.y) > .5 + 1e-12)
                throw std::invalid_argument("Native fragment leaves its output pixel box");
            p.push({q.x, q.y});
        }
        for (auto v : f.raw_linear_rgb)
            if (!std::isfinite(v) || v < 0 || v > 1)
                throw std::invalid_argument("Invalid native fragment radiance");
        canonical(p);
        if (area(p) <= 0)
            throw std::invalid_argument("Degenerate native fragment polygon");
        const auto mass = area(p);
        out.available_source_mass[f.source] += double(mass);
        for (unsigned c = 0; c < 3; ++c)
            out.available_raw_integrals[f.source][c] += double(mass * f.raw_linear_rgb[c]);
        for (std::size_t i = 0; i < p.size; ++i)
            if (cross(sub(p.points[(i + 1) % p.size], p.points[i]),
                      sub(p.points[(i + 2) % p.size], p.points[(i + 1) % p.size])) < -1e-12L)
                throw std::invalid_argument("Nonconvex native fragment polygon");
        polygons.push_back(p);
    }
    std::array<long double, 15> preferred_mass{}, uniform_mass{};
    std::array<std::array<long double, 3>, 15> preferred_raw{}, uniform_raw{};
    long double coverage = 0, duplicate_area = 0;
    struct YEvent {
        long double y;
        std::size_t polygon;
        bool enter;
    };
    std::vector<YEvent> events;
    sweep_polygons(
        polygons, out.segment_pairs, budget.maximum_segment_pairs,
        [&](long double width, const auto &intervals) {
            events.clear();
            for (const auto &i : intervals) {
                events.push_back({i.lower, i.polygon, true});
                events.push_back({i.upper, i.polygon, false});
            }
            std::sort(events.begin(), events.end(), [](const auto &a, const auto &b) {
                return a.y < b.y || (a.y == b.y && (a.polygon < b.polygon ||
                                                    (a.polygon == b.polygon && a.enter < b.enter)));
            });
            std::array<std::set<std::pair<std::size_t, std::size_t>>, 15> active;
            for (std::size_t i = 0; i < events.size();) {
                const auto y = events[i].y;
                std::size_t j = i;
                for (; j < events.size() && events[j].y == y; ++j) {
                    const auto &e = events[j];
                    const auto &f = fragments[e.polygon];
                    const auto key = std::pair{f.native_pixel, e.polygon};
                    if (e.enter)
                        active[f.source].insert(key);
                    else
                        active[f.source].erase(key);
                }
                if (j == events.size())
                    break;
                const auto height = events[j].y - y;
                if (height <= 0) {
                    i = j;
                    continue;
                }
                if (++out.vertical_segments > budget.maximum_vertical_segments)
                    throw std::length_error("Native fragment vertical-sweep work budget exhausted");
                std::size_t views = 0, owner = 15;
                for (std::size_t f = 0; f < maps.size(); ++f)
                    if (!active[f].empty()) {
                        ++views;
                        if (owner == 15 || rank[f] < rank[owner])
                            owner = f;
                        if (active[f].size() > 1)
                            duplicate_area += width * height;
                    }
                if (views) {
                    const auto mass = width * height;
                    if (views > 1) {
                        std::array<long double, 3> low{INFINITY, INFINITY, INFINITY},
                            high{-INFINITY, -INFINITY, -INFINITY};
                        for (std::size_t f = 0; f < maps.size(); ++f)
                            if (!active[f].empty()) {
                                const auto piece = active[f].begin()->second;
                                for (unsigned c = 0; c < 3; ++c) {
                                    const auto value = maps[f].gain[c] * fragments[piece].raw_linear_rgb[c] +
                                                       maps[f].bias[c];
                                    low[c] = std::min(low[c], static_cast<long double>(value));
                                    high[c] = std::max(high[c], static_cast<long double>(value));
                                }
                            }
                        long double discrepancy = 0;
                        for (unsigned c = 0; c < 3; ++c)
                            discrepancy = std::max(discrepancy, high[c] - low[c]);
                        out.overlap_area += double(mass);
                        out.overlap_disagreement_integral += double(mass * discrepancy);
                        out.maximum_overlap_disagreement =
                            std::max(out.maximum_overlap_disagreement, double(discrepancy));
                    }
                    coverage += mass;
                    preferred_mass[owner] += mass;
                    const auto primary_piece = active[owner].begin()->second;
                    for (unsigned c = 0; c < 3; ++c)
                        preferred_raw[owner][c] += mass * fragments[primary_piece].raw_linear_rgb[c];
                    for (std::size_t f = 0; f < maps.size(); ++f)
                        if (!active[f].empty()) {
                            const auto share = mass / views;
                            uniform_mass[f] += share;
                            const auto piece = active[f].begin()->second;
                            for (unsigned c = 0; c < 3; ++c)
                                uniform_raw[f][c] += share * fragments[piece].raw_linear_rgb[c];
                        }
                }
                i = j;
            }
        });
    if (coverage < 0 || coverage > 1 + 1e-10L || duplicate_area > 1e-10L)
        throw std::logic_error("Native fragment coverage has overlapping source cells or exceeds its pixel");
    out.coverage = double(std::clamp(coverage, 0.L, 1.L));
    std::array<long double, 3> preferred{}, uniform{};
    for (std::size_t f = 0; f < maps.size(); ++f) {
        out.preferred_source_mass[f] = double(preferred_mass[f]);
        out.uniform_source_mass[f] = double(uniform_mass[f]);
        for (unsigned c = 0; c < 3; ++c) {
            out.preferred_raw_integrals[f][c] = double(preferred_raw[f][c]);
            out.uniform_raw_integrals[f][c] = double(uniform_raw[f][c]);
            preferred[c] += maps[f].gain[c] * preferred_raw[f][c] + maps[f].bias[c] * preferred_mass[f];
            uniform[c] += maps[f].gain[c] * uniform_raw[f][c] + maps[f].bias[c] * uniform_mass[f];
        }
    }
    for (unsigned c = 0; c < 3; ++c) {
        out.preferred_integral[c] = double(preferred[c]);
        out.uniform_integral[c] = double(uniform[c]);
        if (!std::isfinite(out.preferred_integral[c]) || !std::isfinite(out.uniform_integral[c]))
            throw std::overflow_error("Native fragment colour integral exceeded finite output range");
    }
    return out;
}
std::vector<NativeAreaSubcell> subdivide_native_area_pixel(
        std::span<const NativeAreaFragment> fragments,std::span<const radiometry::ColourMap> maps,
        std::span<const std::size_t> priority,double primary_weight,std::size_t scale) {
    if (fragments.empty() || !scale || scale>128 || !std::has_single_bit(scale) || !std::isfinite(primary_weight) ||
        primary_weight<0 || primary_weight>1)
        throw std::invalid_argument("Invalid native subpixel scale or weight");
    std::vector<Polygon> parents;
    for (const auto &f:fragments) {
        Polygon polygon;
        if (f.pixel!=fragments.front().pixel || f.vertices<3 || f.vertices>f.polygon.size())
            throw std::invalid_argument("Invalid parent fragment");
        for (std::size_t i=0;i<f.vertices;++i) {
            if (!std::isfinite(f.polygon[i].x) || !std::isfinite(f.polygon[i].y) ||
                std::abs(f.polygon[i].x)>.5+1e-12 || std::abs(f.polygon[i].y)>.5+1e-12)
                throw std::invalid_argument("Invalid native parent footprint");
            polygon.push({f.polygon[i].x,f.polygon[i].y});
        }
        parents.push_back(polygon);
    }
    std::vector<NativeAreaSubcell> result(scale*scale);
    std::vector<NativeAreaFragment> local;
    local.reserve(fragments.size());
    const auto step=1.L/scale;
    for (std::size_t y=0;y<scale;++y)
        for (std::size_t x=0;x<scale;++x) {
            const auto index=y*scale+x;
            const auto left=x*step-.5L, top=y*step-.5L;
            local.clear();
            for (std::size_t i=0;i<parents.size();++i) {
                auto polygon=clip(clip(clip(clip(parents[i],0,left,true),0,left+step,false),1,top,true),
                                  1,top+step,false);
                if (!(area(polygon)>0))
                    continue;
                auto next=fragments[i];
                next.pixel=index;
                for (std::size_t k=0;k<polygon.size;++k) {
                    const auto p=polygon.points[k];
                    const Point2d q{double((p.x-left)*scale-.5L),double((p.y-top)*scale-.5L)};
                    polygon.points[k]={q.x,q.y};
                }
                canonical(polygon);
                if (!(area(polygon)>0))
                    continue;
                next.vertices=polygon.size;
                for (std::size_t k=0;k<polygon.size;++k)
                    next.polygon[k]={double(polygon.points[k].x),double(polygon.points[k].y)};
                local.push_back(next);
            }
            if (local.empty())
                continue;
            const auto fusion=integrate_native_area_fragments(local,maps,priority);
            auto &sample=result[index];
            sample.coverage=fusion.coverage;
            if (sample.coverage==0)
                continue;
            for (std::size_t c=0;c<3;++c)
                sample.rgb[c]=std::lerp(fusion.uniform_integral[c],fusion.preferred_integral[c],primary_weight)/
                              sample.coverage;
            for (std::size_t f=0;f<maps.size();++f)
                if ((primary_weight>0 && fusion.preferred_source_mass[f]>0) ||
                    (primary_weight<1 && fusion.uniform_source_mass[f]>0))
                    sample.contributors|=std::uint16_t(1U<<f);
        }
    return result;
}
} // namespace panorama
