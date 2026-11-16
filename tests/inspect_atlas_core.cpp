#include "compact_composition_probe.hpp"
#include "core_query_grid.hpp"
#include "json_root_flag.hpp"
#include "native_probe_io.hpp"
#include "native_read_footprint.hpp"
#include "pair_support.hpp"
#include "panorama/adaptive_native_refinement.hpp"
#include "panorama/coupled_deformation.hpp"
#include "panorama/coverage_gap.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include "panorama/geometry.hpp"
#include "panorama/guided_matching.hpp"
#include "panorama/harris.hpp"
#include "panorama/local_deformation.hpp"
#include "panorama/native_image_geometry.hpp"
#include "panorama/series_composition_visualization.hpp"
#include "panorama/series_graph.hpp"
#include "panorama/series_update_guard.hpp"
#include "panorama/subpixel_bridge.hpp"
#include "sha256.hpp"
#include <algorithm>
#include <array>
#include <iomanip>
#include <iostream>
#include <map>
#include <optional>
#include <set>
#include <tuple>

namespace {
using namespace panorama;
using namespace verification::native_io;
using Colour = std::array<float, 3>;
std::optional<Colour> sample(const RgbImage &image, Point2d p,
                             PixelSupport support = PixelSupport::sample_centres) {
    if (!inside_pixel_support(image.width, image.height, p.x, p.y, support))
        return {};
    p.x = std::clamp(p.x, 0., double(image.width - 1));
    p.y = std::clamp(p.y, 0., double(image.height - 1));
    const auto x = std::size_t(p.x), y = std::size_t(p.y);
    const auto u = p.x - x, v = p.y - y;
    Colour out{};
    for (std::size_t c = 0; c < 3; ++c) {
        double value = 0;
        for (std::size_t dy = 0; dy < 2; ++dy)
            for (std::size_t dx = 0; dx < 2; ++dx) {
                const auto i = 3 * (std::min(y + dy, image.height - 1) * image.width +
                                    std::min(x + dx, image.width - 1)) +
                               c;
                const auto code = image.pixels[i] / 255.;
                const auto linear = code <= .04045 ? code / 12.92 : std::pow((code + .055) / 1.055, 2.4);
                value += (dx ? u : 1 - u) * (dy ? v : 1 - v) * linear;
            }
        out[c] = float(value);
    }
    return out;
}
std::uint8_t encode(double x) {
    const auto value = x <= .0031308 ? 12.92 * x : 1.055 * std::pow(x, 1 / 2.4) - .055;
    return std::uint8_t(std::lround(255 * std::clamp(value, 0., 1.)));
}
void cross(RgbImage &image, Point2d p) {
    const auto x = std::llround(p.x), y = std::llround(p.y);
    for (long long dy = -6; dy <= 6; ++dy)
        for (long long dx = -6; dx <= 6; ++dx)
            if ((!dx || !dy) && x + dx >= 0 && y + dy >= 0 && x + dx < static_cast<long long>(image.width) &&
                y + dy < static_cast<long long>(image.height)) {
                const auto i = 3 * (std::size_t(y + dy) * image.width + std::size_t(x + dx));
                image.pixels[i] = 255;
                image.pixels[i + 1] = image.pixels[i + 2] = 0;
            }
}
std::string text_file(const fs::path &path) {
    require(fs::file_size(path) < 1'000'000, "Oversize frozen metadata");
    std::ifstream in(path);
    require(bool(in), "Missing frozen metadata");
    return {std::istreambuf_iterator<char>(in), {}};
}
std::vector<std::optional<LocalDeformation>> read_fields(const fs::path &composition, std::size_t count) {
    std::vector<std::optional<LocalDeformation>> fields(count);
    if (fs::exists(composition / "deformation-frames.csv")) {
        const auto frames = csv(composition / "deformation-frames.csv", 6);
        const auto coefficients = csv(composition / "deformation-coefficients.csv", 6);
        require(frames.size() == count, "Bridge deformation source slots changed");
        for (const auto &r : coefficients)
            require(index(r[0]) < count && index(r[1]) < 128, "Bridge control has an unknown original slot");
        for (std::size_t i = 0; i < count; ++i) {
            require(index(frames[i][0]) == i, "Bridge deformation ordering changed");
            if (index(frames[i][1])) {
                LocalDeformation field;
                field.radius = number(frames[i][2]);
                field.lipschitz_bound = number(frames[i][3]);
                field.displacement_bound = {number(frames[i][4]), number(frames[i][5])};
                for (const auto &r : coefficients)
                    if (index(r[0]) == i) {
                        require(index(r[1]) == field.centres.size(),
                                "Bridge deformation controls changed order");
                        field.centres.push_back({number(r[2]), number(r[3])});
                        field.coefficients.push_back({number(r[4]), number(r[5])});
                    }
                require(field.centres.size() == index(frames[i][1]), "Bridge deformation lost a control");
                (void)local_displacement(field, {.5, .5});
                fields[i] = std::move(field);
            } else
                require(std::none_of(coefficients.begin(), coefficients.end(),
                                     [&](const auto &r) { return index(r[0]) == i; }),
                        "Identity source contains unaccounted deformation coefficients");
        }
    }
    return fields;
}
void inspect_bridges(const fs::path &composition, const fs::path &root, std::span<const RgbImage> images,
                     std::span<const Homography> poses) {
    const auto surface = csv(composition / "surface.csv", 8);
    const auto core = csv(composition / "atlas-constraint-core.csv", 10 + images.size());
    require(surface.size() == 1 && surface[0][0] == "planar",
            "Bridge inspector needs the actual planar chart");
    const auto fields = read_fields(composition, images.size());
    const auto support =
        text_file(composition / "metrics.json").find("\"source_pixel_support\":\"complete_pixels\"") !=
                std::string::npos
            ? PixelSupport::complete_pixels
            : PixelSupport::sample_centres;
    std::vector<Homography> inverse;
    for (const auto &h : poses) {
        const auto value = invert_homography(h);
        require(bool(value), "Singular bridge source pose");
        inverse.push_back(*value);
    }
    std::vector<CoverageGapView> views;
    for (std::size_t i = 0; i < images.size(); ++i)
        views.push_back({inverse[i], images[i].width, images[i].height, fields[i] ? &*fields[i] : nullptr});
    std::ofstream gaps(root / "continuous-coverage-proof.csv");
    gaps << std::setprecision(17)
         << "edge,proved,status,begin,end,intervals,source,min_u,max_u,min_v,max_v,outside_side\n";
    const auto sampler = [&](std::size_t source) -> SubpixelRgbSampler {
        return [&, source](Point2d world) -> std::optional<std::array<float, 3>> {
            auto p = project(inverse[source], world);
            if (!p)
                return std::nullopt;
            if (fields[source]) {
                p = undeform_image_coordinate(&*fields[source], images[source].width, images[source].height,
                                              *p);
                if (!p)
                    throw std::runtime_error("Bridge inverse exhausted; observation remains unverified");
            }
            return sample(images[source], *p, support);
        };
    };
    std::ofstream out(root / "subpixel-core-evidence.csv");
    out << std::setprecision(17)
        << "edge,source,target,px,py,qx,qy,full_edge_observed,shared_subpixel_observed,fraction,queries,"
           "mismatch,excess,passes_unchanged_006";
    for (const auto name : {"ap", "at", "bt", "bq"})
        for (const auto channel : {"r", "g", "b"})
            out << ',' << name << '_' << channel;
    out << ",native_r,native_g,native_b\n";
    std::size_t measured = 0, supported = 0;
    for (std::size_t edge = 0; edge < core.size(); ++edge) {
        const auto &e = core[edge];
        if (index(e[2]) != 1 || index(e[3]) != 1 || index(e[6]) != 1 || index(e[7]) != 1)
            continue;
        const Point2d p{number(surface[0][4]) + number(e[0]), number(surface[0][5]) + number(e[1])};
        const Point2d q{number(surface[0][4]) + number(e[4]), number(surface[0][5]) + number(e[5])};
        const auto gap = prove_coverage_gap(p, q, views);
        if (gap.proved)
            for (std::size_t i = 0; i < gap.sources.size(); ++i) {
                const auto &box = gap.sources[i];
                gaps << edge << ",1," << gap.status << ',' << gap.begin << ',' << gap.end << ','
                     << gap.intervals << ',' << i << ',' << box.min_u << ',' << box.max_u << ',' << box.min_v
                     << ',' << box.max_v << ',' << box.outside_side << '\n';
            }
        else
            gaps << edge << ",0," << gap.status << ",-1,-1," << gap.intervals << ",-1,-1,-1,-1,-1,-1\n";
        for (std::size_t a = 0; a < images.size(); ++a)
            if (index(e[8]) & (1U << a))
                for (std::size_t b = 0; b < images.size(); ++b)
                    if (a != b && (index(e[9]) & (1U << b)) && !(index(e[10 + a]) & (1U << b))) {
                        const auto sa = sampler(a), sb = sampler(b);
                        const bool full = (sa(p) && sa(q)) || (sb(p) && sb(q));
                        const auto bridge = measure_subpixel_bridge(p, q, sa, sb);
                        const bool safe = !full && bridge.observed && bridge.excess <= .06;
                        ++measured;
                        supported += safe;
                        out << edge << ',' << a << ',' << b << ',' << p.x << ',' << p.y << ',' << q.x << ','
                            << q.y << ',' << full << ',' << bridge.observed << ',' << bridge.fraction << ','
                            << bridge.queries << ',' << bridge.mismatch << ',' << bridge.excess << ','
                            << safe;
                        for (const auto &colour : bridge.colours)
                            for (auto c : colour)
                                out << ',' << (bridge.observed ? double(c) : -1.);
                        for (auto c : bridge.native_contrast)
                            out << ',' << c;
                        out << '\n';
                    }
    }
    finish(out);
    finish(gaps);
    // A binary-label contradiction does NOT prove that a measured convex RGB
    // handoff is impossible. Probe it separately; never relabel the refused
    // panorama as safe or apply the candidate to its output here.
    const auto ownership = read_rgb8(composition / "source-slots.png");
    require(ownership.width == index(surface[0][6]) && ownership.height == index(surface[0][7]),
            "Mixture diagnostic lost the frozen source-label canvas");
    const auto rgb = [&](std::size_t source, long long x, long long y) {
        return sampler(source)({number(surface[0][4]) + x, number(surface[0][5]) + y});
    };
    std::vector<std::array<std::size_t, 2>> points;
    for (const auto &e : core)
        for (auto offset : {0U, 4U})
            if (index(e[offset + 2]) == 1 && index(e[offset + 3]) == 1)
                points.push_back({index(e[offset]), index(e[offset + 1])});
    std::sort(points.begin(), points.end());
    points.erase(std::unique(points.begin(), points.end()), points.end());
    std::ofstream mixtures(root / "core-convex-mixtures.csv"),
        mix_edges(root / "core-convex-mixture-edges.csv");
    mixtures << std::setprecision(17)
             << "x,y,source,target,lower_weight,upper_weight,measured_neighbours,feasible,weight,maximum_"
                "excess,r,g,b\n";
    mix_edges << std::setprecision(17)
              << "x,y,source,target,nx,ny,neighbour_source,weight,native_r,native_g,native_b,neighbour_r,"
                 "neighbour_g,neighbour_b,mixture_r,mixture_g,mixture_b,excess\n";
    std::size_t mixed = 0;
    for (auto point : points) {
        const auto x = static_cast<long long>(point[0]), y = static_cast<long long>(point[1]);
        for (std::size_t a = 0; a < images.size(); ++a)
            for (std::size_t b = a + 1; b < images.size(); ++b) {
                const auto av = rgb(a, x, y), bv = rgb(b, x, y);
                if (!av || !bv)
                    continue;
                struct Edge {
                    long long x, y;
                    std::size_t source;
                    Colour colour;
                    std::array<double, 3> native;
                };
                std::vector<Edge> edges;
                double low = 0, high = 1;
                bool known = true;
                for (const auto offset : {std::array<long long, 2>{-1, 0}, {1, 0}, {0, -1}, {0, 1}}) {
                    const auto nx = x + offset[0], ny = y + offset[1];
                    if (nx < 0 || ny < 0 || nx >= static_cast<long long>(ownership.width) ||
                        ny >= static_cast<long long>(ownership.height))
                        continue;
                    const auto code =
                        ownership.pixels[3 * (std::size_t(ny) * ownership.width + std::size_t(nx))];
                    if (!code)
                        continue;
                    const auto source = std::size_t(code - 1);
                    require(source < images.size(), "Unknown mixture neighbour source");
                    const auto observed = rgb(source, nx, ny);
                    require(bool(observed), "Mixture neighbour left its original image");
                    Edge edge{nx, ny, source, *observed, {}};
                    bool full = false;
                    std::vector<std::size_t> contributors{a, b, source};
                    std::sort(contributors.begin(), contributors.end());
                    contributors.erase(std::unique(contributors.begin(), contributors.end()),
                                       contributors.end());
                    for (auto s : contributors) {
                        const auto p = rgb(s, x, y), q = rgb(s, nx, ny);
                        if (!p || !q)
                            continue;
                        full = true;
                        for (std::size_t c = 0; c < 3; ++c)
                            edge.native[c] = std::max(edge.native[c], std::abs(double((*p)[c]) - (*q)[c]));
                    }
                    if (!full) {
                        known = false;
                        continue;
                    }
                    for (std::size_t c = 0; c < 3; ++c) {
                        const double base = (*av)[c], delta = double((*bv)[c]) - base,
                                     bound = edge.native[c] + .06;
                        if (delta == 0) {
                            if (std::abs(base - edge.colour[c]) > bound)
                                known = false;
                            continue;
                        }
                        const auto t1 = (edge.colour[c] - bound - base) / delta,
                                   t2 = (edge.colour[c] + bound - base) / delta;
                        low = std::max(low, std::min(t1, t2));
                        high = std::min(high, std::max(t1, t2));
                    }
                    edges.push_back(edge);
                }
                const bool interval = known && !edges.empty() && low <= high && high > 0 && low < 1;
                const double weight = interval ? (low + high) / 2 : -1;
                Colour colour{};
                double excess = 0;
                if (interval) {
                    for (std::size_t c = 0; c < 3; ++c)
                        colour[c] = float((1 - weight) * (*av)[c] + weight * (*bv)[c]);
                    for (const auto &edge : edges) {
                        double value = 0;
                        for (std::size_t c = 0; c < 3; ++c)
                            value = std::max(value,
                                             std::abs(double(colour[c]) - edge.colour[c]) - edge.native[c]);
                        excess = std::max(excess, value);
                        mix_edges << x << ',' << y << ',' << a << ',' << b << ',' << edge.x << ',' << edge.y
                                  << ',' << edge.source << ',' << weight;
                        for (auto v : edge.native)
                            mix_edges << ',' << v;
                        for (auto v : edge.colour)
                            mix_edges << ',' << v;
                        for (auto v : colour)
                            mix_edges << ',' << v;
                        mix_edges << ',' << value << '\n';
                    }
                }
                const bool feasible = interval && excess <= .06;
                mixtures << x << ',' << y << ',' << a << ',' << b << ',' << low << ',' << high << ','
                         << edges.size() << ',' << feasible << ',' << weight << ','
                         << (interval ? excess : -1);
                for (auto v : colour)
                    mixtures << ',' << v;
                mixtures << '\n';
                mixed += feasible;
            }
    }
    finish(mixtures);
    finish(mix_edges);
    std::cout << "local convex handoffs satisfying ALL measured cardinal neighbours: " << mixed
              << " (diagnostic only, not applied)\n";
    std::cout << "subpixel missing-edge observations: " << supported << " / " << measured
              << " within unchanged edge-excess limit .06; radiance mismatch retained separately\n";
}
double mapped_pair_error(const Homography &forward, const Homography &backward, const RgbImage &a,
                         const RgbImage &b, const LocalDeformation *field_a, const LocalDeformation *field_b,
                         const PointPair &points) {
    const DeformedImageMap source{a.width, a.height, field_a}, target{b.width, b.height, field_b};
    const auto q = map_deformed_pair(forward, source, target, points.left),
               p = map_deformed_pair(backward, target, source, points.right);
    return q && p ? std::max(std::hypot(q->x - points.right.x, q->y - points.right.y),
                             std::hypot(p->x - points.left.x, p->y - points.left.y))
                  : -1.;
}
struct LocalHoldoutAssessment {
    double origin_median = -1, current_median = -1, after_median = -1, origin_p95 = -1, current_p95 = -1,
           after_p95 = -1;
    bool origin_supported = false, current_coordinate_nonregression = false, native_accurate = false,
         supported = false;
};
LocalHoldoutAssessment assess_local_holdout(std::span<const double> origin, std::span<const double> current,
                                            std::span<const double> after) {
    require(origin.size() == current.size() && origin.size() == after.size(), "Local holdout cohorts differ");
    const auto q = [](std::span<const double> values, double fraction) {
        if (values.empty() ||
            std::any_of(values.begin(), values.end(), [](double x) { return !std::isfinite(x) || x < 0; }))
            return -1.;
        std::vector<double> sorted(values.begin(), values.end());
        std::sort(sorted.begin(), sorted.end());
        return sorted[std::size_t(std::ceil(fraction * (sorted.size() - 1)))];
    };
    LocalHoldoutAssessment r;
    r.origin_median = q(origin, .5);
    r.current_median = q(current, .5);
    r.after_median = q(after, .5);
    r.origin_p95 = q(origin, .95);
    r.current_p95 = q(current, .95);
    r.after_p95 = q(after, .95);
    const bool measured = origin.size() >= 8 && r.origin_median >= 0 && r.after_median >= 0;
    // Preserve the original frozen-origin comparison. Current coordinate
    // estimates are reported separately: the CURRENT IMAGE guard is the
    // incremental non-regression gate, not exact equality to noisy landmarks.
    r.origin_supported = measured && r.after_median <= r.origin_median && r.after_p95 <= r.origin_p95;
    r.current_coordinate_nonregression = measured && r.current_median >= 0 &&
                                         r.after_median <= r.current_median && r.after_p95 <= r.current_p95;
    const NativeImageGeometryConfig quality;
    r.native_accurate = measured && r.after_median <= quality.maximum_median_drift &&
                        r.after_p95 <= quality.maximum_p95_drift;
    r.supported = r.origin_supported && r.native_accurate;
    return r;
}
void holdout_policy_controls() {
    std::vector<double> origin(12, .8), current(12, .1), after(12, .2);
    const auto correct = assess_local_holdout(origin, current, after);
    require(correct.origin_supported && correct.native_accurate && correct.supported &&
                !correct.current_coordinate_nonregression,
            "Local measurement context replaced the frozen acceptance origin");
    after.assign(12, .9);
    require(!assess_local_holdout(origin, current, after).supported,
            "Origin regression escaped local acceptance");
    origin.assign(12, 4);
    after.assign(12, 3);
    require(!assess_local_holdout(origin, current, after).supported,
            "A relative gain certified bad absolute native accuracy");
    after.assign(12, .2);
    after[0] = -1;
    require(!assess_local_holdout(origin, current, after).supported,
            "Unknown heldout error became a perfect observation");
    after.assign(7, .2);
    origin.assign(7, .8);
    current.assign(7, .1);
    require(!assess_local_holdout(origin, current, after).supported,
            "Insufficient heldout data was certified");
    std::cout << "frozen-origin/current-context/native-accuracy holdout controls passed\n";
}
bool compose_local_candidate(const fs::path &input, const fs::path &root, std::span<const RgbImage> images,
                             std::span<const Homography> poses, std::size_t source,
                             const LocalDeformation &deformation, std::span<const PointPair> heldout,
                             const Homography &relative, std::span<const std::size_t> region_sizes = {},
                             bool guard_only = false, PixelSupport support = PixelSupport::sample_centres,
                             std::span<const std::optional<LocalDeformation>> prior_fields = {},
                             std::optional<std::size_t> heldout_target = {},
                             std::span<const std::size_t> heldout_targets = {},
                             std::optional<std::size_t> heldout_source = {},
                             std::span<const std::optional<LocalDeformation>> coupled_fields = {},
                             std::span<const Homography> proposed_poses = {}) {
    require(verification::json_root_flag(text_file(input / "working/geometry.json"), "geometry_supported"),
            "Local candidate cannot bypass the frozen global geometry refusal");
    std::vector<Homography> inverses;
    std::optional<std::size_t> reference;
    for (std::size_t frame = 0; frame < poses.size(); ++frame) {
        const auto inverse = invert_homography(poses[frame]);
        require(bool(inverse), "Local series candidate has a singular baseline pose");
        inverses.push_back(*inverse);
        bool identity = poses[frame][8] != 0;
        for (std::size_t k = 0; k < 9 && identity; ++k)
            identity &= std::abs(poses[frame][k] / poses[frame][8] - identity_homography[k]) < 1e-12;
        if (identity) {
            require(!reference, "Ambiguous frozen chart reference");
            reference = frame;
        }
    }
    require(reference && source != *reference, "Local candidate may not move the original reference camera");
    require(proposed_poses.empty() || (guard_only && proposed_poses.size()==poses.size() &&
                proposed_poses[*reference]==poses[*reference]),"Candidate poses changed the immutable reference or bypassed their guard");
    const auto after_poses=proposed_poses.empty()?poses:proposed_poses;
    std::vector<Homography> after_inverses;
    for(const auto &h:after_poses) {
        const auto inverse=invert_homography(h);require(bool(inverse),"Candidate camera pose is singular");
        after_inverses.push_back(*inverse);
    }
    require(prior_fields.empty() || prior_fields.size() == images.size(),
            "Local candidate baseline field slots differ");
    require(prior_fields.empty() || heldout_target.has_value() || !heldout_targets.empty(),
            "Nonlinear local validation needs its original target slot");
    if (heldout_target)
        require(*heldout_target < images.size() && *heldout_target != source,
                "Invalid local validation target slot");
    std::vector<std::optional<LocalDeformation>> fields(images.size());
    if (!prior_fields.empty())
        fields.assign(prior_fields.begin(), prior_fields.end());
    fields[source].reset();
    if (std::any_of(deformation.coefficients.begin(), deformation.coefficients.end(),
                    [](auto c) { return c.x != 0 || c.y != 0; }))
        fields[source] = deformation;
    if (!coupled_fields.empty()) {
        require(guard_only && coupled_fields.size() == images.size() && prior_fields.size() == images.size(),
                "Joint proposal requires a complete prior and the unchanged geometry guards");
        const auto &a = coupled_fields[*reference], &b = prior_fields[*reference];
        require(bool(a) == bool(b), "Joint proposal changed its immutable reference field");
        if (a) {
            require(a->radius == b->radius && a->centres.size() == b->centres.size(),
                    "Joint reference basis changed");
            for (std::size_t k = 0; k < a->centres.size(); ++k)
                require(a->centres[k].x == b->centres[k].x && a->centres[k].y == b->centres[k].y &&
                            a->coefficients[k].x == b->coefficients[k].x &&
                            a->coefficients[k].y == b->coefficients[k].y,
                        "Joint reference parameters changed");
        }
        fields.assign(coupled_fields.begin(), coupled_fields.end());
    }
    const auto map = [&](std::size_t from, std::size_t to, Point2d p) -> std::optional<Point2d> {
        p = deform_image_coordinate(fields[from] ? &*fields[from] : nullptr, images[from].width,
                                    images[from].height, p);
        const auto world = project(after_poses[from], p);
        const auto target = world ? project(after_inverses[to], *world) : std::nullopt;
        return target ? undeform_image_coordinate(fields[to] ? &*fields[to] : nullptr, images[to].width,
                                                  images[to].height, *target)
                      : std::nullopt;
    };
    const auto edges = csv(input / "working/edges.csv", 12),
               claims = csv(input / "working/common-claims.csv", 8);
    std::size_t lost_protected = 0, lost_other = 0;
    std::ofstream frozen(root / "local-frozen-all-edges.csv");
    frozen << std::setprecision(17) << "edge,claim,protected,before_error,after_error,baseline_inlier,lost\n";
    for (const auto &r : claims) {
        const auto e = index(r[0]);
        require(e < edges.size() && index(edges[e][0]) == e, "Frozen pair slots changed");
        const auto from = index(edges[e][1]), to = index(edges[e][2]);
        require(from < images.size() && to < images.size(), "Frozen source slot is invalid");
        const PointPair p{{number(r[2]), number(r[3])}, {number(r[4]), number(r[5])}};
        const auto before = number(r[7]);
        const auto baseline = multiply_homographies(inverses[to], poses[from]);
        const auto baseline_inverse = baseline ? invert_homography(*baseline) : std::nullopt;
        require(baseline && baseline_inverse &&
                    std::abs(symmetric_transfer_error(*baseline, *baseline_inverse, p) - before) <=
                        1e-8 * std::max(1., before),
                "Frozen raw errors do not belong to these unchanged baseline poses");
        const auto q = map(from, to, p.left), back = map(to, from, p.right);
        const auto after = q && back ? std::max(std::hypot(q->x - p.right.x, q->y - p.right.y),
                                                std::hypot(back->x - p.left.x, back->y - p.left.y))
                                     : -1;
        const bool lost = before <= 2.5 && (after < 0 || after > 2.5), protect = index(edges[e][5]) != 0;
        if (lost) {
            if (protect)
                ++lost_protected;
            else
                ++lost_other;
        }
        frozen << e << ',' << r[1] << ',' << protect << ',' << before << ',' << after << ','
               << (before <= 2.5) << ',' << lost << '\n';
    }
    finish(frozen);
    std::vector<SeriesEdge> guard_edges;
    std::vector<std::uint8_t> eligible, protected_edges;
    for (std::size_t i = 0; i < edges.size(); ++i) {
        const auto &r = edges[i];
        require(index(r[0]) == i, "Frozen guard edge order changed");
        SeriesEdge e;
        e.source = index(r[1]);
        e.target = index(r[2]);
        e.mandatory_pair_gates_passed = index(r[3]) != 0;
        for (const auto &row : claims)
            if (index(row[0]) == i)
                e.claims.push_back({{{number(row[2]), number(row[3])}, {number(row[4]), number(row[5])}},
                                    std::uint8_t(index(row[6]))});
        guard_edges.push_back(std::move(e));
        eligible.push_back(std::uint8_t(index(r[4])));
        protected_edges.push_back(std::uint8_t(index(r[5])));
    }
    const auto guarded = guard_series_update(images, guard_edges, eligible, protected_edges, poses, after_poses,
                                             *reference, {}, {}, 12, 9, {}, fields);
    const bool have_prior =
        std::any_of(prior_fields.begin(), prior_fields.end(), [](const auto &d) { return d.has_value(); });
    const auto current_guard =
        have_prior ? guard_series_update(images, guard_edges, eligible, protected_edges, poses, after_poses,
                                         *reference, {}, {}, 12, 9, prior_fields, fields)
                   : guarded;
    std::ofstream guard_rows(root / "standard-update-edges.csv");
    guard_rows << std::setprecision(17)
               << "edge,before_inliers,after_inliers,before_hull_a,after_hull_a,before_hull_b,after_hull_b,"
                  "paired_pixels,lost_pixels,before_patch_median,after_patch_median,before_patch_p95,after_"
                  "patch_p95,regression_cluster,lost_cluster,reasons\n";
    for (std::size_t i = 0; i < guarded.edges.size(); ++i) {
        const auto &r = guarded.edges[i];
        guard_rows << i << ',' << r.before.inliers << ',' << r.after.inliers << ',' << r.before.hull_left
                   << ',' << r.after.hull_left << ',' << r.before.hull_right << ',' << r.after.hull_right
                   << ',' << r.paired_patches << ',' << r.lost_patches << ',' << r.patch_median_before << ','
                   << r.patch_median_after << ',' << r.patch_p95_before << ',' << r.patch_p95_after << ','
                   << r.largest_regression_cluster << ',' << r.largest_lost_cluster << ',';
        for (auto reason : r.rejection_reasons)
            guard_rows << reason << ';';
        guard_rows << '\n';
    }
    finish(guard_rows);
    std::vector<double> origin_values, before_values, after_values;
    std::size_t unobservable_holdout = 0, unobservable_baseline_holdout = 0;
    const auto inverse_relative = invert_homography(relative);
    require(bool(inverse_relative), "Local holdout baseline is singular");
    require(heldout_targets.empty() || heldout_targets.size() == heldout.size(),
            "Local holdout target slots differ");
    const auto observation_source = heldout_source.value_or(source);
    require(observation_source < images.size(), "Unknown heldout observation source");
    for (std::size_t i = 0; i < heldout.size(); ++i) {
        const auto &p = heldout[i];
        const auto target = heldout_targets.empty() ? heldout_target.value_or(source) : heldout_targets[i];
        require(target < images.size() && target != observation_source, "Unknown local holdout target");
        const auto model = heldout_targets.empty()
                               ? std::optional{relative}
                               : multiply_homographies(inverses[target], poses[observation_source]);
        const auto backward_model = model ? invert_homography(*model) : std::nullopt;
        require(model && backward_model, "Singular multi-target local holdout geometry");
        const auto after_model=multiply_homographies(after_inverses[target],after_poses[observation_source]);
        const auto after_backward=after_model?invert_homography(*after_model):std::nullopt;
        require(after_model && after_backward,"Singular proposed holdout camera geometry");
        origin_values.push_back(symmetric_transfer_error(*model, *backward_model, p));
        const auto *old_target_field =
            !prior_fields.empty() && prior_fields[target] ? &*prior_fields[target] : nullptr;
        const auto *old_source = !prior_fields.empty() && prior_fields[observation_source]
                                     ? &*prior_fields[observation_source]
                                     : nullptr;
        const DeformedImageMap source_map{images[observation_source].width, images[observation_source].height,
                                          fields[observation_source] ? &*fields[observation_source]
                                                                     : nullptr},
            old_map{images[observation_source].width, images[observation_source].height, old_source},
            target_map{images[target].width, images[target].height,
                       fields[target] ? &*fields[target] : nullptr},
            old_target_map{images[target].width, images[target].height, old_target_field};
        const auto predicted = map_deformed_pair(*after_model, source_map, target_map, p.left);
        const auto returned = map_deformed_pair(*after_backward, target_map, source_map, p.right);
        const auto old_forward = map_deformed_pair(*model, old_map, old_target_map, p.left),
                   old_reverse = map_deformed_pair(*backward_model, old_target_map, old_map, p.right);
        unobservable_baseline_holdout += !old_forward || !old_reverse;
        before_values.push_back(
            prior_fields.empty() ? symmetric_transfer_error(*model, *backward_model, p)
            : old_forward && old_reverse
                ? std::max(std::hypot(old_forward->x - p.right.x, old_forward->y - p.right.y),
                           std::hypot(old_reverse->x - p.left.x, old_reverse->y - p.left.y))
                : -1.);
        unobservable_holdout += !predicted || !returned;
        after_values.push_back(predicted && returned
                                   ? std::max(std::hypot(predicted->x - p.right.x, predicted->y - p.right.y),
                                              std::hypot(returned->x - p.left.x, returned->y - p.left.y))
                                   : -1);
    }
    // No result is published here. Retain EVERY raw claim and apply the same
    // ordinary incremental guard, then check each non-fitting local region.
    const auto global_holdout = assess_local_holdout(origin_values, before_values, after_values);
    bool heldout_supported = global_holdout.supported && !unobservable_holdout;
    std::size_t offset = 0;
    std::ofstream regions(root / "local-holdout-regions.csv");
    regions << std::setprecision(17)
            << "region,points,origin_median,current_median,after_median,origin_p95,current_p95,after_p95,"
               "origin_supported,current_coordinate_nonregression,native_accurate,supported\n";
    for (std::size_t region = 0; region < region_sizes.size(); ++region) {
        const auto n = region_sizes[region];
        require(offset + n <= heldout.size(), "Pooled holdout region exceeded its unchanged point set");
        const auto r = assess_local_holdout(std::span(origin_values).subspan(offset, n),
                                            std::span(before_values).subspan(offset, n),
                                            std::span(after_values).subspan(offset, n));
        regions << region << ',' << n << ',' << r.origin_median << ',' << r.current_median << ','
                << r.after_median << ',' << r.origin_p95 << ',' << r.current_p95 << ',' << r.after_p95 << ','
                << r.origin_supported << ',' << r.current_coordinate_nonregression << ',' << r.native_accurate
                << ',' << r.supported << '\n';
        heldout_supported &= r.supported;
        offset += n;
    }
    require(region_sizes.empty() || offset == heldout.size(),
            "Pooled holdout regions dropped original observations");
    finish(regions);
    std::ofstream guard(root / "local-proposal-guard.json");
    guard << "{\"frozen_raw_rows\":" << claims.size() << ",\"lost_protected_inliers\":" << lost_protected
          << ",\"lost_other_inliers\":" << lost_other
          << ",\"local_holdout_supported\":" << (heldout_supported ? "true" : "false")
          << ",\"local_holdout_acceptance_origin\":\"frozen_original_poses\""
          << ",\"current_coordinate_nonregression\":"
          << (global_holdout.current_coordinate_nonregression ? "true" : "false")
          << ",\"unobservable_holdout\":" << unobservable_holdout
          << ",\"unobservable_baseline_holdout\":" << unobservable_baseline_holdout
          << ",\"standard_update_safe\":" << (guarded.safe_update ? "true" : "false")
          << ",\"standard_update_material_gain\":" << (guarded.material_gain ? "true" : "false")
          << ",\"current_context_update_safe\":" << (current_guard.safe_update ? "true" : "false")
          << ",\"prior_source_fields_preserved\":" << (coupled_fields.empty() ? "true" : "false")
          << ",\"joint_field_proposal\":" << (coupled_fields.empty() ? "false" : "true")
          << ",\"camera_pose_proposal\":" << (proposed_poses.empty()?"false":"true")
          << ",\"all_frame_native_audit_completed\":false,\"final_panorama_written\":false}\n";
    finish(guard);
    if (!guarded.safe_update || !current_guard.safe_update || !heldout_supported)
        return false;
    if (guard_only)
        return true;
    SeriesPipelineResult geometry;
    geometry.geometry_supported = true;
    geometry.diagnostic_poses.assign(poses.begin(), poses.end());
    geometry.initial.graph.reference = *reference;
    SeriesPhotometry photo;
    photo.status = "unconfirmed_photometry_after_local_deformation";
    photo.reasons = {"old_colour_evidence_does_not_certify_new_local_geometry"};
    const auto frames = csv(input / "working/photometry/frames.csv", 9);
    require(frames.size() == images.size(), "Frozen colour source identities changed");
    std::ifstream attempts(input / "working/photometry/attempts.csv");
    std::string line;
    require(bool(std::getline(attempts, line)) && line == "edge,index,tx,ty,validation,status",
            "Frozen colour attempts header changed");
    while (std::getline(attempts, line)) {
        require(row(line).size() == 6 && photo.attempts < 640'000,
                "Frozen colour attempts budget/schema changed");
        ++photo.attempts;
    }
    require(attempts.eof(), "Cannot finish frozen colour attempt count");
    for (std::size_t i = 0; i < images.size(); ++i) {
        SeriesColourFrame frame;
        require(index(frames[i][0]) == i, "Frozen colour source ordering changed");
        require(std::stoull(frames[i][1]) == rgb8_fingerprint(images[i]),
                "Frozen photometric RGB differs from originals");
        frame.stable_key = std::stoull(frames[i][1]);
        frame.native_measured = index(frames[i][2]) != 0;
        frame.measurements = index(frames[i][3]);
        photo.frames.push_back(frame);
    }
    SeriesCompositionConfig config;
    config.colour_policy = SeriesColourPolicy::original_colours_for_review;
    config.subpixel_bridge_evidence = true;
    config.convex_handoff_repair = true;
    config.feather_radius = 0;
    config.prove_coverage_gaps = support == PixelSupport::complete_pixels;
    config.pixel_support = support;
    const auto composed = compose_series(images, geometry, photo, config, fields);
    write_series_composition(root / "deformed-working", composed, images.size(), config);
    std::cout << "deformed full series: " << composed.status << " seams " << composed.seam_supported << '\n';
    return true;
}
void local_fit(const fs::path &input, const fs::path &root, std::span<const RgbImage> images,
               std::span<const Homography> poses, std::size_t source, std::size_t target, Point2d world,
               bool native_queries, bool compose_candidate, const LocalDeformation *prior_source,
               const LocalDeformation *prior_target, bool dense_queries = false, bool border_queries = false,
               bool wide_queries = false, bool interlaced_queries = false,
               std::span<const std::optional<LocalDeformation>> prior_fields = {}) {
    require(source < images.size() && target < images.size() && source != target &&
                poses.size() == images.size(),
            "Local core inspection has invalid original frame slots");
    const auto edges = csv(input / "working/edges.csv", 12);
    const auto claims = csv(input / "working/common-claims.csv", 8);
    std::optional<std::size_t> edge;
    for (const auto &e : edges)
        if (index(e[1]) == source && index(e[2]) == target)
            edge = index(e[0]);
    require(bool(edge), "Core pair is not present in frozen image-derived observations");
    const auto inverse_source = invert_homography(poses[source]),
               inverse_target = invert_homography(poses[target]);
    require(inverse_source && inverse_target, "Singular core source geometry");
    const auto relative = multiply_homographies(*inverse_target, poses[source]);
    const auto back = relative ? invert_homography(*relative) : std::nullopt;
    require(relative && back, "Singular relative core geometry");
    auto core = project(*inverse_source, world);
    if (core && prior_source)
        core = undeform_image_coordinate(prior_source, images[source].width, images[source].height, *core);
    require(bool(core), "Core centre is outside a bounded chart");
    const auto &a = images[source], &b = images[target];
    require(prior_fields.empty() || prior_fields.size() == images.size(),
            "Local measurement context field slots differ");
    if (!prior_fields.empty()) {
        require(prior_source == (prior_fields[source] ? &*prior_fields[source] : nullptr) &&
                    prior_target == (prior_fields[target] ? &*prior_fields[target] : nullptr),
                "Local query fields differ from the recorded baseline context");
        std::ofstream frame_file(root / "deformation-frames.csv"),
            coefficients(root / "deformation-coefficients.csv");
        frame_file << std::setprecision(17) << "frame,controls,radius,lipschitz_bound,extent_u,extent_v\n";
        coefficients << std::setprecision(17) << "frame,control,u,v,du,dv\n";
        for (std::size_t f = 0; f < prior_fields.size(); ++f) {
            const auto &d = prior_fields[f];
            if (!d) {
                frame_file << f << ",0,0,0,0,0\n";
                continue;
            }
            frame_file << f << ',' << d->centres.size() << ',' << d->radius << ',' << d->lipschitz_bound
                       << ',' << d->displacement_bound.x << ',' << d->displacement_bound.y << '\n';
            for (std::size_t k = 0; k < d->centres.size(); ++k)
                coefficients << f << ',' << k << ',' << d->centres[k].x << ',' << d->centres[k].y << ','
                             << d->coefficients[k].x << ',' << d->coefficients[k].y << '\n';
        }
        finish(frame_file);
        finish(coefficients);
    }
    const auto unit = [&](Point2d p) { return Point2d{(p.x + .5) / a.width, (p.y + .5) / a.height}; };
    std::vector<PhysicalFeature> left, right;
    std::vector<PointPair> raw;
    const auto add = [](auto &features, Point2d p) {
        if (std::none_of(features.begin(), features.end(),
                         [&](auto v) { return std::hypot(v.x - p.x, v.y - p.y) <= 1e-9; }))
            features.push_back({p.x, p.y, 1, 1});
    };
    for (const auto &claim : claims)
        if (index(claim[0]) == *edge) {
            const PointPair p{{number(claim[2]), number(claim[3])}, {number(claim[4]), number(claim[5])}};
            raw.push_back(p);
            add(left, p.left);
            add(right, p.right);
        }
    struct Measurement {
        std::size_t query;
        PointPair points;
        double distance, backward_distance, roundtrip;
    };
    std::vector<Measurement> measured;
    std::vector<Point2d> query_points;
    if (native_queries) {
        query_points = verification::core_query_grid(*core,
                                                     border_queries  ? 6.
                                                     : dense_queries ? 3.
                                                                     : .25 * a.width / 8,
                                                     border_queries  ? 6.
                                                     : dense_queries ? 3.
                                                                     : .25 * a.height / 6,
                                                     interlaced_queries);
        std::vector<NativeGeometryObservation> measurements;
        if (border_queries) {
            const auto partial = measure_native_border_points(a, b, *relative, query_points, {}, 12,
                                                              wide_queries ? NativeBorderSearch{16, false}
                                                                           : NativeBorderSearch{},
                                                              prior_source, prior_target);
            std::ofstream offsets(root / "local-border-support.csv"),
                counts(root / "local-border-counts.csv");
            offsets << "query,reverse,dx,dy\n";
            counts << "query,forward_samples,reverse_samples\n";
            for (std::size_t i = 0; i < partial.size(); ++i) {
                measurements.push_back(partial[i].point);
                counts << i << ',' << partial[i].forward_offsets.size() << ','
                       << partial[i].reverse_offsets.size() << '\n';
                for (bool reverse : {false, true})
                    for (auto delta : reverse ? partial[i].reverse_offsets : partial[i].forward_offsets)
                        offsets << i << ',' << reverse << ',' << delta[0] << ',' << delta[1] << '\n';
            }
            finish(offsets);
            finish(counts);
        } else
            measurements =
                measure_native_pair_points(a, b, *relative, query_points, {}, prior_source, prior_target);
        std::ofstream attempts(root / "local-native-attempts.csv");
        attempts << std::setprecision(17)
                 << "query,ax,ay,pred_x,pred_y,matched_x,matched_y,stddev,corner,distance,second_distance,"
                    "roundtrip,valid,status\n";
        for (const auto &o : measurements) {
            attempts << o.cell << ',' << o.source_point.x << ',' << o.source_point.y << ',' << o.predicted.x
                     << ',' << o.predicted.y << ',' << o.matched.x << ',' << o.matched.y << ','
                     << o.source_stddev << ',' << o.corner_fraction << ',' << o.best_distance << ','
                     << o.second_distance << ',' << o.roundtrip << ',' << o.match_valid << ',' << o.status
                     << '\n';
            if (o.match_valid)
                measured.push_back(
                    {o.cell, {o.source_point, o.matched}, o.best_distance, o.backward_distance, o.roundtrip});
        }
        finish(attempts);
    } else {
        const auto gray_a = gaussian_blur(to_grayscale(a), 1), gray_b = gaussian_blur(to_grayscale(b), 1);
        for (const auto &p : left)
            query_points.push_back({p.x, p.y});
        for (const auto &m : guided_patch_matches(gray_a, gray_b, left, right, *relative))
            measured.push_back({m.left_group, m.points, m.distance, m.backward_distance, m.roundtrip});
    }
    std::ofstream attempts(root / "local-query-coverage.csv");
    attempts << std::setprecision(17) << "source_group,x,y,matched\n";
    for (std::size_t group = 0; group < query_points.size(); ++group)
        attempts << group << ',' << query_points[group].x << ',' << query_points[group].y << ','
                 << std::any_of(measured.begin(), measured.end(),
                                [&](const auto &match) { return match.query == group; })
                 << '\n';
    finish(attempts);
    constexpr double radius = .25;
    const auto centre = unit(*core);
    std::vector<LocalDisplacement> training;
    std::vector<PointPair> validation;
    std::ofstream measurements(root / "local-image-observations.csv");
    std::ofstream reusable(root / "local-measured-correspondences.csv");
    reusable << std::setprecision(17)
             << "source,target,query,ax,ay,bx,by,du,dv,in_local_support,training,native_query\n";
    measurements << std::setprecision(17)
                 << "query,ax,ay,bx,by,distance,backward_distance,roundtrip,in_local_support,training\n";
    for (std::size_t i = 0; i < measured.size(); ++i) {
        const auto &m = measured[i];
        const auto p = unit(m.points.left);
        const auto expected =
            project(*back, deform_image_coordinate(prior_target, b.width, b.height, m.points.right));
        require(bool(expected), "Observed feature lies at a relative projective pole");
        const auto q = unit(*expected);
        const bool inside = std::hypot(p.x - centre.x, p.y - centre.y) <= radius;
        const bool fit = (std::size_t(m.points.left.x / 32) + std::size_t(m.points.left.y / 32)) % 2 == 0;
        measurements << m.query << ',' << m.points.left.x << ',' << m.points.left.y << ',' << m.points.right.x
                     << ',' << m.points.right.y << ',' << m.distance << ',' << m.backward_distance << ','
                     << m.roundtrip << ',' << inside << ',' << fit << '\n';
        reusable << source << ',' << target << ',' << m.query << ',' << m.points.left.x << ','
                 << m.points.left.y << ',' << m.points.right.x << ',' << m.points.right.y << ',' << q.x - p.x
                 << ',' << q.y - p.y << ',' << inside << ',' << fit << ','
                 << (wide_queries     ? 3
                     : border_queries ? 2
                                      : unsigned(native_queries))
                 << '\n';
        if (inside) {
            if (fit)
                training.push_back({p, {q.x - p.x, q.y - p.y}});
            else
                validation.push_back(m.points);
        }
    }
    finish(measurements);
    finish(reusable);
    std::ofstream state(root / "local-deformation.json");
    state << std::setprecision(17) << "{\"source\":" << source << ",\"target\":" << target
          << ",\"original_raw_claims\":" << raw.size() << ",\"image_measured_matches\":" << measured.size()
          << ",\"source_queries\":" << query_points.size()
          << ",\"native_queries\":" << (native_queries ? "true" : "false")
          << ",\"border_support_queries\":" << (border_queries ? "true" : "false")
          << ",\"extended_fitting_search\":" << (wide_queries ? "true" : "false")
          << ",\"interlaced_fixed_queries\":" << (interlaced_queries ? "true" : "false")
          << ",\"current_deformations_used\":" << ((prior_source || prior_target) ? "true" : "false")
          << ",\"training\":" << training.size() << ",\"spatial_validation\":" << validation.size()
          << ",\"radius_unit_coordinates\":" << radius
          << ",\"adopted\":false,\"reference_geometry_loaded\":false,\"independent_scene\":false,\"patch_"
             "supports_can_overlap\":true";
    state << ",\"requires_pooling_with_prior_measured_controls\":"
          << ((prior_source || prior_target) ? "true" : "false");
    std::vector<double> current_fit_errors, current_validation_errors;
    std::size_t unknown_current_errors = 0;
    for (std::size_t i = 0; i < measured.size(); ++i) {
        const auto &m = measured[i];
        if (std::hypot(unit(m.points.left).x - centre.x, unit(m.points.left).y - centre.y) > radius)
            continue;
        const auto error = mapped_pair_error(*relative, *back, a, b, prior_source, prior_target, m.points);
        if (error < 0) {
            ++unknown_current_errors;
            continue;
        }
        const bool fitting = (std::size_t(m.points.left.x / 32) + std::size_t(m.points.left.y / 32)) % 2 == 0;
        (fitting ? current_fit_errors : current_validation_errors).push_back(error);
    }
    const auto current_quantile = [](std::vector<double> values, double q) {
        if (values.empty())
            return -1.;
        std::sort(values.begin(), values.end());
        return values[std::size_t(q * (values.size() - 1))];
    };
    state << ",\"current_training_median_px\":" << current_quantile(current_fit_errors, .5)
          << ",\"current_training_p95_px\":" << current_quantile(current_fit_errors, .95)
          << ",\"current_holdout_median_px\":" << current_quantile(current_validation_errors, .5)
          << ",\"current_holdout_p95_px\":" << current_quantile(current_validation_errors, .95)
          << ",\"unproved_current_pair_errors\":" << unknown_current_errors;
    if (interlaced_queries) {
        using namespace detail::raster;
        const auto target_centre = map_deformed_pair(*relative, {a.width, a.height, prior_source},
                                                     {b.width, b.height, prior_target}, *core);
        require(bool(target_centre), "Compact view lost its original target centre");
        struct Crop {
            RgbImage image;
            long long x, y;
        };
        const auto crop = [](const RgbImage &image, Point2d centre) {
            const auto side = std::min({std::size_t(160), image.width, image.height});
            const auto x = std::clamp(std::llround(centre.x) - static_cast<long long>(side / 2), 0LL,
                                      static_cast<long long>(image.width - side));
            const auto y = std::clamp(std::llround(centre.y) - static_cast<long long>(side / 2), 0LL,
                                      static_cast<long long>(image.height - side));
            Crop out{{side, side, std::vector<std::uint8_t>(3 * side * side)}, x, y};
            for (std::size_t row = 0; row < side; ++row)
                std::copy_n(image.pixels.begin() +
                                3 * ((std::size_t(y) + row) * image.width + std::size_t(x)),
                            3 * side, out.image.pixels.begin() + 3 * row * side);
            return out;
        };
        const auto left_crop = crop(a, *core), right_crop = crop(b, *target_centre);
        Canvas view(1100, 690);
        view.rectangle(0, 0, 1100, 100, ink);
        view.text(20, 16, "PAIR / FIXED BORDER MEASUREMENTS / NO GEOMETRY UPDATE", 2, white);
        view.text(20, 58,
                  "F" + std::to_string(source) + " TO F" + std::to_string(target) +
                      " / EVERY QUERY RETAINED IN CSV",
                  2, white);
        view.fit(left_crop.image, 20, 120, 480, 480, true);
        view.fit(right_crop.image, 600, 120, 480, 480, true);
        const auto screen = [](Point2d p, const Crop &c, double x) -> std::optional<Point2d> {
            if (p.x < c.x || p.y < c.y || p.x >= c.x + c.image.width || p.y >= c.y + c.image.height)
                return {};
            return Point2d{x + (p.x - c.x + .5) * 480 / c.image.width - .5,
                           120 + (p.y - c.y + .5) * 480 / c.image.height - .5};
        };
        const auto line = [&](Point2d p, Point2d q, detail::raster::Colour colour) {
            auto x = std::llround(p.x), y = std::llround(p.y);
            const auto tx = std::llround(q.x), ty = std::llround(q.y);
            const auto dx = std::abs(tx - x), dy = -std::abs(ty - y), sx = x < tx ? 1LL : -1LL,
                       sy = y < ty ? 1LL : -1LL;
            auto error = dx + dy;
            for (;;) {
                if (x >= 0 && y >= 0 && x < 1100 && y < 690)
                    std::copy(colour.begin(), colour.end(), view.image.pixels.begin() + 3 * (y * 1100 + x));
                if (x == tx && y == ty)
                    break;
                const auto twice = 2 * error;
                if (twice >= dy) {
                    error += dy;
                    x += sx;
                }
                if (twice <= dx) {
                    error += dx;
                    y += sy;
                }
            }
        };
        for (std::size_t i = 0; i < query_points.size(); ++i)
            if (std::none_of(measured.begin(), measured.end(), [&](const auto &m) { return m.query == i; }))
                if (const auto p = screen(query_points[i], left_crop, 20)) {
                    line({p->x - 2, p->y - 2}, {p->x + 2, p->y + 2}, {255, 65, 65});
                    line({p->x - 2, p->y + 2}, {p->x + 2, p->y - 2}, {255, 65, 65});
                }
        for (const auto &m : measured) {
            const auto p = screen(m.points.left, left_crop, 20), q = screen(m.points.right, right_crop, 600);
            const bool fitting =
                (std::size_t(m.points.left.x / 32) + std::size_t(m.points.left.y / 32)) % 2 == 0;
            if (p && q)
                line(*p, *q,
                     fitting ? detail::raster::Colour{0, 220, 235} : detail::raster::Colour{255, 210, 40});
        }
        view.text(20, 622, "CYAN = MEASURED TRAIN / YELLOW = MEASURED HOLDOUT / RED = REJECTED", 2);
        view.text(20, 654, "NOT GROUND TRUTH / NO FINAL PANORAMA / ORIGINAL RGB CROPS", 2);
        view.save(root / "local-matches.png");
        state << ",\"status\":\"measured_only_no_geometry_update\",\"image_copies_written\":false,"
                 "\"compact_match_sheet_written\":true}\n";
        finish(state);
        return;
    }
    if (training.empty() || training.size() > 128) {
        state << ",\"status\":\"refused_local_fitting_budget\"}\n";
        finish(state);
        return;
    }
    const auto fit = fit_local_deformation(training, radius);
    state << ",\"status\":\"" << fit.status << "\",\"lipschitz_bound\":" << fit.proposed.lipschitz_bound;
    std::ofstream coefficients(root / "local-deformation.csv");
    coefficients << std::setprecision(17) << "source_u,source_v,coefficient_u,coefficient_v\n";
    for (std::size_t i = 0; i < fit.proposed.centres.size(); ++i)
        coefficients << fit.proposed.centres[i].x << ',' << fit.proposed.centres[i].y << ','
                     << fit.proposed.coefficients[i].x << ',' << fit.proposed.coefficients[i].y << '\n';
    finish(coefficients);
    if (fit.available) {
        const auto mapped_error = [&](const LocalDeformation *field, const PointPair &p) {
            return mapped_pair_error(*relative, *back, a, b, field, prior_target, p);
        };
        const auto error = [&](const PointPair &p) { return mapped_error(&fit.proposed, p); };
        const auto before_error = [&](const PointPair &p) {
            return prior_source || prior_target ? mapped_error(prior_source, p)
                                                : symmetric_transfer_error(*relative, *back, p);
        };
        std::ofstream checks(root / "local-frozen-raw.csv");
        checks << std::setprecision(17) << "claim,before_error,after_error,baseline_inlier\n";
        std::size_t lost = 0;
        for (std::size_t i = 0; i < raw.size(); ++i) {
            const auto before = before_error(raw[i]), after = error(raw[i]);
            const bool inlier = before >= 0 && before <= 2.5;
            lost += inlier && (after < 0 || after > 2.5);
            checks << i << ',' << before << ',' << after << ',' << inlier << '\n';
        }
        finish(checks);
        std::ofstream heldout(root / "local-heldout.csv");
        heldout << std::setprecision(17) << "query,before_error,after_error\n";
        for (std::size_t i = 0; i < validation.size(); ++i)
            heldout << i << ',' << before_error(validation[i]) << ',' << error(validation[i]) << '\n';
        finish(heldout);
        const auto delta = local_displacement(fit.proposed, centre);
        state << ",\"lost_frozen_raw_inliers\":" << lost << ",\"core_source_shift_x\":" << delta.x * a.width
              << ",\"core_source_shift_y\":" << delta.y * a.height;
        if (compose_candidate && training.size() >= 8)
            compose_local_candidate(input, root, images, poses, source, fit.proposed, validation, *relative,
                                    {}, false, PixelSupport::sample_centres, prior_fields, target);
    }
    state << ",\"notes\":\"Proposal only. Local image fitting and analytic injectivity do not replace "
             "all-frame frozen validation.\"}\n";
    finish(state);
}
void compose_pooled(const fs::path &input, const fs::path &root, std::span<char *> evidence_paths,
                    bool complete_pixels = false, bool unchanged_geometry = false, bool smooth_basis = false,
                    bool incremental = false, const fs::path &prior_context = {}, bool observed_basis = false,
                    bool opposite_field = false, bool coupled_field = false, bool graph_anchors = false,
                    bool refine_camera_poses = false,bool camera_only = false, bool adaptive_native = false,
                    bool independent_training = false, bool audit_training_only = false) {
    require(!fs::exists(root) && evidence_paths.size() >= 2 && evidence_paths.size() <= 8,
            "Pooled local output must be new and contain 2..8 measured regions");
    const auto inputs = csv(input / "inputs.csv", 3),
               stored = csv(input / "working/diagnostic-poses.csv", 10);
    require(inputs.size() >= 5 && inputs.size() <= 15 && stored.size() == inputs.size(),
            "Pooled source identity arrays differ");
    std::vector<RgbImage> images;
    std::vector<Homography> poses;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        require(index(inputs[i][0]) == i && index(stored[i][0]) == i &&
                    verification::file_sha256(inputs[i][1]) == inputs[i][2],
                "Pooled original source identity changed");
        const fs::path path = inputs[i][1];
        auto image = path.extension() == ".ppm" ? verification::read_ppm(path) : read_rgb8(path);
        const auto working = read_rgb8(input / "working" / ("F" + std::to_string(i) + ".png"));
        require(image.width == working.width && image.height == working.height &&
                    image.pixels == working.pixels,
                "Pooled experiment requires original-equal working geometry");
        images.push_back(std::move(image));
        Homography h;
        for (std::size_t k = 0; k < 9; ++k)
            h[k] = number(stored[i][k + 1]);
        poses.push_back(h);
    }
    std::optional<std::size_t> source, target;
    const bool frozen_basis = !prior_context.empty();
    const auto baseline_fields = frozen_basis ? read_fields(prior_context, images.size())
                                              : std::vector<std::optional<LocalDeformation>>{};
    require(!graph_anchors || (coupled_field && frozen_basis), "Native graph anchors need a frozen joint context");
    std::vector<std::array<std::size_t,2>> sizes;
    for(const auto &image:images)sizes.push_back({image.width,image.height});
    std::optional<verification::NativeReadReservation> reserved;
    if(graph_anchors)reserved.emplace(sizes,true);
    std::size_t reserved_rows=0;
    struct HeldoutWitness {
        std::size_t source,target,kind;
        Homography relative;
        NativeGeometryObservation measured;
        std::vector<std::optional<LocalDeformation>> fields;
    };
    std::optional<HeldoutWitness> heldout_witness;
    const auto native_offsets=verification::native_square_offsets(NativeImageGeometryConfig{}.patch_radius);
    require(!independent_training || (graph_anchors && adaptive_native),
            "Independent local fitting needs the complete native anchor/read pipeline");
    struct TrainingReadContext {
        std::size_t source, target;
        Homography relative, backward;
        std::vector<std::optional<LocalDeformation>> fields;
    };
    struct TrainingReadWitness {
        std::size_t context = 0, region = 0, query = 0, kind = 0, search_radius = 0;
        NativeGeometryObservation measured;
        std::vector<std::array<int, 2>> forward_offsets, reverse_offsets;
    };
    std::vector<TrainingReadContext> training_contexts;
    std::vector<TrainingReadWitness> training_reads;
    struct RegionInput {
        fs::path folder;
        Table rows;
    };
    std::vector<RegionInput> regions_input;
    for (const auto path_text : evidence_paths) {
        const fs::path path(path_text);
        if (frozen_basis && fs::is_regular_file(path)) {
            require(!independent_training,
                    "Independent fitting needs original measurement operators/fields, not flattened pooled CSV");
            const auto records = csv(path, 13);
            std::map<std::size_t, Table> groups;
            for (const auto &r : records) {
                require(index(r[12]) == 1, "An unreproduced prior measurement cannot enter refinement");
                groups[index(r[0])].push_back(
                    {r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10], r[11], "1"});
            }
            for (auto &[id, rows] : groups) {
                (void)id;
                regions_input.push_back({path.parent_path(), std::move(rows)});
            }
        } else
            regions_input.push_back({path, csv(path / "local-measured-correspondences.csv", 12)});
    }
    require(!regions_input.empty() && regions_input.size() <= 8, "Pooled spatial-region budget exceeded");
    require(!regions_input.front().rows.empty(), "Empty initial pooled region");
    const auto measurement_source = index(regions_input.front().rows.front()[0]);
    require(measurement_source < images.size(), "Unknown pooled measurement source");
    std::size_t variable = measurement_source;
    if (opposite_field) {
        require(frozen_basis, "Opposite-frame refinement needs an immutable prior context");
        const auto core = csv(prior_context / "composition-constraint-core.csv", 10 + images.size());
        std::size_t mask = 0;
        for (const auto &r : core)
            mask |= index(r[8]) | index(r[9]);
        require(!(mask & ~((1U << images.size()) - 1)), "Causal seam core contains an unknown original slot");
        require(mask & (1U << measurement_source), "Causal seam core does not contain the measured source");
        mask &= ~(1U << measurement_source);
        require(mask && !(mask & (mask - 1)), "Opposite-frame refinement needs one causal counterpart");
        for (variable = 0; !(mask & (1U << variable)); ++variable) {
        }
        require(variable < images.size(), "Unknown causal counterpart");
    }
    std::vector<LocalDisplacement> training, first_training, previous_training;
    std::vector<CoupledDeformationObservation> pair_training;
    std::vector<Point2d> basis;
    std::vector<PointPair> heldout;
    std::vector<std::size_t> region_sizes, heldout_targets;
    bool fitting_supplements_started = false;
    fs::create_directories(root);
    std::ofstream input_binding(root / "training-inputs.csv"), pose_binding(root / "training-initial-poses.csv");
    input_binding << "frame,path,sha256\n";
    pose_binding << std::setprecision(17) << "frame,h0,h1,h2,h3,h4,h5,h6,h7,h8\n";
    for (std::size_t f=0;f<inputs.size();++f) {
        input_binding << inputs[f][0] << ',' << quote(inputs[f][1]) << ',' << inputs[f][2] << '\n';
        pose_binding << f;for(auto value:poses[f])pose_binding << ',' << value;pose_binding << '\n';
    }
    finish(input_binding);finish(pose_binding);
    std::ofstream operator_binding;
    if(independent_training) {
        operator_binding.open(root / "training-operators.csv");
        operator_binding << "region,folder,correspondences_sha256,field_meta_sha256,field_coefficients_sha256\n";
    }
    std::ofstream provenance(root / "pooled-observations.csv");
    provenance
        << std::setprecision(17)
        << "region,source,target,query,ax,ay,bx,by,du,dv,in_local_support,training,reproduced_native_match\n";
    for (std::size_t region = 0; region < regions_input.size(); ++region) {
        const auto &rows = regions_input[region].rows;
        const auto &evidence_folder = regions_input[region].folder;
        require(!rows.empty(), "Empty pooled image evidence");
        const auto s = index(rows[0][0]), t = index(rows[0][1]);
        require(s < images.size() && t < images.size() && s != t &&
                    (!source || (*source == s && (frozen_basis || *target == t))),
                "Pooled evidence must share original source and target frames");
        source = s;
        target = t;
        if (smooth_basis && region < 2) {
            const auto centres = csv(evidence_folder / "source-centres.csv", 6);
            require(centres.size() == images.size() && index(centres[s][0]) == s,
                    "Fixed compact support centre lost source binding");
            basis.push_back({(number(centres[s][3]) + .5) / images[s].width,
                             (number(centres[s][4]) + .5) / images[s].height});
        }
        const auto inv = invert_homography(poses[t]);
        const auto relative = inv ? multiply_homographies(*inv, poses[s]) : std::nullopt;
        const auto back = relative ? invert_homography(*relative) : std::nullopt;
        require(relative && back, "Singular pooled relative geometry");
        const auto measurement_fields = read_fields(evidence_folder, images.size());
        if(independent_training) {
            const auto meta=evidence_folder/"deformation-frames.csv",coeff=evidence_folder/"deformation-coefficients.csv";
            operator_binding<<region<<','<<quote(fs::canonical(evidence_folder).string())<<','
                <<verification::file_sha256(evidence_folder/"local-measured-correspondences.csv")<<','
                <<(fs::exists(meta)?verification::file_sha256(meta):"none")<<','
                <<(fs::exists(coeff)?verification::file_sha256(coeff):"none")<<'\n';
        }
        require(frozen_basis ||
                    (std::all_of(rows.begin(), rows.end(), [](const auto &r) { return index(r[11]) == 1; }) &&
                     std::none_of(measurement_fields.begin(), measurement_fields.end(),
                                  [](const auto &d) { return d.has_value(); })),
                "Nonlinear/border evidence needs the explicit current-field refinement path");
        std::cout << "Reproducing region " << region + 1 << '/' << regions_input.size()
                  << " from original RGB" << std::endl;
        std::vector<Point2d> query;
        std::map<std::size_t, std::vector<std::size_t>> by_kind;
        for (const auto &r : rows) {
            const auto kind = index(r[11]);
            require(index(r[0]) == s && index(r[1]) == t && kind >= 1 && kind <= 4,
                    "Pooled record has wrong source or measurement kind");
            by_kind[kind].push_back(query.size());
            query.push_back({number(r[3]), number(r[4])});
        }
        const auto *source_field = measurement_fields[s] ? &*measurement_fields[s] : nullptr,
                   *target_field = measurement_fields[t] ? &*measurement_fields[t] : nullptr;
        std::vector<NativeGeometryObservation> reproduced(rows.size());
        const auto read_context = training_contexts.size();
        if (independent_training)
            training_contexts.push_back({s, t, *relative, *back, measurement_fields});
        std::vector<std::optional<TrainingReadWitness>> region_training_reads(rows.size());
        const auto capture_training_reads = [&](std::size_t i, const NativeGeometryObservation &point,
            std::span<const std::array<int, 2>> forward_offsets,
            std::span<const std::array<int, 2>> reverse_offsets, std::size_t search_radius) {
            if (!independent_training || !index(rows[i][9]) || !index(rows[i][10]))
                return;
            region_training_reads[i] = TrainingReadWitness{
                read_context, region, index(rows[i][2]), index(rows[i][11]), search_radius, point,
                {forward_offsets.begin(), forward_offsets.end()}, {reverse_offsets.begin(), reverse_offsets.end()}};
        };
        const auto reserve_holdout=[&](std::size_t i,const NativeGeometryObservation &point,
            std::span<const std::array<int,2>> forward_offsets,std::span<const std::array<int,2>> reverse_offsets,
            std::size_t search_radius) {
            if(!reserved || index(rows[i][10]))return; // EVERY non-fitting row, even outside local support.
            require(point.match_valid,"Cannot reserve an unreproduced heldout observation");
            if(!heldout_witness)heldout_witness=HeldoutWitness{s,t,index(rows[i][11]),*relative,point,measurement_fields};
            const auto forward=[&](Point2d p){return map_deformed_pair(*relative,{images[s].width,images[s].height,source_field},
                {images[t].width,images[t].height,target_field},p);};
            const auto backward=[&](Point2d p){return map_deformed_pair(*back,{images[t].width,images[t].height,target_field},
                {images[s].width,images[s].height,source_field},p);};
            const auto mark=[&](auto f,auto p,auto radius){reserved->reserve(f,p,radius);};
            require(verification::visit_native_direction_reads(s,t,point.source_point,forward_offsets,search_radius,forward,mark) &&
                    verification::visit_native_direction_reads(t,s,point.matched,reverse_offsets,search_radius,backward,mark),
                    "Heldout matching footprint contains an unproved mapping");
            ++reserved_rows;
        };
        for (const auto &[kind, indices] : by_kind) {
            std::vector<Point2d> points;
            for (auto i : indices)
                points.push_back(query[i]);
            if (kind == 1) {
                const auto measured = measure_native_pair_points(images[s], images[t], *relative, points, {},
                                                                 source_field, target_field);
                for (std::size_t i = 0; i < indices.size(); ++i) {
                    reproduced[indices[i]] = measured[i];
                    capture_training_reads(indices[i], measured[i], native_offsets, native_offsets,
                                           NativeImageGeometryConfig{}.search_radius);
                    reserve_holdout(indices[i],measured[i],native_offsets,native_offsets,
                                    NativeImageGeometryConfig{}.search_radius);
                }
            } else {
                const auto measured = measure_native_border_points(
                    images[s], images[t], *relative, points, {}, kind == 4 ? 5 : 12,
                    kind >= 3 ? NativeBorderSearch{16, false} : NativeBorderSearch{}, source_field,
                    target_field);
                for (std::size_t i = 0; i < indices.size(); ++i) {
                    reproduced[indices[i]] = measured[i].point;
                    capture_training_reads(indices[i], measured[i].point, measured[i].forward_offsets,
                                           measured[i].reverse_offsets, measured[i].fitting_search_radius);
                    reserve_holdout(indices[i],measured[i].point,measured[i].forward_offsets,
                                    measured[i].reverse_offsets,measured[i].fitting_search_radius);
                }
            }
        }
        const auto previous = heldout.size();
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const auto &r = rows[i];
            const Point2d q{number(r[5]), number(r[6])};
            require(reproduced[i].match_valid &&
                        std::hypot(reproduced[i].matched.x - q.x, reproduced[i].matched.y - q.y) < 1e-7,
                    "Pooled landmark does not reproduce from the unchanged original RGB");
            const auto *fixed_target = frozen_basis && baseline_fields[t] ? &*baseline_fields[t] : nullptr;
            const auto expected =
                project(*back, deform_image_coordinate(fixed_target, images[t].width, images[t].height, q));
            require(bool(expected), "Pooled landmark has an unbounded baseline projection");
            const Point2d p{(query[i].x + .5) / images[s].width, (query[i].y + .5) / images[s].height},
                delta{(expected->x - query[i].x) / images[s].width,
                      (expected->y - query[i].y) / images[s].height};
            require(frozen_basis || std::hypot(delta.x - number(r[7]), delta.y - number(r[8])) < 1e-12,
                    "Pooled displacement does not belong to the fixed baseline poses");
            const bool inside = index(r[9]) != 0, fit = index(r[10]) != 0;
            require(fit == ((std::size_t(query[i].x / 32) + std::size_t(query[i].y / 32)) % 2 == 0),
                    "Stored observations changed the frozen source spatial holdout");
            provenance << region << ',' << s << ',' << t << ',' << r[2] << ',' << query[i].x << ','
                       << query[i].y << ',' << q.x << ',' << q.y << ',' << delta.x << ',' << delta.y << ','
                       << inside << ',' << fit << ",1\n";
            if (inside) {
                if (fit) {
                    pair_training.push_back({s, t, query[i], q});
                    if (independent_training) {
                        require(region_training_reads[i].has_value(), "Legacy training query lost its full read operator");
                        training_reads.push_back(std::move(*region_training_reads[i]));
                    }
                    if (variable == s)
                        training.push_back({p, delta});
                    else if (variable == t) {
                        const auto *known_source = baseline_fields[s] ? &*baseline_fields[s] : nullptr;
                        const auto wanted =
                            project(*relative, deform_image_coordinate(known_source, images[s].width,
                                                                       images[s].height, query[i]));
                        require(bool(wanted), "Opposite-frame training projection is not finite");
                        training.push_back(
                            {{(q.x + .5) / images[t].width, (q.y + .5) / images[t].height},
                             {(wanted->x - q.x) / images[t].width, (wanted->y - q.y) / images[t].height}});
                    }
                } else {
                    heldout.push_back({query[i], q});
                    heldout_targets.push_back(t);
                }
            }
        }
        if (region == 0)
            first_training = training;
        if (region == 1)
            previous_training = training;
        const auto validation_count = heldout.size() - previous;
        if (validation_count == 0 && fs::exists(evidence_folder / "fitting-only.json")) {
            fitting_supplements_started = true;
            require(
                frozen_basis &&
                    verification::json_root_flag(text_file(evidence_folder / "fitting-only.json"),
                                                 "training_only") &&
                    std::all_of(rows.begin(), rows.end(), [](const auto &r) { return index(r[10]) == 1; }),
                "A fitting-only supplement must not contain validation points");
        } else {
            require(!fitting_supplements_started,
                    "Fitting-only supplements must follow every numbered validation region");
            region_sizes.push_back(validation_count);
        }
    }
    finish(provenance);
    if(independent_training)finish(operator_binding);
    if(reserved)reserved->freeze();
    if (coupled_field) {
        require(frozen_basis && !opposite_field, "Joint refinement needs the explicit immutable prior");
        const auto original_training_candidates=pair_training.size();
        auto original_training_points=pair_training.size();
        std::size_t legacy_training_overlap=0, legacy_training_unknown=0, legacy_sentinel_compared=0;
        std::size_t broad_anchors=0, broad_candidates=0;
        std::size_t grid_anchors=0, grid_candidates=0;
        std::size_t harris_grid_corners=0;
        std::size_t grid_columns=NativeImageGeometryConfig{}.columns, grid_rows=NativeImageGeometryConfig{}.rows;
        std::size_t native_anchors=0;
        if(graph_anchors) {
            const auto edges=csv(input/"working/edges.csv",12),claims=csv(input/"working/common-claims.csv",8);
            while (original_training_points + claims.size() + edges.size()*grid_columns*grid_rows > 4096 &&
                   (grid_columns>1 || grid_rows>1)) {
                grid_columns=(grid_columns+1)/2;grid_rows=(grid_rows+1)/2;
            }
            require(reserved && reserved_rows>=heldout.size(),"Native graph fitting lost the original read reservation");
            std::ofstream attempts(root/"native-anchor-attempts.csv"),anchors(root/"native-anchor-training.csv"),mask(root/"heldout-reserved-pixels.csv");
            std::ofstream broad_attempts(root / "native-anchor-broad-attempts.csv");
            broad_attempts << "edge,claim,source,target,px,py,measured_x,measured_y,match_valid,accepted_training,status\n";
            std::ofstream grid_attempts(root / "native-grid-training-attempts.csv");
            grid_attempts << "edge,cell,source,target,px,py,measured_x,measured_y,search_radius,match_valid,accepted_training,status\n";
            attempts<<std::setprecision(17)<<"edge,claim,source,target,px,py,measured_x,measured_y,match_valid,accepted_training,best_distance,roundtrip,status\n";
            anchors<<std::setprecision(17)<<"edge,claim,source,target,ax,ay,bx,by\n";
            mask<<"frame,width,height,reserved_pixels\n";
            for(std::size_t f=0;f<images.size();++f)mask<<f<<','<<images[f].width<<','<<images[f].height<<','<<reserved->count(f)<<'\n';
            finish(mask);
            auto perturbed=images;
            std::size_t mutated_rgb_bytes=0,sentinel_candidates=0,sentinel_accepted=0;
            for(std::size_t f=0;f<images.size();++f)if(reserved->count(f))
                for(std::size_t y=0;y<images[f].height;++y)for(std::size_t x=0;x<images[f].width;++x)
                    if(reserved->reserved_pixel(f,x,y))for(std::size_t c=0;c<3;++c) {
                        const auto p=y*images[f].width+x;
                        perturbed[f].pixels[3*p+c]^=std::uint8_t(1+(p*37+c*73+f*19)%255);++mutated_rgb_bytes;
                    }
            require(mutated_rgb_bytes>0 && heldout_witness,"Native partition mutation control is empty");
            const auto evidence=[](const NativeGeometryObservation &o) {
                return std::tuple{o.eligible,o.match_valid,o.source_point.x,o.source_point.y,o.predicted.x,o.predicted.y,
                    o.matched.x,o.matched.y,o.returned.x,o.returned.y,o.source_stddev,o.corner_fraction,
                    o.predicted_distance,o.best_distance,o.second_distance,o.backward_distance,o.roundtrip,
                    o.forward_drift,o.backward_drift,o.symmetric_drift,o.status};
            };
            const auto &w=*heldout_witness;
            const auto *ws=w.fields[w.source]?&*w.fields[w.source]:nullptr,*wt=w.fields[w.target]?&*w.fields[w.target]:nullptr;
            const std::array<Point2d,1> witness_query{w.measured.source_point};
            NativeGeometryObservation changed;
            if(w.kind==1)changed=measure_native_pair_points(perturbed[w.source],perturbed[w.target],w.relative,witness_query,{},ws,wt)[0];
            else changed=measure_native_border_points(perturbed[w.source],perturbed[w.target],w.relative,witness_query,{},w.kind==4?5:12,
                w.kind>=3?NativeBorderSearch{16,false}:NativeBorderSearch{},ws,wt)[0].point;
            require(evidence(changed)!=evidence(w.measured),"Heldout pixel mutation failed to change a heldout reader");
            using Location=std::tuple<std::size_t,std::size_t,double,double>;
            std::set<Location> seen;
            for(const auto &o:pair_training)seen.emplace(o.source,o.target,o.source_point.x,o.source_point.y);
            if (independent_training) {
                require(training_reads.size() == pair_training.size(), "Legacy read witnesses lost fitting order");
                std::ofstream ledger(root / "legacy-training-partition.csv");
                ledger << "region,query,source,target,kind,search_radius,forward_known,reverse_known,"
                          "forward_overlap,reverse_overlap,used_for_fitting,sentinel_equal,status\n";
                std::vector<CoupledDeformationObservation> retained;
                for (std::size_t i = 0; i < training_reads.size(); ++i) {
                    const auto &r = training_reads[i];
                    const auto &context = training_contexts[r.context];
                    const auto s = context.source, t = context.target;
                    const auto *sf = context.fields[s] ? &*context.fields[s] : nullptr;
                    const auto *tf = context.fields[t] ? &*context.fields[t] : nullptr;
                    const auto forward = [&](Point2d p) {
                        return map_deformed_pair(context.relative, {images[s].width, images[s].height, sf},
                                                 {images[t].width, images[t].height, tf}, p);
                    };
                    const auto reverse = [&](Point2d p) {
                        return map_deformed_pair(context.backward, {images[t].width, images[t].height, tf},
                                                 {images[s].width, images[s].height, sf}, p);
                    };
                    const auto reads = verification::audit_native_pair_reads(
                        *reserved, s, t, r.measured.source_point, r.measured.matched,
                        r.forward_offsets, r.reverse_offsets, r.search_radius, forward, reverse);
                    const bool known = reads.forward_known && reads.reverse_known;
                    const bool overlap = reads.forward_overlap || reads.reverse_overlap;
                    bool sentinel_equal = false;
                    if (reads.disjoint()) {
                        const std::array<Point2d, 1> point{r.measured.source_point};
                        NativeGeometryObservation poisoned;
                        if (r.kind == 1)
                            poisoned = measure_native_pair_points(perturbed[s], perturbed[t], context.relative,
                                                                  point, {}, sf, tf)[0];
                        else
                            poisoned = measure_native_border_points(
                                perturbed[s], perturbed[t], context.relative, point, {}, r.kind == 4 ? 5 : 12,
                                r.kind >= 3 ? NativeBorderSearch{16, false} : NativeBorderSearch{}, sf, tf)[0].point;
                        sentinel_equal = evidence(poisoned) == evidence(r.measured);
                        require(sentinel_equal, "Reserved heldout RGB leaked into a retained legacy training observation");
                        ++legacy_sentinel_compared;
                        retained.push_back(pair_training[i]);
                    } else {
                        legacy_training_unknown += !known;
                        legacy_training_overlap += known && overlap;
                    }
                    ledger << r.region << ',' << r.query << ',' << s << ',' << t << ',' << r.kind << ','
                           << r.search_radius << ',' << reads.forward_known << ',' << reads.reverse_known << ','
                           << reads.forward_overlap << ',' << reads.reverse_overlap << ',' << reads.disjoint() << ','
                           << sentinel_equal << ',' << (reads.disjoint() ? "independent_legacy_training" :
                               known ? "reserved_heldout_read_overlap" : "unproved_read_footprint") << '\n';
                }
                finish(ledger);
                pair_training = std::move(retained);
                original_training_points = pair_training.size();
                std::cout << "Legacy full-read partition retained " << original_training_points << '/'
                          << original_training_candidates << "; overlap " << legacy_training_overlap
                          << "; unproved " << legacy_training_unknown << std::endl;
            }
            using CornerCells=std::vector<std::vector<Keypoint>>;
            std::vector<CornerCells> corners_by_frame;
            if(independent_training) {
                const HarrisConfig harris_config;
                NmsConfig nms_config;nms_config.border=std::max(nms_config.border,harris_support_border(harris_config));
                corners_by_frame.resize(images.size(),CornerCells(grid_columns*grid_rows));
                std::ofstream feature_ledger(root/"native-harris-grid.csv");
                feature_ledger<<"frame,cell,eligible_corners,best_x,best_y,best_response\n";
                for(std::size_t f=0;f<images.size();++f) {
                    auto gray=to_grayscale(images[f]),poisoned_gray=to_grayscale(perturbed[f]);
                    if(reserved->count(f))for(std::size_t y=0;y<images[f].height;++y)for(std::size_t x=0;x<images[f].width;++x)
                        if(reserved->reserved_pixel(f,x,y))gray.pixels()[y*images[f].width+x]=poisoned_gray.pixels()[y*images[f].width+x]=.5f;
                    require(std::equal(gray.pixels().begin(),gray.pixels().end(),poisoned_gray.pixels().begin()),
                            "Heldout RGB leaked into the Harris training candidate input");
                    auto response=harris_response(gray,harris_config);
                    if(reserved->count(f))for(std::size_t y=0;y<images[f].height;++y)for(std::size_t x=0;x<images[f].width;++x)
                        if(reserved->overlaps(f,{double(x),double(y)},harris_support_border(harris_config)))
                            response.response.pixels()[y*images[f].width+x]=0;
                    const auto maxima=suppress_nonmaxima(response.response,nms_config);
                    // Use the uncapped local-maxima map; cap spatially by
                    // cell, so a busy image corner cannot starve other cells.
                    for(std::size_t y=0;y<images[f].height;++y)for(std::size_t x=0;x<images[f].width;++x) {
                        if(!(maxima.local_maxima.pixels()[y*images[f].width+x]>0))continue;
                        const auto value=response.response.pixels()[y*images[f].width+x];
                        const auto cell=std::min(grid_rows-1,y*grid_rows/images[f].height)*grid_columns+
                                        std::min(grid_columns-1,x*grid_columns/images[f].width);
                        corners_by_frame[f][cell].push_back({x,y,value});++harris_grid_corners;
                    }
                    for(std::size_t cell=0;cell<corners_by_frame[f].size();++cell) {
                        auto &points=corners_by_frame[f][cell];
                        std::sort(points.begin(),points.end(),[](const auto &a,const auto &b){
                            if(a.response!=b.response)return a.response>b.response;
                            return std::tie(a.y,a.x)<std::tie(b.y,b.x);
                        });
                        const auto best=points.empty()?Keypoint{}:points.front();
                        feature_ledger<<f<<','<<cell<<','<<points.size()<<','<<best.x<<','<<best.y<<','<<best.response<<'\n';
                    }
                }
                finish(feature_ledger);
            }
            std::vector<std::size_t> anchor_edges(edges.size());
            for(std::size_t e=0;e<edges.size();++e) {
                require(index(edges[e][0])==e,"Native anchor edge order changed");
                const auto s=index(edges[e][1]),t=index(edges[e][2]);
                require(s<images.size() && t<images.size() && s!=t,"Native anchor frame slot changed");
                const auto inv=invert_homography(poses[t]);const auto relative=inv?multiply_homographies(*inv,poses[s]):std::nullopt;
                const auto backward=relative?invert_homography(*relative):std::nullopt;
                require(relative && backward,"Native anchor relative pose is singular");
                const auto *sf=baseline_fields[s]?&*baseline_fields[s]:nullptr;
                const auto *tf=baseline_fields[t]?&*baseline_fields[t]:nullptr;
                const auto forward=[&](Point2d p){return map_deformed_pair(*relative,{images[s].width,images[s].height,sf},
                    {images[t].width,images[t].height,tf},p);};
                const auto reverse=[&](Point2d p){return map_deformed_pair(*backward,{images[t].width,images[t].height,tf},
                    {images[s].width,images[s].height,sf},p);};
                std::vector<const std::vector<std::string>*> records;
                std::vector<Point2d> points;
                const auto record=[&](const auto &r,const NativeGeometryObservation &o,bool accepted,std::string_view status) {
                    attempts<<e<<','<<r[1]<<','<<s<<','<<t<<','<<r[2]<<','<<r[3]<<','<<o.matched.x<<','<<o.matched.y<<','
                            <<o.match_valid<<','<<accepted<<','<<o.best_distance<<','<<o.roundtrip<<','<<status<<'\n';
                };
                for(const auto &r:claims)if(index(r[0])==e) {
                    const Point2d p{number(r[2]),number(r[3])};
                    require(p.x>=0 && p.y>=0 && p.x<images[s].width && p.y<images[s].height,"Native raw query is outside acquired source");
                    if(!independent_training && (std::size_t(p.x/32)+std::size_t(p.y/32))%2!=0) {record(r,{},false,"unused_source_checker");continue;}
                    if(!seen.emplace(s,t,p.x,p.y).second) {record(r,{},false,"duplicate_fitting_location");continue;}
                    bool overlap=false;
                    const bool known=verification::visit_native_direction_reads(s,t,p,native_offsets,
                        NativeImageGeometryConfig{}.search_radius,forward,
                        [&](auto f,auto q,auto radius){overlap|=reserved->overlaps(f,q,radius);});
                    if(!known || overlap) {record(r,{},false,known?"heldout_forward_read_overlap":"unproved_forward_read_footprint");continue;}
                    records.push_back(&r);points.push_back(p);
                }
                const auto measured=measure_native_pair_points(images[s],images[t],*relative,points,{},sf,tf);
                const auto poisoned=measure_native_pair_points(perturbed[s],perturbed[t],*relative,points,{},sf,tf);
                const auto admitted=[&](const NativeGeometryObservation &o) {
                    if(!o.match_valid)return false;
                    bool overlap=false;
                    const bool known=verification::visit_native_direction_reads(t,s,o.matched,native_offsets,
                        NativeImageGeometryConfig{}.search_radius,reverse,
                        [&](auto f,auto q,auto radius){overlap|=reserved->overlaps(f,q,radius);});
                    return known&&!overlap;
                };
                std::vector<std::uint8_t> primary_accepted(points.size());
                for(std::size_t i=0;i<points.size();++i) {
                    const auto &o=measured[i];const auto &r=*records[i];
                    const bool original_admitted=admitted(o),poisoned_admitted=admitted(poisoned[i]);
                    require(original_admitted==poisoned_admitted,"Heldout RGB leaked into new anchor admission");
                    ++sentinel_candidates;
                    if(original_admitted) {
                        require(evidence(o)==evidence(poisoned[i]),"Heldout RGB leaked into an admitted native measurement");
                        ++sentinel_accepted;
                    }
                    if(!o.match_valid) {record(r,o,false,o.status);continue;}
                    bool overlap=false;
                    const auto known=verification::visit_native_direction_reads(t,s,o.matched,native_offsets,
                        NativeImageGeometryConfig{}.search_radius,reverse,
                        [&](auto f,auto q,auto radius){overlap|=reserved->overlaps(f,q,radius);});
                    if(!known || overlap) {record(r,o,false,known?"heldout_reverse_read_overlap":"unproved_reverse_read_footprint");continue;}
                    pair_training.push_back({s,t,points[i],o.matched});++native_anchors;++anchor_edges[e];
                    primary_accepted[i]=1;
                    record(r,o,true,"native_training_anchor");
                    anchors<<e<<','<<r[1]<<','<<s<<','<<t<<','<<points[i].x<<','<<points[i].y<<','<<o.matched.x<<','<<o.matched.y<<'\n';
                }
                if (independent_training) {
                    std::vector<std::size_t> rescue_indices;
                    std::vector<Point2d> rescue_points;
                    for (std::size_t i=0;i<points.size();++i) if (!primary_accepted[i]) {
                        bool overlap=false;
                        const auto known=verification::visit_native_direction_reads(s,t,points[i],native_offsets,16,
                            forward,[&](auto f,auto p,auto radius){overlap|=reserved->overlaps(f,p,radius);});
                        if (!known || overlap) {
                            broad_attempts << e << ',' << (*records[i])[1] << ',' << s << ',' << t << ','
                                << points[i].x << ',' << points[i].y << ",0,0,0,0,"
                                << (known ? "reserved_forward_read_overlap" : "unproved_forward_reads") << '\n';
                        } else {rescue_indices.push_back(i);rescue_points.push_back(points[i]);}
                    }
                    if (!rescue_points.empty()) {
                        const auto wider=measure_native_border_points(images[s],images[t],*relative,rescue_points,
                            {},5,{16,false},sf,tf);
                        const auto poisoned_wider=measure_native_border_points(perturbed[s],perturbed[t],*relative,
                            rescue_points,{},5,{16,false},sf,tf);
                        const auto wider_admitted=[&](const NativeBorderObservation &o) {
                            return o.point.match_valid && verification::audit_native_pair_reads(*reserved,s,t,
                                o.point.source_point,o.point.matched,o.forward_offsets,o.reverse_offsets,
                                o.fitting_search_radius,forward,reverse).disjoint();
                        };
                        for(std::size_t j=0;j<wider.size();++j) {
                            const auto i=rescue_indices[j];const auto &r=*records[i];const auto &o=wider[j].point;
                            const bool accepted=wider_admitted(wider[j]);++broad_candidates;
                            require(accepted==wider_admitted(poisoned_wider[j]),"Heldout pixels changed broad-search admission");
                            if(accepted) {
                                require(evidence(o)==evidence(poisoned_wider[j].point),"Heldout pixels leaked into broad native fitting");
                                pair_training.push_back({s,t,rescue_points[j],o.matched});
                                ++native_anchors;++anchor_edges[e];++broad_anchors;
                                anchors<<e<<','<<r[1]<<','<<s<<','<<t<<','<<rescue_points[j].x<<','<<rescue_points[j].y
                                       <<','<<o.matched.x<<','<<o.matched.y<<'\n';
                            }
                            broad_attempts<<e<<','<<r[1]<<','<<s<<','<<t<<','<<rescue_points[j].x<<','<<rescue_points[j].y
                                <<','<<o.matched.x<<','<<o.matched.y<<','<<o.match_valid<<','<<accepted<<','
                                <<(accepted?"independent_broad_training":o.match_valid?"reserved_reverse_read_overlap":o.status)<<'\n';
                        }
                    }
                    // A fixed whole-image grid supplements detector locations.
                    // Its geometry/work budget is chosen before RGB matching;
                    // no heldout residual selects a cell, radius or threshold.
                    require(original_training_points+claims.size()+edges.size()*grid_columns*grid_rows<=4096,
                            "Independent grid cohort cannot fit its predeclared work budget");
                    std::vector<std::size_t> cells;
                    std::vector<Point2d> grid_points;
                    const auto grid_record=[&](std::size_t cell,Point2d p,const NativeGeometryObservation &o,
                                                std::size_t radius,bool accepted,std::string_view status) {
                        grid_attempts<<e<<','<<cell<<','<<s<<','<<t<<','<<p.x<<','<<p.y<<','<<o.matched.x<<','
                            <<o.matched.y<<','<<radius<<','<<o.match_valid<<','<<accepted<<','<<status<<'\n';
                    };
                    for(std::size_t y=0;y<grid_rows;++y)for(std::size_t x=0;x<grid_columns;++x) {
                        const auto cell=y*grid_columns+x;
                        std::optional<Point2d> selected;
                        for(const auto &corner:corners_by_frame[s][cell]) {
                            const Point2d p{double(corner.x),double(corner.y)};
                            if(seen.contains(Location{s,t,p.x,p.y}))continue;
                            bool overlap=false;
                            const auto known=verification::visit_native_direction_reads(s,t,p,native_offsets,4,
                                forward,[&](auto f,auto q,auto radius){overlap|=reserved->overlaps(f,q,radius);});
                            if(known&&!overlap){selected=p;break;}
                        }
                        if(!selected) {
                            grid_record(cell,{(x+.5)*images[s].width/grid_columns-.5,(y+.5)*images[s].height/grid_rows-.5},
                                        {},4,false,"no_eligible_independent_harris_corner");continue;
                        }
                        seen.emplace(s,t,selected->x,selected->y);cells.push_back(cell);grid_points.push_back(*selected);
                    }
                    if(!grid_points.empty()) {
                        const auto measurements=measure_native_pair_points(images[s],images[t],*relative,grid_points,{},sf,tf);
                        const auto poisoned_grid=measure_native_pair_points(perturbed[s],perturbed[t],*relative,grid_points,{},sf,tf);
                        const auto safe=[&](const NativeGeometryObservation &o) {
                            return o.match_valid && verification::audit_native_pair_reads(*reserved,s,t,
                                o.source_point,o.matched,native_offsets,native_offsets,4,forward,reverse).disjoint();
                        };
                        for(std::size_t j=0;j<grid_points.size();++j) {
                            const auto p=grid_points[j];const auto &o=measurements[j];++grid_candidates;
                            bool accepted=safe(o);
                            require(accepted==safe(poisoned_grid[j]),"Heldout RGB changed native grid admission");
                            if(accepted)require(evidence(o)==evidence(poisoned_grid[j]),"Heldout RGB leaked into grid training");
                            grid_record(cells[j],p,o,4,accepted,accepted?"independent_native_grid":o.match_valid?"reserved_reverse_read_overlap":o.status);
                            NativeGeometryObservation chosen=o;
                            if(!accepted) {
                                bool overlap=false;
                                const auto known=verification::visit_native_direction_reads(s,t,p,native_offsets,16,
                                    forward,[&](auto f,auto q,auto radius){overlap|=reserved->overlaps(f,q,radius);});
                                if(known&&!overlap) {
                                    const std::array<Point2d,1> one{p};
                                    const auto wide=measure_native_border_points(images[s],images[t],*relative,one,{},5,{16,false},sf,tf)[0];
                                    const auto poisoned_wide=measure_native_border_points(perturbed[s],perturbed[t],*relative,one,{},5,{16,false},sf,tf)[0];
                                    const auto safe_wide=[&](const NativeBorderObservation &w) {
                                        return w.point.match_valid && verification::audit_native_pair_reads(*reserved,s,t,w.point.source_point,
                                            w.point.matched,w.forward_offsets,w.reverse_offsets,w.fitting_search_radius,forward,reverse).disjoint();
                                    };
                                    accepted=safe_wide(wide);
                                    require(accepted==safe_wide(poisoned_wide),"Heldout RGB changed broad grid admission");
                                    if(accepted)require(evidence(wide.point)==evidence(poisoned_wide.point),"Heldout RGB leaked into broad grid training");
                                    chosen=wide.point;
                                    grid_record(cells[j],p,chosen,16,accepted,accepted?"independent_broad_grid":chosen.match_valid?"reserved_reverse_read_overlap":chosen.status);
                                } else grid_record(cells[j],p,{},16,false,known?"reserved_forward_read_overlap":"unproved_forward_reads");
                            }
                            if(accepted) {
                                pair_training.push_back({s,t,p,chosen.matched});++native_anchors;++anchor_edges[e];++grid_anchors;
                                anchors<<e<<','<<claims.size()+cells[j]<<','<<s<<','<<t<<','<<p.x<<','<<p.y<<','<<chosen.matched.x<<','<<chosen.matched.y<<'\n';
                            }
                        }
                    }
                }
                std::cout<<"Native all-frame anchors edge "<<e+1<<'/'<<edges.size()<<" measured "<<points.size()<<" accepted "<<anchor_edges[e]<<std::endl;
            }
            finish(attempts);finish(anchors);finish(broad_attempts);finish(grid_attempts);
            std::ofstream partition(root/"native-anchor-partition.json");
            partition<<"{\"original_heldout_rows_reserved\":"<<reserved_rows<<",\"original_training_points\":"<<original_training_candidates
                     <<",\"legacy_training_points_used\":"<<original_training_points
                     <<",\"legacy_training_read_overlap\":"<<legacy_training_overlap
                     <<",\"legacy_training_unproved_reads\":"<<legacy_training_unknown
                     <<",\"legacy_sentinel_measurements_compared\":"<<legacy_sentinel_compared
                     <<",\"native_training_anchors\":"<<native_anchors<<",\"new_anchor_reads_disjoint_from_original_holdout\":true"
                     <<",\"native_training_sampling_uses_full_pixel_reservation\":"<<(independent_training?"true":"false")
                     <<",\"broad_search_radius\":16,\"broad_candidates_compared\":"<<broad_candidates
                     <<",\"independent_broad_anchors\":"<<broad_anchors
                     <<",\"grid_columns\":"<<grid_columns<<",\"grid_rows\":"<<grid_rows
                     <<",\"grid_candidates_compared\":"<<grid_candidates<<",\"independent_grid_anchors\":"<<grid_anchors
                     <<",\"harris_grid_corners\":"<<harris_grid_corners<<",\"grid_query_policy\":\""
                     <<(independent_training?"harris_local_maxima_per_cell":"disabled")<<"\""
                     <<",\"harris_input_invariant_under_heldout_rgb_mutation\":"<<(independent_training?"true":"false")
                     <<",\"new_anchors_use_original_checker_partition\":"<<(independent_training?"false":"true")
                     <<",\"both_matching_directions_checked\":true,\"entire_search_windows_reserved\":true"
                     <<",\"mutated_heldout_rgb_bytes\":"<<mutated_rgb_bytes
                     <<",\"sentinel_candidates_compared\":"<<sentinel_candidates<<",\"sentinel_accepted_compared\":"<<sentinel_accepted
                     <<",\"new_training_unchanged_by_heldout_rgb_mutation\":true,\"heldout_reader_negative_control_changed\":true"
                     <<",\"legacy_training_independence_proved\":"<<(independent_training?"true":"false")
                     <<",\"measurement_independence_conditioned_on_frozen_geometry\":true"
                     <<",\"initial_model_training_independence_proved\":false,\"independent_scene_test\":false"
                     <<",\"excluded_legacy_rows_preserved_in_diagnostics\":true,\"raw_descriptor_targets_used_for_fitting\":false,\"thresholds_changed\":false}\n";
            finish(partition);
            for(const auto &row:inputs)require(verification::file_sha256(row[1])==row[2],"Native partition control modified an original photograph");
        }
        if (audit_training_only) {
            require(independent_training, "Training audit requires the full independent-read policy");
            std::ofstream audit(root / "training-audit.json");
            audit << "{\"processing_completed\":true,\"legacy_candidates\":" << original_training_candidates
                  << ",\"legacy_used\":" << original_training_points << ",\"native_anchors\":" << native_anchors
                  << ",\"heldout_points\":" << heldout.size()
                  << ",\"fitting_executed\":false,\"original_rgb_modified\":false,\"thresholds_changed\":false,"
                     "\"measurement_independence_conditioned_on_frozen_geometry\":true,\"adopted\":false}\n";
            finish(audit);
            std::cout << "Independent native training audit complete; fitting not executed" << std::endl;
            return;
        }
        std::vector<CoupledDeformationFrame> frames;
        std::optional<std::size_t> reference;
        for (std::size_t f = 0; f < images.size(); ++f) {
            frames.push_back({images[f].width, images[f].height, poses[f], camera_only?std::optional<LocalDeformation>{}:baseline_fields[f]});
            bool identity = poses[f][8] != 0;
            for (std::size_t k = 0; k < 9 && identity; ++k)
                identity = std::abs(poses[f][k] / poses[f][8] - identity_homography[k]) < 1e-12;
            if (identity) {
                require(!reference, "Joint frozen reference is ambiguous");
                reference = f;
            }
        }
        require(bool(reference), "Joint frozen reference is absent");
        CoupledDeformationConfig fitting_config;fitting_config.refine_global_poses=refine_camera_poses;
        fitting_config.refine_local_fields=!camera_only;
        std::optional<AdaptiveNativeRefinement> adaptive;
        CoupledDeformationRefinement refined;
        if (adaptive_native) {
            require(graph_anchors && refine_camera_poses && native_anchors >= 8,
                    "Hierarchical calibration needs the unchanged distributed native cohort");
            const auto all = std::span<const CoupledDeformationObservation>(pair_training);
            adaptive = refine_adaptive_native_geometry(frames, all.subspan(original_training_points),
                                                       all.first(original_training_points), *reference, fitting_config);
            refined = adaptive->model;
            std::ofstream hierarchy(root / "adaptive-refinement.json");
            hierarchy << std::setprecision(17) << "{\"status\":\"" << adaptive->status
                      << "\",\"available\":" << (adaptive->available ? "true" : "false")
                      << ",\"supported_camera_graph_connected\":" << (adaptive->supported_camera_graph_connected ? "true" : "false")
                      << ",\"global_calibration_points\":" << native_anchors
                      << ",\"dense_local_points\":" << original_training_points
                      << ",\"local_model_requested\":" << (adaptive->local_model_requested ? "true" : "false")
                      << ",\"global_camera_iterations\":" << adaptive->calibration.iterations
                      << ",\"global_initial_squared_error\":" << adaptive->calibration.initial_squared_error
                      << ",\"global_final_squared_error\":" << adaptive->calibration.final_squared_error
                      << ",\"local_candidates\":[";
            for (std::size_t f = 0; f < adaptive->local_candidates.size(); ++f)
                hierarchy << (f ? "," : "") << unsigned(adaptive->local_candidates[f]);
            hierarchy << "],\"dense_local_queries_steer_global_calibration\":false,\"validation_used_for_fitting\":false,"
                         "\"feature_count_blame_heuristic_used\":false,\"thresholds_changed\":false,\"adopted\":false}\n";
            finish(hierarchy);
            std::ofstream residuals(root / "adaptive-camera-residuals.csv");
            residuals << std::setprecision(17) << "source,target,points,median,p95,local_required\n";
            for (const auto &p : adaptive->camera_residuals)
                residuals << p.source << ',' << p.target << ',' << p.points << ',' << p.median << ',' << p.p95
                          << ',' << p.local_required << '\n';
            finish(residuals);
        } else {
            refined = refine_coupled_deformations(frames, pair_training, *reference,fitting_config);
        }
        const bool poses_changed=refined.proposed_poses.size()==poses.size() &&
            !std::equal(poses.begin(),poses.end(),refined.proposed_poses.begin());
        std::ofstream unproved(root/"coupled-last-joint-unproved.csv");
        unproved<<std::setprecision(17)<<"frame,control,u,v,du,dv\n";
        require(refined.last_joint_unproved_coefficients.empty() || refined.last_joint_unproved_coefficients.size()==frames.size(),
                "Full-step diagnostics lost a frame slot");
        for(std::size_t f=0;f<refined.last_joint_unproved_coefficients.size();++f)
            for(std::size_t k=0;k<refined.last_joint_unproved_coefficients[f].size();++k) {
                const auto p=refined.proposed[f]->centres[k],c=refined.last_joint_unproved_coefficients[f][k];
                unproved<<f<<','<<k<<','<<p.x<<','<<p.y<<','<<c.x<<','<<c.y<<'\n';
            }
        finish(unproved);
        std::ofstream trace(root / "coupled-training-steps.csv");
        trace << std::setprecision(17)
              << "iteration,amount,squared_error,objective,maximum_lipschitz_bound,sweep,frozen_frames,frozen_pose_frames\n";
        for (std::size_t i = 0; i < refined.steps.size(); ++i) {
            const auto &step = refined.steps[i];
            trace << i << ',' << step.amount << ',' << step.squared_error << ',' << step.objective << ','
                  << step.maximum_lipschitz_bound << ',' << step.sweep << ',' << step.frozen_frames << ',' << step.frozen_pose_frames << '\n';
        }
        finish(trace);
        std::ofstream grids(root / "coupled-basis-grid.csv");
        grids << "frame,columns,rows,prior_controls,proposed_controls\n";
        for (std::size_t f = 0; f < refined.basis_grids.size(); ++f)
            grids << f << ',' << refined.basis_grids[f][0] << ',' << refined.basis_grids[f][1] << ','
                  << (baseline_fields[f] ? baseline_fields[f]->centres.size() : 0) << ','
                  << (refined.proposed.empty() || !refined.proposed[f] ? 0
                                                                       : refined.proposed[f]->centres.size())
                  << '\n';
        finish(grids);
        bool passed = false;
        if (adaptive ? adaptive->available : refined.available) {
            std::ofstream meta(root / "deformation-frames.csv"),
                coefficients(root / "deformation-coefficients.csv");
            meta << std::setprecision(17) << "frame,controls,radius,lipschitz_bound,bound_x,bound_y\n";
            coefficients << std::setprecision(17) << "frame,control,u,v,du,dv\n";
            for (std::size_t f = 0; f < refined.proposed.size(); ++f) {
                if (!refined.proposed[f]) {
                    meta << f << ",0,0,0,0,0\n";
                    continue;
                }
                const auto &d = *refined.proposed[f];
                meta << f << ',' << d.centres.size() << ',' << d.radius << ',' << d.lipschitz_bound << ','
                     << d.displacement_bound.x << ',' << d.displacement_bound.y << '\n';
                for (std::size_t k = 0; k < d.centres.size(); ++k)
                    coefficients << f << ',' << k << ',' << d.centres[k].x << ',' << d.centres[k].y << ','
                                 << d.coefficients[k].x << ',' << d.coefficients[k].y << '\n';
            }
            finish(meta);
            finish(coefficients);
            if(refine_camera_poses) {
                std::ofstream camera_file(root/"candidate-poses.csv");
                camera_file<<std::setprecision(17)<<"frame,h0,h1,h2,h3,h4,h5,h6,h7,h8\n";
                for(std::size_t f=0;f<refined.proposed_poses.size();++f) {
                    camera_file<<f;for(auto value:refined.proposed_poses[f])camera_file<<','<<value;camera_file<<'\n';
                }
                finish(camera_file);
            }
            const auto inv = invert_homography(poses[*target]);
            const auto relative = inv ? multiply_homographies(*inv, poses[measurement_source]) : std::nullopt;
            require(relative && refined.proposed.size()==images.size(),"Joint proposal lost its measured source slots");
            LocalDeformation identity{.25,0,{},{{.5,.5}},{{0,0}}};
            require(certify_local_deformation(identity),"Identity proposal fallback is not certified");
            const auto &source_field=refined.proposed[measurement_source]?*refined.proposed[measurement_source]:identity;
            const auto folder = root / "joint-guard";
            fs::create_directory(folder);
            passed = compose_local_candidate(
                input, folder, images, poses, measurement_source, source_field,
                heldout, *relative, region_sizes, true, PixelSupport::complete_pixels, baseline_fields, {},
                heldout_targets, measurement_source, refined.proposed,
                refine_camera_poses?std::span<const Homography>(refined.proposed_poses):std::span<const Homography>{});
        }
        std::ofstream summary(root / "coupled-refinement.json");
        summary << std::setprecision(17) << "{\"status\":\"" << refined.status
                << "\",\"available\":" << (refined.available ? "true" : "false")
                << ",\"iterations\":" << refined.iterations << ",\"unknowns\":" << refined.unknowns
                << ",\"sweeps\":" << refined.sweeps << ",\"linear_solves\":" << refined.linear_solves
                << ",\"optimization_status\":\"" << refined.optimization_status << "\""
                << ",\"training_points\":" << pair_training.size() << ",\"heldout_points\":" << heldout.size()
                << ",\"native_graph_anchors\":" << native_anchors
                << ",\"legacy_training_candidates\":" << original_training_candidates
                << ",\"legacy_training_used\":" << original_training_points
                << ",\"full_read_training_partition_enforced\":" << (independent_training?"true":"false")
                << ",\"fitting_metric\":\"symmetric_original_pixel_reprojection\""
                << ",\"local_prior\":\"native_kernel_space_norm\""
                << ",\"local_fields_estimated\":" << (camera_only?"false":"true")
                << ",\"initial_squared_error\":" << refined.initial_squared_error
                << ",\"final_squared_error\":" << refined.final_squared_error
                << ",\"initial_objective\":" << refined.initial_objective
                << ",\"final_objective\":" << refined.final_objective
                << ",\"geometry_guards_passed\":" << (passed ? "true" : "false")
                << ",\"reference_used_for_fitting\":false,\"validation_used_for_fitting\":false,\"thresholds_"
                   "changed\":false,\"poses_changed\":" << (poses_changed?"true":"false")
                << ",\"global_pose_refinement_enabled\":" << (refine_camera_poses?"true":"false")
                << ",\"adopted\":false,\"final_panorama_written\":false}\n";
        finish(summary);
        std::cout << "joint geometry guard " << passed << " training " << pair_training.size() << " heldout "
                  << heldout.size() << '\n';
        return;
    }
    require(training.size() >= 8 && training.size() <= (frozen_basis ? 4096U : 128U) &&
                (frozen_basis || first_training.size() >= 8),
            "Pooled fitting cannot truncate or fabricate local controls");
    LocalDeformationFit prior, fit;
    if (frozen_basis) {
        prior.available = true;
        if (baseline_fields[variable])
            prior.proposed = *baseline_fields[variable];
        else {
            require(opposite_field, "Fixed-basis refinement needs an existing source field");
            prior.proposed.radius =
                baseline_fields[measurement_source] ? baseline_fields[measurement_source]->radius : .25;
            std::array<bool, 32 * 24> occupied{};
            for (const auto &p : training)
                occupied[std::min<std::size_t>(23, std::size_t(p.point.y * 24)) * 32 +
                         std::min<std::size_t>(31, std::size_t(p.point.x * 32))] = true;
            for (std::size_t i = 0; i < occupied.size(); ++i)
                if (occupied[i]) {
                    prior.proposed.centres.push_back({(i % 32 + .5) / 32, (i / 32 + .5) / 24});
                    prior.proposed.coefficients.push_back({0, 0});
                }
            require(prior.proposed.centres.size() <= 128 && certify_local_deformation(prior.proposed),
                    "New opposite-frame basis exceeds the geometric budget");
        }
        const auto refined = observed_basis ? refine_local_deformation_observed_grid(prior.proposed, training)
                                            : refine_local_deformation_basis(prior.proposed, training);
        fit.available = refined.available;
        fit.proposed = refined.proposed;
        fit.status = refined.status;
        fit.fitting_residuals = refined.fitting_residuals;
        std::ofstream frame_meta(root / "full-step-frame.csv");
        frame_meta << std::setprecision(17) << "frame,radius\n"
                   << variable << ',' << refined.proposed.radius << '\n';
        finish(frame_meta);
        std::ofstream full_step(root / "full-step-fit-unproved.csv");
        full_step << std::setprecision(17) << "control,u,v,du,dv\n";
        require(refined.full_step_coefficients.empty() ||
                    refined.full_step_coefficients.size() == refined.proposed.centres.size(),
                "Unscaled refinement diagnostics lost their fixed basis");
        for (std::size_t i = 0; i < refined.full_step_coefficients.size(); ++i)
            full_step << i << ',' << refined.proposed.centres[i].x << ',' << refined.proposed.centres[i].y
                      << ',' << refined.full_step_coefficients[i].x << ','
                      << refined.full_step_coefficients[i].y << '\n';
        finish(full_step);
        if (!refined.full_step_coefficients.empty()) {
            // Diagnostic sampling ONLY: never a certificate or step-selection
            // input. Retain the raw fit so a failed bound can be investigated.
            const auto &centres = refined.proposed.centres;
            const auto radius = refined.proposed.radius;
            double left = centres[0].x - radius, right = centres[0].x + radius;
            double top = centres[0].y - radius, bottom = centres[0].y + radius;
            for (auto p : centres) {
                left = std::min(left, p.x - radius);
                right = std::max(right, p.x + radius);
                top = std::min(top, p.y - radius);
                bottom = std::max(bottom, p.y + radius);
            }
            double largest = 0, minimum_determinant = 1;
            Point2d maximum_at{}, minimum_at{};
            for (unsigned y = 0; y <= 96; ++y)
                for (unsigned x = 0; x <= 128; ++x) {
                    const Point2d p{left + (right - left) * x / 128, top + (bottom - top) * y / 96};
                    double a = 0, b = 0, c = 0, d = 0;
                    for (std::size_t i = 0; i < centres.size(); ++i) {
                        const auto dx = p.x - centres[i].x, dy = p.y - centres[i].y;
                        const auto r = std::hypot(dx, dy) / radius;
                        if (r >= 1)
                            continue;
                        const auto gradient = -20 * std::pow(1 - r, 3) / (radius * radius);
                        const auto coefficient = refined.full_step_coefficients[i];
                        a += coefficient.x * gradient * dx;
                        b += coefficient.x * gradient * dy;
                        c += coefficient.y * gradient * dx;
                        d += coefficient.y * gradient * dy;
                    }
                    const auto norm = .5 * (std::hypot(a + d, c - b) + std::hypot(a - d, c + b));
                    const auto determinant = (1 + a) * (1 + d) - b * c;
                    if (norm > largest) {
                        largest = norm;
                        maximum_at = p;
                    }
                    if (determinant < minimum_determinant) {
                        minimum_determinant = determinant;
                        minimum_at = p;
                    }
                }
            std::ofstream diagnostic(root / "full-step-jacobian-diagnostic.json");
            diagnostic << std::setprecision(17)
                       << "{\"samples\":12513,\"sampled_maximum_displacement_derivative\":" << largest
                       << ",\"maximum_at_u\":" << maximum_at.x << ",\"maximum_at_v\":" << maximum_at.y
                       << ",\"sampled_minimum_map_determinant\":" << minimum_determinant
                       << ",\"minimum_at_u\":" << minimum_at.x << ",\"minimum_at_v\":" << minimum_at.y
                       << ",\"sampling_is_a_certificate\":false,\"used_for_step_selection\":false}\n";
            finish(diagnostic);
        }
        std::ofstream summary(root / "fixed-basis-refinement.json");
        summary << std::setprecision(17) << "{\"status\":\"" << refined.status << "\",\"source\":" << variable
                << ",\"target\":" << (opposite_field ? measurement_source : *target)
                << ",\"measurement_source\":" << measurement_source
                << ",\"opposite_field\":" << (opposite_field ? "true" : "false")
                << ",\"available\":" << (refined.available ? "true" : "false")
                << ",\"geometric_step\":" << refined.amount << ",\"training_points\":" << training.size()
                << ",\"heldout_points\":" << heldout.size() << ",\"retained_regions\":" << region_sizes.size()
                << ",\"basis_centres\":" << prior.proposed.centres.size()
                << ",\"added_grid_centres\":" << refined.added_centres
                << ",\"prior_centres_moved\":false,\"observed_grid_basis\":"
                << (observed_basis ? "true" : "false")
                << ",\"radius_changed\":false,\"thresholds_changed\":false,"
                   "\"reference_used_for_fitting\":false,\"validation_used_for_fitting\":false"
                << ",\"initial_squared_error\":" << refined.initial_squared_error
                << ",\"final_squared_error\":" << refined.final_squared_error
                << ",\"full_step_derivative_bound\":" << refined.full_step_derivative_bound
                << ",\"lipschitz_bound\":" << refined.proposed.lipschitz_bound << ",\"adopted\":false}\n";
        finish(summary);
        if (!refined.available)
            return;
    } else {
        prior = fit_local_deformation(incremental ? previous_training : first_training, .25);
        fit = smooth_basis ? fit_local_deformation_basis(training, basis, .25)
                           : fit_local_deformation(training, .25);
    }
    if (incremental) {
        require(smooth_basis && basis.size() == 2 && prior.available,
                "Incremental local fit lost its frozen basis");
        std::vector<LocalDisplacement> residuals;
        for (auto p : training) {
            const auto base = local_displacement(prior.proposed, p.point);
            residuals.push_back({p.point, {p.displacement.x - base.x, p.displacement.y - base.y}});
        }
        const auto correction = fit_local_deformation_basis(residuals, std::span(basis).first(1), .25);
        require(correction.available, "Incremental local correction lacks an analytic certificate");
        fit.proposed = prior.proposed;
        fit.proposed.centres.insert(fit.proposed.centres.end(), correction.proposed.centres.begin(),
                                    correction.proposed.centres.end());
        fit.proposed.coefficients.insert(fit.proposed.coefficients.end(),
                                         correction.proposed.coefficients.begin(),
                                         correction.proposed.coefficients.end());
        fit.available = certify_local_deformation(fit.proposed);
        if (fit.available)
            (void)local_displacement(fit.proposed, {.5, .5});
    }
    require(fit.available && prior.available, "Pooled proposal lacks an analytic no-fold certificate");
    const auto inv = invert_homography(poses[*target]);
    const auto relative = multiply_homographies(*inv, poses[*source]);
    require(bool(relative), "Pooled baseline is singular");
    const auto support = complete_pixels ? PixelSupport::complete_pixels : PixelSupport::sample_centres;
    if (unchanged_geometry) {
        const std::array<LocalDisplacement, 1> zero{{{{.5, .5}, {0, 0}}}};
        const auto identity = fit_local_deformation(zero, .25);
        const auto folder = root / "unchanged-geometry";
        fs::create_directory(folder);
        (void)compose_local_candidate(input, folder, images, poses, *source, identity.proposed, heldout,
                                      *relative, region_sizes, false, support,{},*target);
        return;
    }
    std::ofstream steps(root / "trust-region.csv");
    steps << "amount,controls,lipschitz_bound,geometry_guard_passed\n";
    bool accepted = false;
    for (double amount = 1; amount >= (frozen_basis ? 1. : 1. / 1024); amount *= .5) {
        const auto candidate = observed_basis
                                   ? fit.proposed
                                   : interpolate_local_deformations(prior.proposed, fit.proposed, amount);
        const auto folder = root / ("step-" + std::to_string(amount));
        fs::create_directory(folder);
        const bool passed = compose_local_candidate(input, folder, images, poses, variable, candidate,
                                                    heldout, *relative, region_sizes, true, support,
                                                    baseline_fields, {}, heldout_targets, measurement_source);
        steps << std::setprecision(17) << amount << ',' << candidate.centres.size() << ','
              << candidate.lipschitz_bound << ',' << passed << '\n';
        finish(steps);
        if (!passed)
            continue;
        accepted = true;
        if (frozen_basis) {
            require(verification::json_root_flag(text_file(input / "working/geometry.json"),
                                                 "initial_graph_supported"),
                    "Current-field rendering cannot bypass the initial graph gate");
            auto fields = baseline_fields;
            fields[variable] = candidate;
            std::ofstream frame_file(root / "deformation-frames.csv"),
                coefficients(root / "deformation-coefficients.csv");
            frame_file << std::setprecision(17)
                       << "frame,controls,radius,lipschitz_bound,extent_u,extent_v\n";
            coefficients << std::setprecision(17) << "frame,control,u,v,du,dv\n";
            for (std::size_t f = 0; f < fields.size(); ++f) {
                const auto &d = fields[f];
                if (!d) {
                    frame_file << f << ",0,0,0,0,0\n";
                    continue;
                }
                frame_file << f << ',' << d->centres.size() << ',' << d->radius << ',' << d->lipschitz_bound
                           << ',' << d->displacement_bound.x << ',' << d->displacement_bound.y << '\n';
                for (std::size_t k = 0; k < d->centres.size(); ++k)
                    coefficients << f << ',' << k << ',' << d->centres[k].x << ',' << d->centres[k].y << ','
                                 << d->coefficients[k].x << ',' << d->coefficients[k].y << '\n';
            }
            finish(frame_file);
            finish(coefficients);
            SeriesPipelineResult geometry;
            geometry.geometry_supported = geometry.initial.graph.accepted = true;
            geometry.diagnostic_poses = poses;
            for (const auto &image : images)
                geometry.initial.frames.push_back({image.width, image.height});
            for (std::size_t f = 0; f < poses.size(); ++f) {
                bool identity = poses[f][8] != 0;
                for (std::size_t k = 0; k < 9 && identity; ++k)
                    identity = std::abs(poses[f][k] / poses[f][8] - identity_homography[k]) < 1e-12;
                if (identity)
                    geometry.initial.graph.reference = f;
            }
            for (const auto &r : csv(input / "working/edges.csv", 12)) {
                SeriesEdge e;
                e.source = index(r[1]);
                e.target = index(r[2]);
                e.mandatory_pair_gates_passed = index(r[3]);
                geometry.initial.edges.push_back(e);
                geometry.protected_edges.push_back(std::uint8_t(index(r[5])));
            }
            std::cout << "Geometry guards passed; remeasuring photometry for the changed field" << std::endl;
            SeriesPhotometryConfig configuration;
            const auto deformed_colour = estimate_series_photometry(images, geometry, configuration, fields);
            std::ofstream status(root / "photometry-summary.json");
            status << "{\"supported\":" << (deformed_colour.supported ? "true" : "false") << ",\"status\":\""
                   << deformed_colour.status << "\",\"final_panorama_written\":false}\n";
            finish(status);
            const auto independent = verification::reference_deformation::read(root, images.size());
            std::ofstream colour_state(root / "verification.json");
            colour_state << "{\"deformed_supported\":" << (deformed_colour.supported ? "true" : "false")
                         << ",\"working_rgb_equals_originals\":true,\"reference_geometry_loaded\":false,"
                            "\"local_field_coefficients_updated\":true,\"adopted\":false}\n";
            finish(colour_state);
            if (deformed_colour.supported) {
                std::ofstream maps(root / "accepted-colour-maps.csv");
                maps << std::setprecision(17) << "frame,gain_r,gain_g,gain_b,bias_r,bias_g,bias_b\n";
                const auto accepted_maps = supported_series_colour_maps(deformed_colour);
                for (std::size_t f = 0; f < accepted_maps.size(); ++f) {
                    maps << f;
                    for (auto x : accepted_maps[f].gain)
                        maps << ',' << x;
                    for (auto x : accepted_maps[f].bias)
                        maps << ',' << x;
                    maps << '\n';
                }
                finish(maps);
            }
            verification::compact_composition::run(root, images, geometry, deformed_colour, fields,
                                                   independent, true);
            break;
        }
        (void)compose_local_candidate(input, folder, images, poses, *source, candidate, heldout, *relative,
                                      region_sizes, false, support,{},*target);
        break;
    }
    std::cout << "pooled local geometry guard " << accepted << " controls " << training.size() << " heldout "
              << heldout.size() << '\n';
}
} // namespace
int main(int argc, char **argv) {
    try {
        const bool audit_training_only = argc > 1 && std::string_view(argv[argc-1]) == "--audit-training-only";
        if (audit_training_only) {
            --argc;
            require(argc > 3 && std::string_view(argv[3]) == "--refine-independent-native",
                    "The training-only audit needs --refine-independent-native");
        }
        if (argc == 2 && std::string_view(argv[1]) == "--self-test-local-holdout") {
            holdout_policy_controls();
            return 0;
        }
        if (argc >= 7 && (std::string_view(argv[3]) == "--refine-fixed-field" ||
                          std::string_view(argv[3]) == "--refine-observed-field" ||
                          std::string_view(argv[3]) == "--refine-coupled-fields" ||
                          std::string_view(argv[3]) == "--refine-coupled-graph" ||
                          std::string_view(argv[3]) == "--refine-native-bundle" ||
                          std::string_view(argv[3]) == "--refine-native-cameras" ||
                          std::string_view(argv[3]) == "--refine-adaptive-native" ||
                          std::string_view(argv[3]) == "--refine-independent-native" ||
                          std::string_view(argv[3]) == "--refine-opposite-field")) {
            const auto mode = std::string_view(argv[3]);
            const bool independent = mode == "--refine-independent-native";
            const bool adaptive = mode == "--refine-adaptive-native" || independent;
            const bool cameras_only = mode == "--refine-native-cameras";
            const bool cameras = mode == "--refine-native-bundle" || cameras_only || adaptive;
            const bool anchors = mode == "--refine-coupled-graph" || cameras;
            const bool coupled = mode == "--refine-coupled-fields" || anchors;
            compose_pooled(fs::canonical(argv[1]), fs::weakly_canonical(argv[2]),
                           std::span(argv + 5, std::size_t(argc - 5)), true, false, false, false,
                           fs::canonical(argv[4]), mode != "--refine-fixed-field",
                           mode == "--refine-opposite-field", coupled, anchors, cameras, cameras_only,
                           adaptive, independent, audit_training_only);
            return 0;
        }
        if (argc >= 6 && (std::string_view(argv[3]) == "--compose-pooled-native" ||
                          std::string_view(argv[3]) == "--compose-pooled-cells" ||
                          std::string_view(argv[3]) == "--compose-pooled-smooth" ||
                          std::string_view(argv[3]) == "--compose-pooled-increment" ||
                          std::string_view(argv[3]) == "--compose-unchanged-cells")) {
            compose_pooled(fs::canonical(argv[1]), fs::weakly_canonical(argv[2]),
                           std::span(argv + 4, std::size_t(argc - 4)),
                           std::string_view(argv[3]) != "--compose-pooled-native",
                           std::string_view(argv[3]) == "--compose-unchanged-cells",
                           std::string_view(argv[3]) == "--compose-pooled-smooth" ||
                               std::string_view(argv[3]) == "--compose-pooled-increment",
                           std::string_view(argv[3]) == "--compose-pooled-increment");
            return 0;
        }
        const bool bridge_inspection = argc == 5 && std::string_view(argv[3]) == "--inspect-bridges";
        const bool dense_queries = argc == 5 && std::string_view(argv[3]) == "--measure-dense-current-core";
        const bool interlaced_queries =
            argc == 5 && std::string_view(argv[3]) == "--measure-border-interlaced-current-core";
        const bool wide_queries =
            interlaced_queries ||
            (argc == 5 && std::string_view(argv[3]) == "--measure-border-wide-current-core");
        const bool border_queries =
            wide_queries || (argc == 5 && std::string_view(argv[3]) == "--measure-border-current-core");
        const bool measure_current = border_queries || dense_queries ||
                                     (argc == 5 && std::string_view(argv[3]) == "--measure-current-core");
        const bool compose_candidate = argc == 4 && std::string_view(argv[3]) == "--compose-native-local";
        const bool native_queries = compose_candidate || measure_current ||
                                    (argc == 4 && std::string_view(argv[3]) == "--fit-native-local");
        const bool fit = native_queries || (argc == 4 && std::string_view(argv[3]) == "--fit-local");
        require(argc == 3 || fit || bridge_inspection,
                "Usage: panorama_inspect_atlas_core FROZEN_NATIVE_RUN NEW_OUTPUT "
                "[--fit-local|--fit-native-local|--compose-native-local|--inspect-bridges COMPOSITION|"
                "--measure-border-interlaced-current-core COMPOSITION]");
        const auto input = fs::canonical(argv[1]), root = fs::weakly_canonical(argv[2]);
        require(!fs::exists(root), "Core inspection output must be new");
        const auto inputs = csv(input / "inputs.csv", 3);
        const auto poses = csv(input / "working/diagnostic-poses.csv", 10);
        const fs::path composition_context =
            bridge_inspection || measure_current ? fs::path(argv[4]) : input / "working/composition";
        const auto surface = csv(composition_context / "surface.csv", 8);
        require(inputs.size() >= 5 && inputs.size() <= 15 && poses.size() == inputs.size() &&
                    surface.size() == 1 && surface[0][0] == "planar",
                "Core inspection lost complete original planar source state");
        std::vector<std::array<std::size_t, 2>> locations;
        std::optional<std::array<std::size_t, 2>> repair_pair;
        if (fs::exists(composition_context / "atlas-constraint-core.csv")) {
            const auto core = csv(composition_context / "atlas-constraint-core.csv", 10 + inputs.size());
            for (const auto &e : core) {
                for (const auto offset : {0U, 4U}) {
                    const auto x = index(e[offset]), y = index(e[offset + 1]), w = index(e[offset + 2]),
                               h = index(e[offset + 3]);
                    require(w && h, "Empty causal contradiction cell");
                    if (fit)
                        require(w == 1 && h == 1,
                                "Refine coarse contradiction cells before fitting local geometry");
                    locations.push_back({x, y});
                    locations.push_back({x + w - 1, y + h - 1});
                }
                for (std::size_t a = 0; a < inputs.size(); ++a)
                    for (std::size_t b = 0; b < inputs.size(); ++b)
                        if (!repair_pair && a != b && (index(e[8]) & (1U << a)) &&
                            (index(e[9]) & (1U << b)) && !(index(e[10 + a]) & (1U << b)))
                            repair_pair = std::array<std::size_t, 2>{std::min(a, b), std::max(a, b)};
            }
        } else {
            const auto blockers = csv(composition_context / "atlas-blockers.csv", 5);
            for (const auto &p : blockers)
                locations.push_back({index(p[0]), index(p[1])});
            if (!blockers.empty())
                repair_pair = std::array<std::size_t, 2>{index(blockers[0][2]), index(blockers[0][3])};
        }
        require(!locations.empty() && repair_pair, "No causal local contradiction to inspect");
        const auto context_fields = read_fields(composition_context, inputs.size());
        if (fit && !measure_current)
            require(std::none_of(context_fields.begin(), context_fields.end(),
                                 [](const auto &d) { return d.has_value(); }),
                    "Previously repaired geometry needs pooled measured controls; do not replace it with a "
                    "new single-region fit");
        auto xmin = locations[0][0], xmax = xmin, ymin = locations[0][1], ymax = ymin;
        for (const auto &p : locations) {
            xmin = std::min(xmin, p[0]);
            xmax = std::max(xmax, p[0]);
            ymin = std::min(ymin, p[1]);
            ymax = std::max(ymax, p[1]);
        }
        const Point2d centre{number(surface[0][4]) + (xmin + xmax) / 2.,
                             number(surface[0][5]) + (ymin + ymax) / 2.};
        fs::create_directories(root);
        std::ofstream values(root / "aligned-original-samples.csv"), centres(root / "source-centres.csv");
        values << std::setprecision(17) << "frame,dx,dy,sx,sy,observed,linear_r,linear_g,linear_b\n";
        centres << std::setprecision(17) << "frame,world_x,world_y,source_x,source_y,observed\n";
        using namespace detail::raster;
        Canvas sheet(1500, 140 + 520 * ((inputs.size() + 2) / 3));
        sheet.rectangle(0, 0, 1500, 100, ink);
        sheet.text(20, 16, "SEAM CONTRADICTION / ESTIMATED GEOMETRY / ORIGINAL RGB", 3, white);
        sheet.text(20, 60, "DIAGNOSTIC ONLY / RED CROSS = FIXED CORE / BLACK = NO OBSERVATION", 2, white);
        constexpr std::size_t side = 129;
        std::vector<RgbImage> images;
        std::vector<Homography> estimated;
        for (std::size_t frame = 0; frame < inputs.size(); ++frame) {
            require(index(inputs[frame][0]) == frame && index(poses[frame][0]) == frame &&
                        verification::file_sha256(inputs[frame][1]) == inputs[frame][2],
                    "Frozen original identity changed");
            const fs::path path = inputs[frame][1];
            const auto image = path.extension() == ".ppm" ? verification::read_ppm(path) : read_rgb8(path);
            const auto bound = read_rgb8(input / "working" / ("F" + std::to_string(frame) + ".png"));
            require(
                image.width == bound.width && image.height == bound.height && image.pixels == bound.pixels,
                "Core inspector needs native-equal working coordinates; no enlarged working RGB permitted");
            Homography h;
            for (std::size_t k = 0; k < 9; ++k)
                h[k] = number(poses[frame][k + 1]);
            images.push_back(image);
            estimated.push_back(h);
            const auto inverse = invert_homography(h);
            require(bool(inverse), "Singular estimated source pose");
            auto source = project(*inverse, centre);
            if (source && context_fields[frame])
                source =
                    undeform_image_coordinate(&*context_fields[frame], image.width, image.height, *source);
            require(bool(source), "Core centre maps to a projective pole");
            centres << frame << ',' << centre.x << ',' << centre.y << ',' << source->x << ',' << source->y
                    << ',' << bool(sample(image, *source)) << '\n';
            if (interlaced_queries)
                continue; // Compact measurement only: no duplicate RGB/ROI exports.
            auto annotated = image;
            cross(annotated, *source);
            write_rgb_png(root / ("F" + std::to_string(frame) + "-original.png"), annotated);
            RgbImage patch{side, side, std::vector<std::uint8_t>(3 * side * side)};
            for (std::size_t y = 0; y < side; ++y)
                for (std::size_t x = 0; x < side; ++x) {
                    const auto dx = double(x) - 64, dy = double(y) - 64;
                    auto p = project(*inverse, {centre.x + dx, centre.y + dy});
                    if (p && context_fields[frame]) {
                        p = undeform_image_coordinate(&*context_fields[frame], image.width, image.height, *p);
                        if (!p)
                            throw std::runtime_error("Inspection inverse exhausted");
                    }
                    const auto colour = p ? sample(image, *p) : std::nullopt;
                    values << frame << ',' << dx << ',' << dy << ',' << (p ? p->x : -1) << ','
                           << (p ? p->y : -1) << ',' << bool(colour);
                    for (std::size_t c = 0; c < 3; ++c) {
                        values << ',' << (colour ? double((*colour)[c]) : -1);
                        if (colour)
                            patch.pixels[3 * (y * side + x) + c] = encode((*colour)[c]);
                    }
                    values << '\n';
                }
            write_rgb_png(root / ("F" + std::to_string(frame) + "-aligned.png"), patch);
            cross(patch, {64, 64});
            const auto col = frame % 3, row = frame / 3;
            sheet.text(20 + 495 * col, 116 + 520 * row, "F" + std::to_string(frame) + " / ALIGNED CORE", 2);
            sheet.fit(patch, 20 + 495 * col, 148 + 520 * row, 258, 258, false);
            sheet.fit(annotated, 20 + 495 * col, 420 + 520 * row, 460, 190, true);
            std::cout << "F" << frame << " core source " << source->x << ',' << source->y << '\n';
        }
        finish(values);
        finish(centres);
        if (!interlaced_queries)
            sheet.save(root / "core-originals.png");
        if (fit)
            local_fit(input, root, images, estimated, (*repair_pair)[0], (*repair_pair)[1], centre,
                      native_queries, compose_candidate,
                      context_fields[(*repair_pair)[0]] ? &*context_fields[(*repair_pair)[0]] : nullptr,
                      context_fields[(*repair_pair)[1]] ? &*context_fields[(*repair_pair)[1]] : nullptr,
                      dense_queries, border_queries, wide_queries, interlaced_queries, context_fields);
        if (bridge_inspection)
            inspect_bridges(argv[4], root, images, estimated);
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
