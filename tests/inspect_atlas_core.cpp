#include "json_root_flag.hpp"
#include "native_probe_io.hpp"
#include "pair_support.hpp"
#include "panorama/coverage_gap.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include "panorama/geometry.hpp"
#include "panorama/guided_matching.hpp"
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
#include <optional>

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
bool compose_local_candidate(const fs::path &input, const fs::path &root, std::span<const RgbImage> images,
                             std::span<const Homography> poses, std::size_t source,
                             const LocalDeformation &deformation, std::span<const PointPair> heldout,
                             const Homography &relative, std::span<const std::size_t> region_sizes = {},
                             bool guard_only = false, PixelSupport support = PixelSupport::sample_centres) {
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
    std::vector<std::optional<LocalDeformation>> fields(images.size());
    if (std::any_of(deformation.coefficients.begin(), deformation.coefficients.end(),
                    [](auto c) { return c.x != 0 || c.y != 0; }))
        fields[source] = deformation;
    const auto map = [&](std::size_t from, std::size_t to, Point2d p) -> std::optional<Point2d> {
        p = deform_image_coordinate(fields[from] ? &*fields[from] : nullptr, images[from].width,
                                    images[from].height, p);
        const auto world = project(poses[from], p);
        const auto target = world ? project(inverses[to], *world) : std::nullopt;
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
    const auto guarded = guard_series_update(images, guard_edges, eligible, protected_edges, poses, poses,
                                             *reference, {}, {}, 12, 9, {}, fields);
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
    std::vector<double> before_values, after_values;
    std::size_t unobservable_holdout = 0;
    const auto inverse_relative = invert_homography(relative);
    require(bool(inverse_relative), "Local holdout baseline is singular");
    for (const auto &p : heldout) {
        const auto predicted = project(relative, deform_image_coordinate(&deformation, images[source].width,
                                                                         images[source].height, p.left));
        const auto plain_back = project(*inverse_relative, p.right);
        const auto returned = plain_back ? undeform_image_coordinate(&deformation, images[source].width,
                                                                     images[source].height, *plain_back)
                                         : std::nullopt;
        before_values.push_back(symmetric_transfer_error(relative, *inverse_relative, p));
        unobservable_holdout += !predicted || !returned;
        after_values.push_back(predicted && returned
                                   ? std::max(std::hypot(predicted->x - p.right.x, predicted->y - p.right.y),
                                              std::hypot(returned->x - p.left.x, returned->y - p.left.y))
                                   : -1);
    }
    const auto quantile = [](std::vector<double> x, double q) {
        if (x.empty())
            return -1.;
        std::sort(x.begin(), x.end());
        return x[std::size_t(std::ceil(q * (x.size() - 1)))];
    };
    // No result is published here. Retain EVERY raw claim and apply the same
    // ordinary incremental guard, then check each non-fitting local region.
    bool heldout_supported = heldout.size() >= 8 && !unobservable_holdout &&
                             quantile(after_values, .5) <= quantile(before_values, .5) &&
                             quantile(after_values, .95) <= quantile(before_values, .95);
    std::size_t offset = 0;
    std::ofstream regions(root / "local-holdout-regions.csv");
    regions << std::setprecision(17)
            << "region,points,before_median,after_median,before_p95,after_p95,supported\n";
    for (std::size_t region = 0; region < region_sizes.size(); ++region) {
        const auto n = region_sizes[region];
        require(offset + n <= heldout.size(), "Pooled holdout region exceeded its unchanged point set");
        const std::vector<double> before(before_values.begin() + offset, before_values.begin() + offset + n),
            after(after_values.begin() + offset, after_values.begin() + offset + n);
        const bool supported = n >= 8 && !unobservable_holdout &&
                               quantile(after, .5) <= quantile(before, .5) &&
                               quantile(after, .95) <= quantile(before, .95);
        regions << region << ',' << n << ',' << quantile(before, .5) << ',' << quantile(after, .5) << ','
                << quantile(before, .95) << ',' << quantile(after, .95) << ',' << supported << '\n';
        heldout_supported &= supported;
        offset += n;
    }
    require(region_sizes.empty() || offset == heldout.size(),
            "Pooled holdout regions dropped original observations");
    finish(regions);
    std::ofstream guard(root / "local-proposal-guard.json");
    guard << "{\"frozen_raw_rows\":" << claims.size() << ",\"lost_protected_inliers\":" << lost_protected
          << ",\"lost_other_inliers\":" << lost_other
          << ",\"local_holdout_supported\":" << (heldout_supported ? "true" : "false")
          << ",\"unobservable_holdout\":" << unobservable_holdout
          << ",\"standard_update_safe\":" << (guarded.safe_update ? "true" : "false")
          << ",\"standard_update_material_gain\":" << (guarded.material_gain ? "true" : "false")
          << ",\"all_frame_native_audit_completed\":false,\"final_panorama_written\":false}\n";
    finish(guard);
    if (!guarded.safe_update || !heldout_supported)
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
               bool wide_queries = false) {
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
    const auto unit = [&](Point2d p) { return Point2d{(p.x + .5) / a.width, (p.y + .5) / a.height}; };
    const auto pixel = [&](Point2d p) { return Point2d{p.x * a.width - .5, p.y * a.height - .5}; };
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
        for (std::size_t y = 0; y < 13; ++y)
            for (std::size_t x = 0; x < 17; ++x)
                query_points.push_back({core->x + (double(x) - 8) * (border_queries  ? 6.
                                                                     : dense_queries ? 3.
                                                                                     : .25 * a.width / 8),
                                        core->y + (double(y) - 6) * (border_queries  ? 6.
                                                                     : dense_queries ? 3.
                                                                                     : .25 * a.height / 6)});
        std::vector<NativeGeometryObservation> measurements;
        if (border_queries) {
            const auto partial = measure_native_border_points(a, b, *relative, query_points, {}, 12,
                                                              wide_queries ? NativeBorderSearch{16, false}
                                                                           : NativeBorderSearch{});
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
            measurements = measure_native_pair_points(a, b, *relative, query_points);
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
          << ",\"training\":" << training.size() << ",\"spatial_validation\":" << validation.size()
          << ",\"radius_unit_coordinates\":" << radius
          << ",\"adopted\":false,\"reference_geometry_loaded\":false,\"independent_scene\":false,\"patch_"
             "supports_can_overlap\":true";
    state << ",\"requires_pooling_with_prior_measured_controls\":"
          << ((prior_source || prior_target) ? "true" : "false");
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
        const auto error = [&](const PointPair &p) {
            auto forward = project(*relative, pixel(deform_local_point(fit.proposed, unit(p.left))));
            if (forward)
                forward = undeform_image_coordinate(prior_target, b.width, b.height, *forward);
            const auto plain_back =
                project(*back, deform_image_coordinate(prior_target, b.width, b.height, p.right));
            const auto reverse =
                plain_back ? invert_local_point(fit.proposed, unit(*plain_back)) : std::nullopt;
            if (!forward || !reverse)
                return -1.;
            const auto original = pixel(*reverse);
            return std::max(std::hypot(forward->x - p.right.x, forward->y - p.right.y),
                            std::hypot(original.x - p.left.x, original.y - p.left.y));
        };
        std::ofstream checks(root / "local-frozen-raw.csv");
        checks << std::setprecision(17) << "claim,before_error,after_error,baseline_inlier\n";
        std::size_t lost = 0;
        for (std::size_t i = 0; i < raw.size(); ++i) {
            const auto before = symmetric_transfer_error(*relative, *back, raw[i]), after = error(raw[i]);
            lost += before <= 2.5 && (after < 0 || after > 2.5);
            checks << i << ',' << before << ',' << after << ',' << (before <= 2.5) << '\n';
        }
        finish(checks);
        std::ofstream heldout(root / "local-heldout.csv");
        heldout << std::setprecision(17) << "query,before_error,after_error\n";
        for (std::size_t i = 0; i < validation.size(); ++i)
            heldout << i << ',' << symmetric_transfer_error(*relative, *back, validation[i]) << ','
                    << error(validation[i]) << '\n';
        finish(heldout);
        const auto delta = local_displacement(fit.proposed, centre);
        state << ",\"lost_frozen_raw_inliers\":" << lost << ",\"core_source_shift_x\":" << delta.x * a.width
              << ",\"core_source_shift_y\":" << delta.y * a.height;
        if (compose_candidate && training.size() >= 8)
            compose_local_candidate(input, root, images, poses, source, fit.proposed, validation, *relative);
    }
    state << ",\"notes\":\"Proposal only. Local image fitting and analytic injectivity do not replace "
             "all-frame frozen validation.\"}\n";
    finish(state);
}
void compose_pooled(const fs::path &input, const fs::path &root, std::span<char *> evidence_paths,
                    bool complete_pixels = false, bool unchanged_geometry = false, bool smooth_basis = false,
                    bool incremental = false) {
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
    std::vector<LocalDisplacement> training, first_training, previous_training;
    std::vector<Point2d> basis;
    std::vector<PointPair> heldout;
    std::vector<std::size_t> region_sizes;
    fs::create_directories(root);
    std::ofstream provenance(root / "pooled-observations.csv");
    provenance
        << std::setprecision(17)
        << "region,source,target,query,ax,ay,bx,by,du,dv,in_local_support,training,reproduced_native_match\n";
    for (std::size_t region = 0; region < evidence_paths.size(); ++region) {
        const auto rows = csv(fs::path(evidence_paths[region]) / "local-measured-correspondences.csv", 12);
        require(!rows.empty(), "Empty pooled image evidence");
        const auto s = index(rows[0][0]), t = index(rows[0][1]);
        require(s < images.size() && t < images.size() && s != t &&
                    (!source || (*source == s && *target == t)),
                "Pooled evidence must share original source and target frames");
        source = s;
        target = t;
        if (smooth_basis && region < 2) {
            const auto centres = csv(fs::path(evidence_paths[region]) / "source-centres.csv", 6);
            require(centres.size() == images.size() && index(centres[s][0]) == s,
                    "Fixed compact support centre lost source binding");
            basis.push_back({(number(centres[s][3]) + .5) / images[s].width,
                             (number(centres[s][4]) + .5) / images[s].height});
        }
        const auto inv = invert_homography(poses[t]);
        const auto relative = inv ? multiply_homographies(*inv, poses[s]) : std::nullopt;
        const auto back = relative ? invert_homography(*relative) : std::nullopt;
        require(relative && back, "Singular pooled relative geometry");
        std::vector<Point2d> query;
        for (const auto &r : rows) {
            require(index(r[0]) == s && index(r[1]) == t && index(r[11]) == 1,
                    "Pooled record has wrong source or measurement kind");
            query.push_back({number(r[3]), number(r[4])});
        }
        const auto reproduced = measure_native_pair_points(images[s], images[t], *relative, query);
        const auto previous = heldout.size();
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const auto &r = rows[i];
            const Point2d q{number(r[5]), number(r[6])};
            require(reproduced[i].match_valid &&
                        std::hypot(reproduced[i].matched.x - q.x, reproduced[i].matched.y - q.y) < 1e-7,
                    "Pooled landmark does not reproduce from the unchanged original RGB");
            const auto expected = project(*back, q);
            require(bool(expected), "Pooled landmark has an unbounded baseline projection");
            const Point2d p{(query[i].x + .5) / images[s].width, (query[i].y + .5) / images[s].height},
                delta{(expected->x - query[i].x) / images[s].width,
                      (expected->y - query[i].y) / images[s].height};
            require(std::hypot(delta.x - number(r[7]), delta.y - number(r[8])) < 1e-12,
                    "Pooled displacement does not belong to the fixed baseline poses");
            const bool inside = index(r[9]) != 0, fit = index(r[10]) != 0;
            provenance << region << ',' << s << ',' << t << ',' << r[2] << ',' << query[i].x << ','
                       << query[i].y << ',' << q.x << ',' << q.y << ',' << delta.x << ',' << delta.y << ','
                       << inside << ',' << fit << ",1\n";
            if (inside) {
                if (fit)
                    training.push_back({p, delta});
                else
                    heldout.push_back({query[i], q});
            }
        }
        if (region == 0)
            first_training = training;
        if (region == 1)
            previous_training = training;
        region_sizes.push_back(heldout.size() - previous);
    }
    finish(provenance);
    require(training.size() >= 8 && training.size() <= 128 && first_training.size() >= 8,
            "Pooled fitting cannot truncate or fabricate local controls");
    const auto prior = fit_local_deformation(incremental ? previous_training : first_training, .25);
    auto fit = smooth_basis ? fit_local_deformation_basis(training, basis, .25)
                            : fit_local_deformation(training, .25);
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
        fit.proposed.lipschitz_bound = 0;
        fit.proposed.displacement_bound = {};
        for (auto c : fit.proposed.coefficients) {
            fit.proposed.lipschitz_bound += std::hypot(c.x, c.y) * (2.109375 / .25);
            fit.proposed.displacement_bound.x += std::abs(c.x);
            fit.proposed.displacement_bound.y += std::abs(c.y);
        }
        fit.available = fit.proposed.lipschitz_bound < 1;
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
                                      *relative, region_sizes, false, support);
        return;
    }
    std::ofstream steps(root / "trust-region.csv");
    steps << "amount,controls,lipschitz_bound,geometry_guard_passed\n";
    bool accepted = false;
    for (double amount = 1; amount >= 1. / 1024; amount *= .5) {
        const auto candidate = interpolate_local_deformations(prior.proposed, fit.proposed, amount);
        const auto folder = root / ("step-" + std::to_string(amount));
        fs::create_directory(folder);
        const bool passed = compose_local_candidate(input, folder, images, poses, *source, candidate, heldout,
                                                    *relative, region_sizes, true, support);
        steps << std::setprecision(17) << amount << ',' << candidate.centres.size() << ','
              << candidate.lipschitz_bound << ',' << passed << '\n';
        finish(steps);
        if (!passed)
            continue;
        accepted = true;
        (void)compose_local_candidate(input, folder, images, poses, *source, candidate, heldout, *relative,
                                      region_sizes, false, support);
        break;
    }
    std::cout << "pooled local geometry guard " << accepted << " controls " << training.size() << " heldout "
              << heldout.size() << '\n';
}
} // namespace
int main(int argc, char **argv) {
    try {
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
        const bool wide_queries =
            argc == 5 && std::string_view(argv[3]) == "--measure-border-wide-current-core";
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
                "[--fit-local|--fit-native-local|--compose-native-local|--inspect-bridges COMPOSITION]");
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
        sheet.save(root / "core-originals.png");
        if (fit)
            local_fit(input, root, images, estimated, (*repair_pair)[0], (*repair_pair)[1], centre,
                      native_queries, compose_candidate,
                      context_fields[(*repair_pair)[0]] ? &*context_fields[(*repair_pair)[0]] : nullptr,
                      context_fields[(*repair_pair)[1]] ? &*context_fields[(*repair_pair)[1]] : nullptr,
                      dense_queries, border_queries, wide_queries);
        if (bridge_inspection)
            inspect_bridges(argv[4], root, images, estimated);
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
