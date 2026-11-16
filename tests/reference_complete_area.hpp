#pragma once
#include "panorama/series_area_borders.hpp"
#include "reference_coverage_union.hpp"
#include "reference_native_area.hpp"
#include "reference_projective_area.hpp"
#include <functional>
#include <map>
#include <numeric>

namespace verification::complete_area_oracle {
struct Result {
    std::size_t canvas_alpha_checks = 0, source_moment_channels = 0, changed_rgba_checks = 0,
                unchanged_rgb_channels = 0;
    std::size_t intersection_work = 0, maximum_views = 0;
    double maximum_source_alpha_error = 0, maximum_source_integral_error = 0, maximum_union_alpha_error = 0,
           maximum_premultiplied_error = 0;
};
struct Fragment {
    std::size_t source;
    coverage_oracle::Quad polygon;
    std::array<long double, 3> colour;
};
struct Moments {
    double mass = 0;
    std::array<double, 3> raw{};
};
struct Integral {
    long double alpha = 0;
    std::array<long double, 3> preferred{}, uniform{};
};
inline Integral integrate(const std::vector<Fragment> &fragments, std::span<const std::size_t> order,
                          std::size_t &work) {
    std::array<std::vector<const Fragment *>, 15> groups;
    for (const auto &f : fragments)
        groups[f.source].push_back(&f);
    std::vector<std::size_t> views;
    for (auto f : order)
        if (!groups[f].empty())
            views.push_back(f);
    Integral out;
    std::vector<coverage_oracle::Quad> shapes{{{{-.5L, -.5L}, {.5L, -.5L}, {.5L, .5L}, {-.5L, .5L}}}};
    std::function<void(std::size_t, unsigned, std::array<long double, 3>, std::array<long double, 4>)> visit;
    visit = [&](std::size_t start, unsigned count, std::array<long double, 3> sum,
                std::array<long double, 4> bounds) {
        for (std::size_t v = start; v < views.size(); ++v)
            for (const auto *fragment : groups[views[v]]) {
                auto next_bounds = bounds;
                long double lx = INFINITY, rx = -INFINITY, ty = INFINITY, by = -INFINITY;
                for (auto p : fragment->polygon) {
                    lx = std::min(lx, p.x);
                    rx = std::max(rx, p.x);
                    ty = std::min(ty, p.y);
                    by = std::max(by, p.y);
                }
                next_bounds[0] = std::max(next_bounds[0], lx);
                next_bounds[1] = std::max(next_bounds[1], ty);
                next_bounds[2] = std::min(next_bounds[2], rx);
                next_bounds[3] = std::min(next_bounds[3], by);
                if (next_bounds[0] >= next_bounds[2] || next_bounds[1] >= next_bounds[3])
                    continue;
                if (++work > 4'000'000)
                    throw std::length_error("Independent area intersection work budget exhausted");
                shapes.push_back(fragment->polygon);
                const auto area = coverage_oracle::intersection(shapes);
                if (area > 0) {
                    const auto n = count + 1;
                    const auto sign = n % 2 ? 1.L : -1.L;
                    auto total = sum;
                    for (unsigned c = 0; c < 3; ++c)
                        total[c] += fragment->colour[c];
                    out.alpha += sign * area;
                    for (unsigned c = 0; c < 3; ++c) {
                        out.preferred[c] += sign * area * fragment->colour[c];
                        out.uniform[c] += sign * area * total[c] / n;
                    }
                    visit(v + 1, n, total, next_bounds);
                }
                shapes.pop_back();
            }
    };
    visit(0, 0, {}, std::array<long double, 4>{-.5L, -.5L, .5L, .5L});
    return out;
}
inline Result check(const panorama::SeriesAreaBorderReview &r, std::span<const panorama::RgbImage> images,
                    const panorama::SeriesComposition &base,
                    const std::function<void(std::size_t, std::size_t)> &progress = {}) {
    if (!r.completed || !r.review_available || r.frames != images.size())
        throw std::invalid_argument("Independent complete-area verifier has no bound review");
    const bool projective = base.source_meshes.empty();
    if (projective) {
        if (r.source_kind != panorama::SeriesAreaSourceKind::homography ||
            r.source_homographies != base.source_poses || !r.source_meshes.empty())
            throw std::invalid_argument("Projective reference received a substituted source map");
    } else {
        if (r.source_kind != panorama::SeriesAreaSourceKind::native_mesh ||
            r.source_meshes.size() != base.source_meshes.size())
            throw std::invalid_argument("Mesh reference source model differs");
        for (std::size_t f = 0; f < r.source_meshes.size(); ++f)
            if (!panorama::same_source_mesh(r.source_meshes[f], base.source_meshes[f]))
                throw std::invalid_argument("Mesh reference source map differs");
    }
    const auto area = r.width * r.height;
    const auto missing = std::numeric_limits<std::uint32_t>::max();
    std::vector<std::uint32_t> index(area, missing);
    std::vector<std::size_t> selected;
    for (std::size_t p = 0; p < area; ++p)
        if (r.reconstruction.changed[p]) {
            index[p] = std::uint32_t(selected.size());
            selected.push_back(p);
        }
    std::vector<std::array<Moments, 15>> reference(selected.size()), produced(selected.size());
    std::vector<std::vector<Fragment>> fragments(selected.size());
    for (const auto &s : r.area_samples) {
        if (s.pixel >= area || index[s.pixel] == missing || s.source >= images.size())
            throw std::invalid_argument("Invalid exported native source moment");
        auto &m = produced[index[s.pixel]][s.source];
        m.mass = s.coverage;
        m.raw = s.native_linear_integral;
    }
    std::vector<double> maximum(area), sum(area);
    std::vector<std::uint8_t> source_count(area);
    const std::vector<std::uint8_t> all(area, 1);
    Result out;
    for (std::size_t f = 0; f < images.size(); ++f) {
        const area_oracle::FragmentObserver observer = [&](auto p, auto, const auto &quad, const auto &raw) {
            if (index[p] == missing)
                return;
            Fragment fragment;
            fragment.source = f;
            for (unsigned i = 0; i < 4; ++i)
                fragment.polygon[i] = {quad[i].x, quad[i].y};
            for (unsigned c = 0; c < 3; ++c)
                fragment.colour[c] = r.colour_maps[f].gain[c] * raw[c] + r.colour_maps[f].bias[c];
            fragments[index[p]].push_back(fragment);
        };
        const panorama::NativeAreaRegion region{double(r.origin_x), double(r.origin_y), r.width, r.height};
        const auto values =
            projective
                ? area_oracle::projective_raster(images[f], r.source_homographies[f], region, all, observer)
                : area_oracle::raster(images[f], r.source_meshes[f], region, all, observer);
        for (std::size_t p = 0; p < area; ++p) {
            const auto a = values.coverage[p];
            maximum[p] = std::max(maximum[p], a);
            sum[p] += a;
            source_count[p] += a > 0;
            if (index[p] != missing) {
                auto &m = reference[index[p]][f];
                m.mass = a;
                m.raw = values.linear_integral[p];
                const auto &record = produced[index[p]][f];
                out.maximum_source_alpha_error =
                    std::max(out.maximum_source_alpha_error, std::abs(record.mass - a));
                for (unsigned c = 0; c < 3; ++c)
                    out.maximum_source_integral_error =
                        std::max(out.maximum_source_integral_error, std::abs(record.raw[c] - m.raw[c]));
                out.source_moment_channels += 4;
            }
        }
        if (progress)
            progress(f + 1, images.size());
    }
    constexpr double geometry_tolerance = 2e-8;
    if (out.maximum_source_alpha_error > geometry_tolerance ||
        out.maximum_source_integral_error > geometry_tolerance)
        throw std::runtime_error("Independent native-pixel partition refutes exported source moments");
    std::vector<std::size_t> order(images.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](auto a, auto b) {
        if (r.original_fingerprints[a] != r.original_fingerprints[b])
            return r.original_fingerprints[a] < r.original_fingerprints[b];
        return a < b;
    });
    std::vector<double> exact_alpha(selected.size(), -1);
    double colour_scale = 1;
    for (const auto &map : r.colour_maps)
        for (unsigned c = 0; c < 3; ++c)
            colour_scale = std::max(colour_scale, std::abs(map.gain[c]) + std::abs(map.bias[c]));
    for (std::size_t s = 0; s < selected.size(); ++s) {
        const auto p = selected[s];
        std::size_t views = 0, last = 0;
        for (std::size_t f = 0; f < images.size(); ++f)
            if (reference[s][f].mass > 0) {
                ++views;
                last = f;
            }
        out.maximum_views = std::max(out.maximum_views, views);
        Integral value;
        if (views <= 1) {
            if (views) {
                const auto &m = reference[s][last];
                value.alpha = m.mass;
                for (unsigned c = 0; c < 3; ++c)
                    value.preferred[c] = value.uniform[c] =
                        r.colour_maps[last].gain[c] * m.raw[c] + r.colour_maps[last].bias[c] * m.mass;
            }
        } else {
            auto priority = order;
            const auto at = std::find(priority.begin(), priority.end(), r.primary[p]);
            if (at == priority.end())
                throw std::invalid_argument("Reference area source priority is missing");
            std::rotate(priority.begin(), at, at + 1);
            value = integrate(fragments[s], priority, out.intersection_work);
        }
        exact_alpha[s] = double(value.alpha);
        out.maximum_union_alpha_error = std::max(out.maximum_union_alpha_error,
                                                 std::abs(exact_alpha[s] - r.acquired_coverage.coverage[p]));
        const auto component = r.preference.component[p];
        if (component >= r.selected_primary_weights.size())
            throw std::invalid_argument("Reference area reconstruction lost its selected weight");
        const auto weight = r.selected_primary_weights[component];
        for (unsigned c = 0; c < 3; ++c) {
            const auto expected = weight * value.preferred[c] + (1 - weight) * value.uniform[c],
                       actual = static_cast<long double>(r.reconstruction.rgb[p][c]) *
                                r.acquired_coverage.coverage[p];
            const auto error = double(std::abs(expected - actual));
            out.maximum_premultiplied_error = std::max(out.maximum_premultiplied_error, error);
            const auto bound = 4 * geometry_tolerance * colour_scale +
                               4 * std::numeric_limits<float>::epsilon() * std::max(1.L, std::abs(expected));
            if (error > bound)
                throw std::runtime_error(
                    "Independent visibility inclusion-exclusion refutes reconstructed RGBA energy");
        }
        ++out.changed_rgba_checks;
    }
    for (std::size_t p = 0; p < area; ++p) {
        const auto a = r.acquired_coverage.coverage[p];
        if (a + geometry_tolerance < maximum[p] || a > std::min(1., sum[p]) + geometry_tolerance)
            throw std::runtime_error(
                "Full-canvas acquired union violates independent native source coverage bounds");
        double expected = -1;
        if (maximum[p] >= 1 - geometry_tolerance)
            expected = 1;
        else if (source_count[p] <= 1)
            expected = sum[p];
        else if (index[p] != missing)
            expected = exact_alpha[index[p]];
        else if (maximum[p] > geometry_tolerance)
            throw std::runtime_error(
                "A fractional multi-view footprint disappeared from area reconstruction");
        if (expected >= 0)
            out.maximum_union_alpha_error = std::max(out.maximum_union_alpha_error, std::abs(expected - a));
        ++out.canvas_alpha_checks;
        if (!r.reconstruction.changed[p]) {
            const auto x = r.origin_x + static_cast<long long>(p % r.width) - base.origin_x,
                       y = r.origin_y + static_cast<long long>(p / r.width) - base.origin_y;
            if (x >= 0 && y >= 0 && std::size_t(x) < base.panorama.width &&
                std::size_t(y) < base.panorama.height) {
                const auto old = std::size_t(y) * base.panorama.width + std::size_t(x);
                for (unsigned c = 0; c < 3; ++c) {
                    if (r.reconstruction.rgb[p][c] != base.linear_rgb[old][c])
                        throw std::runtime_error(
                            "Complete-area stage changed an untouched baseline RGB channel");
                    ++out.unchanged_rgb_channels;
                }
            }
        }
    }
    if (out.maximum_union_alpha_error > geometry_tolerance)
        throw std::runtime_error("Independent full-canvas union area check failed");
    return out;
}
} // namespace verification::complete_area_oracle
