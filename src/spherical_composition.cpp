#include "panorama/spherical_composition.hpp"

#include "panorama/detail/dense_normal.hpp"
#include "panorama/multilabel_seam.hpp"
#include "panorama/native_border_reconstruction.hpp"
#include "panorama/radiometry.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <unordered_map>

namespace panorama {
namespace {
using Channels = std::array<double, 3>;
constexpr std::uint8_t no_source = 255;
constexpr std::size_t no_node = std::numeric_limits<std::size_t>::max();
constexpr double conflict = .06;

struct Sources {
    std::span<const RgbImage> images;
    std::span<const RotationCamera> cameras;
    std::array<double, 256> linear{};
    double offset = 0;

    Direction3d ray(std::size_t p, std::size_t width) const {
        auto angles = Point2d{((p % width + .5) / width - .5) * 2 * std::numbers::pi,
                             (.5 - (p / width + .5) / (width / 2)) * std::numbers::pi};
        angles.x = std::remainder(angles.x + offset, 2 * std::numbers::pi);
        return angles_direction(angles);
    }
    Channels raw(std::size_t f, Point2d p) const {
        return reconstruct_native_border(images[f], p.x, p.y, linear,
                                         NativeBorderReconstruction::constant_edge).linear_rgb;
    }
    std::optional<Channels> colour(std::size_t f, Direction3d direction,
                                   std::span<const Channels> gains) const {
        const auto p = cameras[f].original_coordinate(direction);
        if (!p)
            return {};
        auto sample = raw(f, *p);
        for (std::size_t c = 0; c < 3; ++c)
            sample[c] *= gains[f][c];
        return sample;
    }
};

struct ColourPairChannel {
    std::vector<double> log_ratio;
    std::vector<std::array<double, 2>> validation;
};

double percentile(std::vector<double> &values, std::size_t p) {
    const auto index = (values.size() - 1) * p / 100;
    std::nth_element(values.begin(), values.begin() + index, values.end());
    return values[index];
}

void fit_colour(const Sources &sources, SphericalComposition &out) {
    constexpr std::size_t width = 256;
    const auto n = sources.cameras.size();
    const radiometry::FitConfig policy;
    std::vector<std::array<ColourPairChannel, 3>> by_pair(n * n);
    for (std::size_t y = 0; y < width / 2; ++y)
        for (std::size_t x = 0; x < width; ++x) {
            const auto ray = sources.ray(y * width + x, width);
            const bool validation = (x / 4 + y / 4) % 2 == 1;
            std::array<std::optional<Channels>, 15> sampled;
            for (std::size_t f = 0; f < n; ++f)
                if (const auto p = sources.cameras[f].original_coordinate(ray))
                    sampled[f] = sources.raw(f, *p);
            for (std::size_t a = 0; a < n; ++a)
                for (std::size_t b = a + 1; b < n; ++b) {
                    if (!sampled[a] || !sampled[b])
                        continue;
                    for (std::size_t c = 0; c < 3; ++c) {
                        const auto u = (*sampled[a])[c], v = (*sampled[b])[c];
                        if (std::min(u, v) <= sources.linear[8] || std::max(u, v) >= sources.linear[247])
                            continue;
                        auto &samples = by_pair[a * n + b][c];
                        if (validation)
                            samples.validation.push_back({u, v});
                        else
                            samples.log_ratio.push_back(std::log(v / u));
                    }
                }
        }

    std::vector<Channels> proposed(n, Channels{1, 1, 1});
    bool supported = true;
    for (std::size_t c = 0; c < 3; ++c) {
        const auto dimension = n - 1;
        std::vector<double> normal(dimension * dimension), gradient(dimension);
        for (std::size_t a = 0; a < n; ++a)
            for (std::size_t b = a + 1; b < n; ++b) {
                auto &samples = by_pair[a * n + b][c];
                if (samples.log_ratio.size() < policy.minimum_training ||
                    samples.validation.size() < policy.minimum_validation)
                    continue;
                const auto ratio = percentile(samples.log_ratio, 50);
                const auto j = b - 1;
                // log gain[a] - log gain[b] = median(log(sample[b]/sample[a])).
                // The first camera anchors the gauge. Each overlap contributes
                // one robust equation, so a large overlap cannot swamp others.
                normal[j * dimension + j] += 1;
                gradient[j] += ratio;
                if (a) {
                    const auto i = a - 1;
                    normal[i * dimension + i] += 1;
                    normal[i * dimension + j] -= 1;
                    normal[j * dimension + i] -= 1;
                    gradient[i] -= ratio;
                }
            }
        std::vector<double> solution;
        if (!detail::solve_positive_normal(std::move(normal), gradient, solution)) {
            supported = false;
            continue;
        }
        for (std::size_t f = 1; f < n; ++f) {
            const auto gain = std::exp(solution[f - 1]);
            if (!std::isfinite(gain) || gain < 1 / policy.maximum_gain || gain > policy.maximum_gain)
                supported = false;
            else
                proposed[f][c] = gain;
        }
    }
    for (std::size_t a = 0; a < n; ++a)
        for (std::size_t b = a + 1; b < n; ++b)
            for (std::size_t c = 0; c < 3; ++c) {
                const auto &samples = by_pair[a * n + b][c];
                const bool used = samples.log_ratio.size() >= policy.minimum_training &&
                                  samples.validation.size() >= policy.minimum_validation;
                SphericalColourCheck result{a, b, c, samples.log_ratio.size(), samples.validation.size(), -1, used};
                if (used) {
                    std::vector<double> residuals;
                    residuals.reserve(samples.validation.size());
                    for (const auto &v : samples.validation)
                        residuals.push_back(std::abs(v[0] * proposed[a][c] - v[1] * proposed[b][c]));
                    result.validation_p95 = percentile(residuals, 95);
                    supported &= result.validation_p95 <= conflict;
                }
                out.colour_checks.push_back(result);
            }
    out.colour_supported = supported;
    out.applied_gains = supported ? std::move(proposed) : std::vector<Channels>(n, Channels{1, 1, 1});
}

double distance_from_centre(const PinholeIntrinsics &k, Point2d p) {
    const auto x = (p.x - k.cx) / k.width, y = (p.y - k.cy) / k.height;
    return x * x + y * y;
}

bool introduced_clip(const Channels &raw, const Channels &gain) {
    for (std::size_t c = 0; c < 3; ++c)
        if (raw[c] * gain[c] > 1 && raw[c] < 1)
            return true;
    return false;
}

template <class Visit> void visit_neighbours(std::size_t width, Visit visit) {
    for (std::size_t y = 0; y < width / 2; ++y)
        for (std::size_t x = 0; x < width; ++x) {
            const auto p = y * width + x;
            visit(p, y * width + (x + 1) % width, x + 1 == width);
            if (y + 1 < width / 2)
                visit(p, p + width, false);
        }
}

template <class Visit> void visit_incident(std::size_t p, std::size_t width, Visit visit) {
    const auto x = p % width, row = p - x;
    visit(row + (x + width - 1) % width, x == 0);
    visit(row + (x + 1) % width, x + 1 == width);
    if (p >= width)
        visit(p - width, false);
    if (p / width + 1 < width / 2)
        visit(p + width, false);
}

struct Transition {
    std::uint8_t risk = 0;
    double excess = 0;
    bool failed() const { return risk >= 2; }
};

Transition transition(const Sources &sources, const SphericalComposition &out,
                      std::size_t a, std::size_t b, std::uint8_t first, std::uint8_t second) {
    if (first == second || first == no_source || second == no_source)
        return {};
    const auto ra = sources.ray(a, out.rgb.width), rb = sources.ray(b, out.rgb.width);
    const auto visible_a = sources.colour(first, ra, out.applied_gains);
    const auto visible_b = sources.colour(second, rb, out.applied_gains);
    if (!visible_a || !visible_b)
        throw std::logic_error("Selected spherical source disappeared");
    const auto peer_a = sources.colour(first, rb, out.applied_gains);
    const auto peer_b = sources.colour(second, ra, out.applied_gains);
    if (!peer_a && !peer_b)
        return {3, 0};
    double excess = 0;
    for (std::size_t c = 0; c < 3; ++c) {
        const auto gradient = std::max(peer_a ? std::abs((*peer_a)[c] - (*visible_a)[c]) : 0.,
                                       peer_b ? std::abs((*peer_b)[c] - (*visible_b)[c]) : 0.);
        excess = std::max(excess, std::abs((*visible_a)[c] - (*visible_b)[c]) - gradient);
    }
    return {std::uint8_t(excess > conflict ? 2 : 1), excess};
}

bool may_replace(Transition before, Transition after) {
    // No newly failing edge, no exchanging unknown and known failure, and
    // no increase in the measured excess of a retained conflict.
    return !after.failed() || (before.risk == after.risk && after.excess <= before.excess);
}

using PixelPair = std::array<std::size_t, 2>;

void repair_pair(const Sources &sources, SphericalComposition &out, std::array<std::uint8_t, 2> labels,
                 std::span<const PixelPair> seeds, std::size_t radius, std::size_t budget) {
    const auto width = out.rgb.width, height = out.rgb.height;
    std::vector<std::size_t> pixels;
    std::unordered_map<std::size_t, std::size_t> indices;
    const unsigned label_mask = (1U << labels[0]) | (1U << labels[1]);
    const auto work_limit = 4 * budget;
    const auto add = [&](std::size_t p) {
        return out.owner[p] != no_source && (label_mask & (1U << out.owner[p])) &&
               (out.coverage[p] & label_mask) == label_mask;
    };
    for (const auto &edge : seeds)
        for (const auto p : edge) {
            const auto x = p % width, y = p / width;
            const auto top = y > radius ? y - radius : 0;
            for (auto yy = top; yy <= std::min(height - 1, y + radius); ++yy)
                for (std::size_t dx = 0; dx <= 2 * radius; ++dx) {
                    const auto q = yy * width + (x + width - radius + dx) % width;
                    if (!add(q) || indices.contains(q))
                        continue;
                    if (pixels.size() >= budget || pixels.size() >= work_limit - out.repair_work_nodes) {
                        ++out.repair_budget_refusals;
                        return;
                    }
                    indices.emplace(q, pixels.size());
                    pixels.push_back(q);
                }
        }
    if (pixels.empty())
        return;
    out.repair_work_nodes += pixels.size();
    ++out.repair_cuts;

    // A single failing edge outranks all tie breakers in the entire cut.
    const auto keep_cost = .125 / pixels.size(), seam_cost = keep_cost / 4;
    const auto switch_cost = [&](Transition v) { return double(v.failed()) + seam_cost; };
    std::vector<double> a(pixels.size()), b(pixels.size());
    std::vector<std::uint8_t> allowed(pixels.size(), 3);
    std::vector<std::uint32_t> groups(pixels.size());
    std::vector<DirectedSeamEdge> edges;
    struct Boundary {
        std::size_t i, j; // j = no_node when the other endpoint is fixed.
        std::size_t other;
        Transition before;
    };
    std::vector<Boundary> observed;
    for (std::size_t i = 0; i < pixels.size(); ++i) {
        const auto p = pixels[i];
        const auto old = out.owner[p];
        const auto ray = sources.ray(p, width);
        const auto alternative = old == labels[0] ? labels[1] : labels[0];
        const auto old_coordinate = sources.cameras[old].original_coordinate(ray);
        const auto new_coordinate = sources.cameras[alternative].original_coordinate(ray);
        if (!old_coordinate || !new_coordinate)
            throw std::logic_error("Repair label escaped its observed aperture");
        if (!introduced_clip(sources.raw(old, *old_coordinate), out.applied_gains[old]) &&
            introduced_clip(sources.raw(alternative, *new_coordinate), out.applied_gains[alternative]))
            allowed[i] &= old == labels[0] ? 1 : 2;
        a[i] += old == labels[0] ? 0 : keep_cost;
        b[i] += old == labels[1] ? 0 : keep_cost;
        visit_incident(p, width, [&](std::size_t q, bool wrap) {
            const auto fixed = out.owner[q];
            if (fixed == no_source)
                return;
            const auto found = indices.find(q);
            const auto j = found == indices.end() ? no_node : found->second;
            if (j != no_node && j <= i)
                return;
            const auto before = transition(sources, out, p, q, old, fixed);
            observed.push_back({i, j, q, before});
            out.repair_wrap_edges += wrap;
            if (j == no_node) {
                const auto from_a = transition(sources, out, p, q, labels[0], fixed);
                const auto from_b = transition(sources, out, p, q, labels[1], fixed);
                if (!may_replace(before, from_a))
                    allowed[i] &= std::uint8_t(~1U);
                if (!may_replace(before, from_b))
                    allowed[i] &= std::uint8_t(~2U);
                if (labels[0] != fixed)
                    a[i] += switch_cost(from_a);
                if (labels[1] != fixed)
                    b[i] += switch_cost(from_b);
            } else {
                const auto ab = transition(sources, out, p, q, labels[0], labels[1]);
                const auto ba = transition(sources, out, p, q, labels[1], labels[0]);
                edges.push_back({i, j, switch_cost(ab), switch_cost(ba),
                                 may_replace(before, ab), may_replace(before, ba)});
            }
        });
    }
    const auto cut = grouped_directed_binary_cut(a, b, edges, groups, allowed);
    if (!cut.constraints_satisfied || cut.labels.size() != pixels.size())
        throw std::logic_error("Incumbent spherical seam was not feasible in the local cut");
    const auto next_label = [&](std::size_t i) { return labels[cut.labels[i] - 1]; };
    std::size_t old_failures = 0, new_failures = 0;
    for (const auto &edge : observed) {
        const auto u = next_label(edge.i);
        const auto v = edge.j == no_node ? out.owner[edge.other] : next_label(edge.j);
        const auto after = transition(sources, out, pixels[edge.i], edge.other, u, v);
        if (!may_replace(edge.before, after))
            throw std::logic_error("Spherical cut worsened a measured transition");
        old_failures += edge.before.failed();
        new_failures += after.failed();
    }
    if (new_failures >= old_failures)
        return;
    ++out.repair_adopted_cuts;
    for (std::size_t i = 0; i < pixels.size(); ++i)
        out.owner[pixels[i]] = next_label(i);
}

void audit_and_repair(const Sources &sources, SphericalComposition &out, const SphericalCompositionConfig &config) {
    using SeedPairs = std::array<std::vector<PixelPair>, 15*15>;
    SeedPairs seeds;
    const auto width = out.rgb.width;
    const auto budget = config.maximum_repair_nodes;
    bool seed_limit = false;
    std::size_t total_seeds = 0;
    visit_neighbours(width, [&](std::size_t a, std::size_t b, bool) {
        const auto first = out.owner[a], second = out.owner[b];
        const auto t = transition(sources, out, a, b, first, second);
        out.initial_conflicting_seams += t.risk == 2;
        out.initial_unmeasured_seams += t.risk == 3;
        if (!config.refine_seams || !t.failed())
            return;
        if (total_seeds == budget) {
            seed_limit = true;
            return;
        }
        ++total_seeds;
        seeds[15 * std::min(first, second) + std::max(first, second)].push_back({a, b});
    });
    if (!config.refine_seams || !total_seeds)
        return;
    if (seed_limit) {
        ++out.repair_budget_refusals;
        return;
    }
    const auto before = out.owner;
    const auto radius = std::min<std::size_t>(12, 3 * ((width + out.seam_width - 1) / out.seam_width));
    for (std::uint8_t a = 0; a < sources.cameras.size(); ++a)
        for (std::uint8_t b = a+1; b < sources.cameras.size(); ++b)
            if (!seeds[15*a+b].empty())
                repair_pair(sources, out, {a, b}, seeds[15*a+b], radius, budget);
    for (std::size_t p = 0; p < before.size(); ++p)
        out.repaired_source_pixels += before[p] != out.owner[p];
}

std::vector<std::uint8_t> choose_sources(const Sources &sources, std::size_t width, SphericalComposition &out) {
    const auto n = sources.cameras.size(), area = width * (width / 2);
    std::vector<std::size_t> nodes(area, no_node);
    std::vector<double> disagreement(area);
    std::vector<double> unaries;
    std::vector<std::uint16_t> allowed;
    for (std::size_t p = 0; p < area; ++p) {
        const auto ray = sources.ray(p, width);
        std::array<double, 15> cost{};
        Channels low{1e9, 1e9, 1e9}, high{};
        std::uint16_t mask = 0;
        for (std::size_t f = 0; f < n; ++f)
            if (const auto position = sources.cameras[f].original_coordinate(ray)) {
                mask |= std::uint16_t(1U << f);
                cost[f] = .04 * distance_from_centre(sources.cameras[f].intrinsics(), *position);
                const auto rgb = sources.raw(f, *position);
                for (std::size_t c = 0; c < 3; ++c) {
                    const auto value = rgb[c] * out.applied_gains[f][c];
                    low[c] = std::min(low[c], value);
                    high[c] = std::max(high[c], value);
                }
            }
        if (!mask)
            continue;
        for (std::size_t c = 0; c < 3; ++c)
            disagreement[p] = std::max(disagreement[p], high[c] - low[c]);
        nodes[p] = allowed.size();
        allowed.push_back(mask);
        unaries.insert(unaries.end(), cost.begin(), cost.begin() + n);
    }
    std::vector<SeamEdge> edges;
    edges.reserve(2 * allowed.size());
    visit_neighbours(width, [&](std::size_t a, std::size_t b, bool wrap) {
        if (nodes[a] != no_node && nodes[b] != no_node) {
            edges.push_back({nodes[a], nodes[b], .003 + .25 * std::max(disagreement[a], disagreement[b])});
            out.cut_wrap_edges += wrap;
        }
    });
    const auto result = minimum_multilabel_cut(unaries, n, edges, allowed, {}, {}, 8);
    out.seam_nodes = allowed.size();
    out.cut_converged = result.constraints_satisfied && result.converged;
    out.initial_energy = result.initial_energy;
    out.energy = result.energy;
    std::vector<std::uint8_t> owners(area, no_source);
    for (std::size_t p = 0; p < area; ++p)
        if (nodes[p] != no_node)
            owners[p] = result.labels.at(nodes[p]);
    return owners;
}
} // namespace

SphericalComposition compose_spherical(std::span<const RgbImage> images,
                                        std::span<const RotationCamera> cameras,
                                        const SphericalCompositionConfig &config) {
    const auto n = images.size();
    const auto width = config.width;
    if (n < 2 || n > 15 || n != cameras.size() || width < 16 || width > 4000 || width % 2 ||
        config.maximum_seam_nodes < 128 || config.maximum_seam_nodes > 200000 ||
        config.maximum_repair_nodes == 0 || config.maximum_repair_nodes > 131072 ||
        !std::isfinite(config.longitude_offset) || std::abs(config.longitude_offset) > std::numbers::pi)
        throw std::invalid_argument("Invalid spherical composition budget");
    std::size_t total = 0;
    for (std::size_t f = 0; f < n; ++f) {
        const auto &im = images[f];
        const auto &k = cameras[f].intrinsics();
        const auto area = checked_area(im.width, im.height);
        if (im.width != k.width || im.height != k.height || area > maximum_original_image_pixels ||
            area > maximum_original_series_pixels - total || im.pixels.size() != 3 * area)
            throw std::invalid_argument("Spherical camera aperture differs from its RGB source");
        total += area;
    }
    Sources sources{images, cameras, {}, config.longitude_offset};
    for (std::size_t i = 0; i < 256; ++i)
        sources.linear[i] = srgb_to_linear(i / 255.);

    SphericalComposition out;
    fit_colour(sources, out);
    out.seam_width = width;
    while (out.seam_width * (out.seam_width / 2) > config.maximum_seam_nodes)
        out.seam_width = (out.seam_width / 4) * 2;
    const auto coarse = choose_sources(sources, out.seam_width, out);

    const auto area = width * (width / 2);
    out.rgb = {width, width / 2, std::vector<std::uint8_t>(3 * area)};
    out.coverage.resize(area);
    out.owner.resize(area, no_source);
    out.seam_risk.resize(area);
    for (std::size_t p = 0; p < area; ++p) {
        const auto x = p % width, y = p / width;
        const auto coarse_x = (2*x + 1) * out.seam_width / (2*width);
        const auto coarse_y = (2*y + 1) * out.seam_width / (2*width);
        const auto preferred = coarse[coarse_y * out.seam_width + coarse_x];
        const auto ray = sources.ray(p, width);
        double lowest = 1e9;
        for (std::size_t f = 0; f < n; ++f)
            if (const auto q = cameras[f].original_coordinate(ray)) {
                out.coverage[p] |= std::uint16_t(1U << f);
                const auto cost = f == preferred ? -1 : distance_from_centre(cameras[f].intrinsics(), *q);
                if (cost < lowest) {
                    out.owner[p] = std::uint8_t(f);
                    lowest = cost;
                }
            }
        if (out.owner[p] == no_source)
            continue;
        ++out.covered;
        out.overlaps += std::popcount(out.coverage[p]) > 1;
        out.coverage_fallback_pixels += out.owner[p] != preferred;
    }
    audit_and_repair(sources, out, config);
    for (std::size_t p = 0; p < area; ++p) {
        const auto owner = out.owner[p];
        if (owner == no_source)
            continue;
        const auto coordinate = cameras[owner].original_coordinate(sources.ray(p, width));
        if (!coordinate || !(out.coverage[p] & (1U << owner)))
            throw std::logic_error("Repaired owner has no original sample");
        const auto raw = sources.raw(owner, *coordinate);
        const auto &gain = out.applied_gains[owner];
        for (std::size_t c = 0; c < 3; ++c) {
            const auto value = raw[c] * gain[c];
            out.rgb.pixels[3*p+c] = std::uint8_t(std::lround(255 * linear_to_srgb(std::clamp(value, 0., 1.))));
        }
        out.introduced_clipped_pixels += introduced_clip(raw, gain);
    }
    visit_neighbours(width, [&](std::size_t a, std::size_t b, bool wrap) {
        const auto first = out.owner[a], second = out.owner[b];
        if (first == no_source || second == no_source)
            return;
        out.wrap_neighbour_edges += wrap;
        if (first == second)
            return;
        ++out.seam_edges;
        out.wrap_seam_edges += wrap;
        const auto t = transition(sources, out, a, b, first, second);
        out.conflicting_seams += t.risk == 2;
        out.unmeasured_seams += t.risk == 3;
        out.maximum_seam_excess = std::max(out.maximum_seam_excess, t.excess);
        out.seam_risk[a] = std::max(out.seam_risk[a], t.risk);
        out.seam_risk[b] = std::max(out.seam_risk[b], t.risk);
    });
    if (out.conflicting_seams > out.initial_conflicting_seams || out.unmeasured_seams > out.initial_unmeasured_seams)
        throw std::logic_error("Spherical repair increased the full-resolution failure count");
    return out;
}
} // namespace panorama
