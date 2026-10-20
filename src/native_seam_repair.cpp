#include "panorama/native_seam_repair.hpp"
#include "panorama/seam.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace panorama {
namespace {
struct Context {
    NativePrimaryComposition &f;
    const NativeRepairSampler &sample;
    std::optional<NativeRepairSample> get(std::size_t source, std::size_t p) const {
        const auto value = sample(source, p);
        if (bool(value) != bool(f.coverage_bits[p] & (1U << source)))
            throw std::logic_error("Native repair sampling changed frozen coverage");
        if (value) {
            for (auto v : value->colour)
                if (!std::isfinite(v))
                    throw std::invalid_argument("Nonfinite native repair observation");
            if (f.source_index[p] == source && value->colour != f.linear_rgb[p])
                throw std::logic_error("Native repair sampler disagrees with the primary float field");
        }
        return value;
    }
    bool safe(std::size_t p, std::size_t q, std::size_t a, std::size_t b) const {
        if (a == b)
            return true;
        const auto ap = get(a, p), aq = get(a, q), bp = get(b, p), bq = get(b, q);
        if (!ap || !bq)
            throw std::logic_error("Native repair selected an absent source");
        const bool ga = ap && aq, gb = bp && bq;
        if (!ga && !gb)
            return false;
        double excess = 0;
        for (std::size_t c = 0; c < 3; ++c) {
            double gradient = 0;
            if (ga)
                gradient = std::abs(double(ap->colour[c]) - aq->colour[c]);
            if (gb)
                gradient = std::max(gradient, std::abs(double(bp->colour[c]) - bq->colour[c]));
            excess = std::max(excess, std::abs(double(ap->colour[c]) - bq->colour[c]) - gradient);
        }
        return excess <= f.conflict_threshold;
    }
};
template <class F> void neighbours(std::size_t p, std::size_t w, std::size_t h, F visit) {
    if (p % w)
        visit(p - 1);
    if (p % w + 1 < w)
        visit(p + 1);
    if (p >= w)
        visit(p - w);
    if (p / w + 1 < h)
        visit(p + w);
}
void refresh_problems(Context &c) {
    auto &f = c.f;
    std::fill(f.seam_problem_pixels.begin(), f.seam_problem_pixels.end(), 0);
    const auto w = f.canvas.width, h = f.canvas.height;
    for (std::size_t p = 0; p < f.source_index.size(); ++p) {
        const auto a = f.source_index[p];
        if (a == 255)
            continue;
        for (const auto q :
             {p % w + 1 < w ? p + 1 : f.source_index.size(), p / w + 1 < h ? p + w : f.source_index.size()}) {
            if (q == f.source_index.size())
                continue;
            const auto b = f.source_index[q];
            if (b == 255 || a == b || c.safe(p, q, a, b))
                continue;
            const bool known = ((f.coverage_bits[p] & f.coverage_bits[q]) & ((1U << a) | (1U << b))) != 0;
            const auto flag = std::uint8_t(known ? 1 : 2);
            f.seam_problem_pixels[p] |= flag;
            f.seam_problem_pixels[q] |= flag;
        }
    }
}
bool clipped(const std::array<float, 3> &rgb) {
    return std::any_of(rgb.begin(), rgb.end(), [](auto v) { return v < 0 || v > 1; });
}
bool cut(Context &context, const NativeRepairConfig &config, std::size_t a, std::size_t b, std::size_t x0,
         std::size_t y0, std::size_t x1, std::size_t y1) {
    auto &f = context.f;
    auto &stats = f.repair;
    const auto width = f.canvas.width, height = f.canvas.height;
    const auto rw = x1 - x0 + 1, rh = y1 - y0 + 1, roi = rw * rh;
    if (roi > config.maximum_nodes) {
        ++stats.budget_refusals;
        return false;
    }
    std::vector<int> node(roi, -1);
    std::vector<std::size_t> pixels;
    for (std::size_t y = y0; y <= y1; ++y)
        for (std::size_t x = x0; x <= x1; ++x) {
            const auto p = y * width + x;
            if (f.source_index[p] == a || f.source_index[p] == b) {
                node[(y - y0) * rw + x - x0] = int(pixels.size());
                pixels.push_back(p);
            }
        }
    if (pixels.empty())
        return false;
    if (pixels.size() > config.maximum_work_nodes - stats.work_nodes) {
        ++stats.budget_refusals;
        return false;
    }
    stats.work_nodes += pixels.size();
    ++stats.attempted_cuts;
    stats.maximum_cut_nodes = std::max(stats.maximum_cut_nodes, pixels.size());
    std::vector<std::array<std::optional<NativeRepairSample>, 2>> colours(pixels.size());
    std::vector<double> cost_a(pixels.size()), cost_b(pixels.size());
    std::vector<std::uint8_t> allowed(pixels.size());
    std::vector<std::uint32_t> groups(pixels.size());
    const auto number = [&](std::size_t p) -> int {
        const auto x = p % width, y = p / width;
        return x >= x0 && x <= x1 && y >= y0 && y <= y1 ? node[(y - y0) * rw + x - x0] : -1;
    };
    for (std::size_t i = 0; i < pixels.size(); ++i) {
        const auto p = pixels[i];
        colours[i] = {context.get(a, p), context.get(b, p)};
        allowed[i] = std::uint8_t((colours[i][0] ? 1 : 0) | (colours[i][1] ? 2 : 0));
        cost_a[i] = f.source_index[p] == a ? 0 : config.keep_cost;
        cost_b[i] = f.source_index[p] == b ? 0 : config.keep_cost;
    }
    const auto observation = [&](std::size_t source, std::size_t p) -> std::optional<NativeRepairSample> {
        const auto i = number(p);
        if (i >= 0 && (source == a || source == b))
            return colours[std::size_t(i)][source == b ? 1 : 0];
        return context.get(source, p);
    };
    const auto safe = [&](std::size_t p, std::size_t q, std::size_t first, std::size_t second) {
        if (first == second)
            return true;
        const auto ap = observation(first, p), aq = observation(first, q), bp = observation(second, p),
                   bq = observation(second, q);
        if (!ap || !bq)
            return false;
        const bool ga = ap && aq, gb = bp && bq;
        if (!ga && !gb)
            return false;
        double excess = 0;
        for (std::size_t c = 0; c < 3; ++c) {
            double g = 0;
            if (ga)
                g = std::abs(double(ap->colour[c]) - aq->colour[c]);
            if (gb)
                g = std::max(g, std::abs(double(bp->colour[c]) - bq->colour[c]));
            excess = std::max(excess, std::abs(double(ap->colour[c]) - bq->colour[c]) - g);
        }
        return excess <= f.conflict_threshold;
    };
    std::vector<DirectedSeamEdge> edges;
    for (std::size_t i = 0; i < pixels.size(); ++i) {
        const auto p = pixels[i];
        neighbours(p, width, height, [&](auto q) {
            const auto fixed = f.source_index[q];
            if (fixed == 255)
                return;
            const auto j = number(q);
            if (j < 0) {
                if ((allowed[i] & 1) && !safe(p, q, a, fixed))
                    allowed[i] &= std::uint8_t(~1U);
                if ((allowed[i] & 2) && !safe(p, q, b, fixed))
                    allowed[i] &= std::uint8_t(~2U);
                return;
            }
            if (std::size_t(j) <= i)
                return;
            double difference = 0;
            for (const auto v : {i, std::size_t(j)})
                if (colours[v][0] && colours[v][1]) {
                    double d = 0;
                    for (std::size_t c = 0; c < 3; ++c)
                        d = std::max(d, std::abs(double(colours[v][0]->colour[c]) - colours[v][1]->colour[c]));
                    difference += .5 * d;
                }
            edges.push_back({i, std::size_t(j), config.smoothness + difference, config.smoothness + difference,
                             bool((allowed[i] & 1) && (allowed[std::size_t(j)] & 2)) ? safe(p, q, a, b) : false,
                             bool((allowed[i] & 2) && (allowed[std::size_t(j)] & 1)) ? safe(p, q, b, a) : false});
        });
    }
    if (std::find(allowed.begin(), allowed.end(), 0) != allowed.end()) {
        ++stats.infeasible_cuts;
        return false;
    }
    const auto result = grouped_directed_binary_cut(cost_a, cost_b, edges, groups, allowed);
    if (!result.constraints_satisfied) {
        ++stats.infeasible_cuts;
        return false;
    }
    const auto label = [&](std::size_t p) {
        const auto i = number(p);
        return i < 0 ? std::size_t(f.source_index[p]) : (result.labels[std::size_t(i)] == 1 ? a : b);
    };
    for (auto p : pixels)
        neighbours(p, width, height, [&](auto q) {
            if (f.source_index[q] != 255 && !safe(p, q, label(p), label(q)))
                throw std::logic_error("Native directed cut violated its exact transition constraints");
        });
    ++stats.feasible_cuts;
    bool changed = false;
    for (std::size_t i = 0; i < pixels.size(); ++i) {
        const auto p = pixels[i], old = std::size_t(f.source_index[p]), next = result.labels[i] == 1 ? a : b;
        if (old == next)
            continue;
        const auto &before = colours[i][old == b ? 1 : 0], &after = colours[i][next == b ? 1 : 0];
        if (!before || !after)
            throw std::logic_error("Native repair lost selected observation");
        if (before->native_clipped != after->native_clipped) {
            if (after->native_clipped)
                ++f.selected_native_clipped_taps;
            else
                --f.selected_native_clipped_taps;
        }
        const auto was_clipped = clipped(f.linear_rgb[p]), now_clipped = clipped(after->colour);
        if (was_clipped != now_clipped) {
            if (now_clipped)
                ++f.display_clipped_pixels;
            else
                --f.display_clipped_pixels;
        }
        --f.selected_source_pixels[old];
        ++f.selected_source_pixels[next];
        f.source_index[p] = std::uint8_t(next);
        f.linear_rgb[p] = after->colour;
        ++stats.source_changes;
        changed = true;
    }
    return changed;
}
} // namespace
void validate_native_repair_config(const NativeRepairConfig &c) {
    if (!c.radius || c.radius > c.maximum_radius || c.maximum_radius > 64 || !c.maximum_nodes ||
        c.maximum_nodes > 300'000 || !c.maximum_work_nodes || c.maximum_work_nodes > 32'000'000 || !c.maximum_rounds ||
        c.maximum_rounds > 8 || !c.maximum_seed_pixels || c.maximum_seed_pixels > 2'000'000 ||
        !std::isfinite(c.keep_cost) || c.keep_cost <= 0 || c.keep_cost > 16 || !std::isfinite(c.smoothness) ||
        c.smoothness < 0 || c.smoothness > 16)
        throw std::invalid_argument("Invalid native directed repair budget");
}
void repair_native_primary_seams(NativePrimaryComposition &f, const NativeRepairConfig &config,
                                 const NativeRepairSampler &sample) {
    validate_native_repair_config(config);
    if (!config.enabled)
        return;
    const auto width = f.canvas.width, height = f.canvas.height, area = checked_area(width, height),
               sources = f.coordinates.grids.size();
    if (area > 32'000'000 || sources < 5 || sources > 15 || f.source_index.size() != area ||
        f.linear_rgb.size() != area || f.coverage_bits.size() != area || f.seam_problem_pixels.size() != area ||
        !sample)
        throw std::invalid_argument("Invalid native repair field");
    if (f.selected_source_pixels.size() != sources)
        throw std::invalid_argument("Native repair lost source counts");
    for (std::size_t p = 0; p < area; ++p) {
        const auto label = f.source_index[p];
        if ((label == 255) != (f.coverage_bits[p] == 0) ||
            (label != 255 && (label >= sources || !(f.coverage_bits[p] & (1U << label)))) ||
            f.seam_problem_pixels[p] > 3 || (f.seam_problem_pixels[p] && label == 255))
            throw std::invalid_argument("Invalid native repair provenance");
    }
    f.repair = NativeRepairStatistics{};
    f.seam_supported = false;
    f.repair.initial_conflicts = f.conflicting_seam_edges;
    f.repair.initial_unknown = f.unknown_seam_edges;
    const auto baseline = f.source_index;
    Context context{f, sample};
    f.repair.status = "native_local_constraints_unresolved";
    auto radius = config.radius;
    for (std::size_t round = 0; round < config.maximum_rounds; ++round) {
        const auto bad =
            std::count_if(f.seam_problem_pixels.begin(), f.seam_problem_pixels.end(), [](auto v) { return v != 0; });
        if (!bad) {
            f.repair.status = "native_directed_constraints_repaired";
            break;
        }
        if (std::size_t(bad) > config.maximum_seed_pixels) {
            ++f.repair.budget_refusals;
            f.repair.status = "native_repair_seed_budget_exhausted";
            break;
        }
        ++f.repair.rounds;
        auto remaining = f.seam_problem_pixels;
        const auto before = f.repair.source_changes;
        for (std::size_t first = 0; first < area; ++first) {
            if (!remaining[first])
                continue;
            std::vector<std::size_t> queue{first};
            remaining[first] = 0;
            std::size_t min_x = width - 1, min_y = height - 1, max_x = 0, max_y = 0;
            for (std::size_t k = 0; k < queue.size(); ++k) {
                const auto p = queue[k], x = p % width, y = p / width;
                min_x = std::min(min_x, x);
                min_y = std::min(min_y, y);
                max_x = std::max(max_x, x);
                max_y = std::max(max_y, y);
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx) {
                        const auto xx = static_cast<long long>(x) + dx, yy = static_cast<long long>(y) + dy;
                        if (xx < 0 || yy < 0 || xx >= static_cast<long long>(width) ||
                            yy >= static_cast<long long>(height))
                            continue;
                        const auto q = std::size_t(yy) * width + std::size_t(xx);
                        if (remaining[q]) {
                            remaining[q] = 0;
                            queue.push_back(q);
                        }
                    }
            }
            std::array<bool, 225> pairs{};
            for (auto p : queue) {
                const auto a = f.source_index[p];
                if (a == 255)
                    continue;
                neighbours(p, width, height, [&](auto q) {
                    const auto b = f.source_index[q];
                    if (b == 255 || a == b || context.safe(p, q, a, b))
                        return;
                    pairs[std::min(a, b) * 15 + std::max(a, b)] = true;
                });
            }
            f.repair.maximum_radius_used = std::max(f.repair.maximum_radius_used, radius);
            const auto x0 = min_x > radius ? min_x - radius : 0, y0 = min_y > radius ? min_y - radius : 0;
            const auto x1 = max_x + std::min(radius, width - 1 - max_x),
                       y1 = max_y + std::min(radius, height - 1 - max_y);
            for (std::size_t a = 0; a < sources; ++a)
                for (std::size_t b = a + 1; b < sources; ++b)
                    if (pairs[a * 15 + b]) {
                        if (f.repair.work_nodes >= config.maximum_work_nodes) {
                            f.repair.status = "native_repair_work_budget_exhausted";
                            break;
                        }
                        (void)cut(context, config, a, b, x0, y0, x1, y1);
                    }
        }
        refresh_problems(context);
        if (f.repair.source_changes == before) {
            if (radius < config.maximum_radius && f.repair.work_nodes < config.maximum_work_nodes) {
                radius = std::min(2 * radius, config.maximum_radius);
                continue;
            }
            break;
        }
    }
    f.repair.changed_pixels = 0;
    for (std::size_t p = 0; p < area; ++p)
        f.repair.changed_pixels += baseline[p] != f.source_index[p];
    if (std::none_of(f.seam_problem_pixels.begin(), f.seam_problem_pixels.end(), [](auto v) { return v != 0; }))
        f.repair.status = "native_directed_constraints_repaired";
}
} // namespace panorama
