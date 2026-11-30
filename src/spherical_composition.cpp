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
#include <unordered_set>

namespace panorama {
namespace {
using Channels = std::array<double, 3>;
constexpr std::uint8_t no_source = 255;
constexpr std::size_t no_node = std::numeric_limits<std::size_t>::max();
constexpr double conflict = .06;

struct Sources {
    std::size_t count;
    const SphericalSourceSampler &sample;
    std::array<double, 256> linear{};
    std::optional<Channels> colour(std::size_t f,std::size_t pixel,std::size_t width,
                                   std::span<const Channels> gains) const {
        const auto value = sample(f,pixel,width);
        if (!value)
            return {};
        auto colour = value->linear_rgb;
        for (std::size_t c = 0; c < 3; ++c)
            colour[c] *= gains[f][c];
        return colour;
    }
};

constexpr std::size_t colour_width = 256;
std::size_t seam_width_for(const SphericalCompositionConfig &config) {
    auto width = config.width;
    while (width*(width/2) > config.maximum_seam_nodes)
        width = (width/4)*2;
    return width;
}
Direction3d spherical_ray(std::size_t p,std::size_t width,double offset) {
    auto angles = Point2d{((p%width+.5)/width-.5)*2*std::numbers::pi,
                          (.5-(p/width+.5)/(width/2))*std::numbers::pi};
    angles.x = std::remainder(angles.x+offset,2*std::numbers::pi);
    return angles_direction(angles);
}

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
    constexpr auto width = colour_width;
    const auto n = sources.count;
    const radiometry::FitConfig policy;
    std::vector<std::array<ColourPairChannel, 3>> by_pair(n * n);
    std::vector<std::optional<Channels>> sampled(n);
    for (std::size_t y = 0; y < width / 2; ++y)
        for (std::size_t x = 0; x < width; ++x) {
            const bool validation = (x / 4 + y / 4) % 2 == 1;
            std::ranges::fill(sampled,std::nullopt);
            for (std::size_t f = 0; f < n; ++f)
                if (const auto p = sources.sample(f,y*width+x,width))
                    sampled[f] = p->linear_rgb;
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

template<class Has,class Visit> void visit_patch_components(std::size_t width,std::size_t area,Has present,Visit visit) {
    std::vector<bool> visited(area);
    std::vector<std::size_t> component;
    for (std::size_t i=0;i<area;++i) {
        if (!present(i) || visited[i])
            continue;
        component.clear();
        component.push_back(i);
        visited[i]=true;
        for (std::size_t j=0;j<component.size();++j)
            visit_incident(component[j],width,[&](std::size_t p,bool) {
                if (present(p) && !visited[p]) {
                    visited[p]=true;
                    component.push_back(p);
                }
            });
        visit(std::span<const std::size_t>(component));
    }
}

struct Transition {
    std::uint8_t risk = 0;
    double excess = 0;
    bool failed() const { return risk >= 2; }
};

Transition transition(const Sources &sources, const SphericalComposition &out,
                      std::size_t a, std::size_t b, std::uint8_t first, std::uint8_t second,
                      SphericalExtensionColour colour=SphericalExtensionColour::source_gradient,
                      const SphericalExtensionWitness &shared_footprint={}) {
    if (first == second || first == no_source || second == no_source)
        return {};
    const auto width = out.rgb.width;
    const auto visible_a = sources.colour(first,a,width,out.applied_gains);
    const auto visible_b = sources.colour(second,b,width,out.applied_gains);
    if (!visible_a || !visible_b)
        throw std::logic_error("Selected spherical source disappeared");
    const auto peer_a = sources.colour(first,b,width,out.applied_gains);
    const auto peer_b = sources.colour(second,a,width,out.applied_gains);
    const bool overlap=colour==SphericalExtensionColour::absolute_jump && shared_footprint
        ? shared_footprint(a,b,first,second) : bool(peer_a || peer_b);
    if (!overlap)
        return {3, 0};
    double excess = 0;
    for (std::size_t c = 0; c < 3; ++c) {
        const auto gradient = std::max(peer_a ? std::abs((*peer_a)[c] - (*visible_a)[c]) : 0.,
                                       peer_b ? std::abs((*peer_b)[c] - (*visible_b)[c]) : 0.);
        const auto allowed=colour==SphericalExtensionColour::source_gradient ? gradient : 0.;
        excess = std::max(excess, std::abs((*visible_a)[c] - (*visible_b)[c]) - allowed);
    }
    return {std::uint8_t(excess > conflict ? 2 : 1), excess};
}

bool may_replace(Transition before, Transition after) {
    // No newly failing edge, no exchanging unknown and known failure, and
    // no increase in the measured excess of a retained conflict.
    return !after.failed() || (before.risk == after.risk && after.excess <= before.excess);
}

using PixelPair = std::array<std::size_t, 2>;

bool loses_highlight(const Channels &before,const Channels &after) {
    for (std::size_t c = 0; c < before.size(); ++c)
        if (before[c] < 1 && after[c] >= 1)
            return true;
    return false;
}

void repair_pair(const Sources &sources, SphericalComposition &out, std::array<std::uint8_t, 2> labels,
                 std::span<const PixelPair> seeds, std::size_t radius, std::size_t budget,
                 bool preserve_native_highlights) {
    const auto width = out.rgb.width, height = out.rgb.height;
    std::vector<std::size_t> pixels;
    std::unordered_map<std::size_t, std::size_t> indices;
    SphericalSourceMask label_mask;
    label_mask.set(labels[0]).set(labels[1]);
    const auto work_limit = 4 * budget;
    const auto add = [&](std::size_t p) {
        return out.owner[p] != no_source && label_mask.test(out.owner[p]) &&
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
        const auto alternative = old == labels[0] ? labels[1] : labels[0];
        const auto old_coordinate = sources.sample(old,p,width);
        const auto new_coordinate = sources.sample(alternative,p,width);
        if (!old_coordinate || !new_coordinate)
            throw std::logic_error("Repair label escaped its observed aperture");
        if (!introduced_clip(old_coordinate->linear_rgb,out.applied_gains[old]) &&
            introduced_clip(new_coordinate->linear_rgb,out.applied_gains[alternative]))
            allowed[i] &= old == labels[0] ? 1 : 2;
        if (preserve_native_highlights && loses_highlight(old_coordinate->linear_rgb,new_coordinate->linear_rgb))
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

void repair_with_common_sources(const Sources &sources,SphericalComposition &out,std::size_t budget) {
    if (sources.count <= 2)
        return;
    const auto width = out.rgb.width,work_limit = 4*budget;
    visit_neighbours(width,[&](std::size_t a,std::size_t b,bool) {
        if (out.repair_work_nodes >= work_limit ||
            !transition(sources,out,a,b,out.owner[a],out.owner[b]).failed())
            return;
        const auto shared = out.coverage[a]&out.coverage[b];
        std::vector<std::size_t> preferred;
        std::uint8_t selected = no_source;
        for (std::uint8_t f = 0; f < sources.count && out.repair_work_nodes < work_limit; ++f) {
            if (f == out.owner[a] || f == out.owner[b] || !shared.test(f))
                continue;
            std::vector<std::size_t> trial{a,b};
            std::unordered_set<std::size_t> visited{a,b};
            bool feasible = true;
            for (std::size_t i = 0; i < trial.size() && feasible; ++i) {
                if (out.repair_work_nodes == work_limit) {
                    ++out.repair_budget_refusals;
                    feasible = false;
                    break;
                }
                ++out.repair_work_nodes;
                const auto p = trial[i];
                const auto incumbent = out.owner[p];
                const auto old = sources.sample(incumbent,p,width),replacement = sources.sample(f,p,width);
                if (!old || !replacement || loses_highlight(old->linear_rgb,replacement->linear_rgb) ||
                    (!introduced_clip(old->linear_rgb,out.applied_gains[incumbent]) &&
                     introduced_clip(replacement->linear_rgb,out.applied_gains[f]))) {
                    feasible = false;
                    break;
                }
                visit_incident(p,width,[&](std::size_t q,bool wrap) {
                    if (!feasible || visited.contains(q) || out.owner[q] == no_source)
                        return;
                    out.repair_wrap_edges += wrap;
                    if (may_replace(transition(sources,out,p,q,incumbent,out.owner[q]),
                                    transition(sources,out,p,q,f,out.owner[q])))
                        return;
                    // An invalid boundary can disappear by joining q to the
                    // same observed photograph. Otherwise reject the move.
                    if (trial.size() >= budget || (!preferred.empty() && trial.size()+1 >= preferred.size())) {
                        out.repair_budget_refusals += trial.size() >= budget;
                        feasible = false;
                        return;
                    }
                    visited.insert(q);
                    trial.push_back(q);
                });
            }
            if (feasible && (preferred.empty() || trial.size() < preferred.size())) {
                preferred = std::move(trial);
                selected = f;
            }
            if (preferred.size() == 2)
                break;
        }
        if (preferred.empty())
            return;
        // They now share one source at the failing edge; only the audited
        // exterior boundaries remain. Commit the whole move together.
        for (const auto p : preferred)
            out.owner[p] = selected;
        ++out.common_source_repairs;
        ++out.repair_adopted_cuts;
    });
}

void audit_and_repair(const Sources &sources, SphericalComposition &out, const SphericalCompositionConfig &config) {
    const auto n=sources.count;
    std::vector<std::vector<PixelPair>> seeds(n*n);
    const auto width = out.rgb.width;
    const auto budget = config.maximum_repair_nodes;
    const auto collect = [&](bool first_pass) {
        for (auto &group : seeds)
            group.clear();
        std::size_t count = 0;
        bool seed_limit = false;
        visit_neighbours(width, [&](std::size_t a, std::size_t b, bool) {
            const auto first = out.owner[a], second = out.owner[b];
            const auto t = transition(sources, out, a, b, first, second);
            if (first_pass) {
                out.initial_conflicting_seams += t.risk == 2;
                out.initial_unmeasured_seams += t.risk == 3;
            }
            if (!config.refine_seams || !t.failed())
                return;
            if (count == budget) {
                seed_limit = true;
                return;
            }
            ++count;
            seeds[n * std::min(first, second) + std::max(first, second)].push_back({a, b});
        });
        out.repair_budget_refusals += seed_limit;
        return !seed_limit && count != 0;
    };
    if (!collect(true))
        return;
    const auto before = out.owner;
    const auto initial_radius = std::min<std::size_t>(12, 3 * ((width + out.seam_width - 1) / out.seam_width));
    const auto square_radius = (std::size_t(std::sqrt(double(budget))) - 1) / 2;
    const auto maximum_radius = std::max(initial_radius, std::min(square_radius, (width - 1) / 2));
    // A larger neighbourhood can route around a bright region that fills
    // the first window. Re-seed only after a successful move and share the
    // same global node budget across all radii.
    for (auto radius = initial_radius; radius <= maximum_radius && out.repair_work_nodes < 4 * budget; radius *= 2) {
        const auto adopted = out.repair_adopted_cuts;
        for (std::uint8_t a = 0; a < sources.count; ++a)
            for (std::uint8_t b = a+1; b < sources.count; ++b)
                if (!seeds[n*a+b].empty())
                    repair_pair(sources, out, {a, b}, seeds[n*a+b], radius, budget, radius > initial_radius);
        if (radius <= maximum_radius / 2 && out.repair_adopted_cuts != adopted && !collect(false))
            break;
    }
    repair_with_common_sources(sources,out,budget);
    for (std::size_t p = 0; p < before.size(); ++p)
        out.repaired_source_pixels += before[p] != out.owner[p];
}

std::vector<std::uint8_t> choose_sources(const Sources &sources, std::size_t width, SphericalComposition &out) {
    const auto n = sources.count, area = width * (width / 2);
    std::vector<std::size_t> nodes(area, no_node);
    std::vector<double> disagreement(area);
    std::vector<double> unaries;
    std::vector<SphericalSourceMask> allowed;
    std::vector<double> cost(n);
    for (std::size_t p = 0; p < area; ++p) {
        std::ranges::fill(cost,0.);
        Channels low{1e9, 1e9, 1e9}, high{};
        SphericalSourceMask mask = 0;
        for (std::size_t f = 0; f < n; ++f)
            if (const auto value = sources.sample(f,p,width)) {
                mask.set(f);
                cost[f] = .04 * value->priority;
                const auto &rgb = value->linear_rgb;
                for (std::size_t c = 0; c < 3; ++c) {
                    const auto value = rgb[c] * out.applied_gains[f][c];
                    low[c] = std::min(low[c], value);
                    high[c] = std::max(high[c], value);
                }
            }
        if (mask.none())
            continue;
        for (std::size_t c = 0; c < 3; ++c)
            disagreement[p] = std::max(disagreement[p], high[c] - low[c]);
        nodes[p] = allowed.size();
        allowed.push_back(mask);
        unaries.insert(unaries.end(), cost.begin(), cost.end());
    }
    std::vector<SeamEdge> edges;
    edges.reserve(2 * allowed.size());
    visit_neighbours(width, [&](std::size_t a, std::size_t b, bool wrap) {
        if (nodes[a] != no_node && nodes[b] != no_node) {
            edges.push_back({nodes[a], nodes[b], .003 + .25 * std::max(disagreement[a], disagreement[b])});
            out.cut_wrap_edges += wrap;
        }
    });
    const auto result=minimum_multilabel_spherical_cut(unaries,n,edges,allowed,8);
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

std::vector<std::size_t> spherical_sample_widths(const SphericalCompositionConfig &config) {
    if (config.width < 16 || config.width > 4000 || config.width%2 ||
        config.maximum_seam_nodes < 128 || config.maximum_seam_nodes > 200000)
        throw std::invalid_argument("Invalid spherical sample grid");
    std::vector<std::size_t> widths{colour_width,seam_width_for(config),config.width};
    std::ranges::sort(widths);
    widths.erase(std::unique(widths.begin(),widths.end()),widths.end());
    return widths;
}
SphericalComposition compose_spherical_samples(std::size_t n,const SphericalSourceSampler &sample,
                                                const SphericalCompositionConfig &config) {
    const auto width = config.width;
    if (n < 2 || n > maximum_spherical_sources || !sample || width < 16 || width > 4000 || width % 2 ||
        config.maximum_seam_nodes < 128 || config.maximum_seam_nodes > 200000 ||
        config.maximum_repair_nodes == 0 || config.maximum_repair_nodes > 131072 ||
        !std::isfinite(config.longitude_offset) || std::abs(config.longitude_offset) > std::numbers::pi)
        throw std::invalid_argument("Invalid spherical composition budget");
    Sources sources{n,sample,{}};
    for (std::size_t i = 0; i < 256; ++i)
        sources.linear[i] = srgb_to_linear(i / 255.);

    SphericalComposition out;
    fit_colour(sources, out);
    out.seam_width = seam_width_for(config);
    const auto coarse = choose_sources(sources, out.seam_width, out);

    const auto area = width * (width / 2);
    out.rgb = {width, width / 2, std::vector<std::uint8_t>(3 * area)};
    out.coverage.resize(area);
    out.owner.resize(area, no_source);
    out.seam_risk.resize(area);
    out.nearest_owner.resize(area,no_source);
    out.nearest_seam_risk.resize(area);
    for (std::size_t p = 0; p < area; ++p) {
        const auto x = p % width, y = p / width;
        const auto coarse_x = (2*x + 1) * out.seam_width / (2*width);
        const auto coarse_y = (2*y + 1) * out.seam_width / (2*width);
        const auto preferred = coarse[coarse_y * out.seam_width + coarse_x];
        double lowest = 1e9;
        double nearest = 1e9;
        for (std::size_t f = 0; f < n; ++f)
            if (const auto q = sources.sample(f,p,width)) {
                out.coverage[p].set(f);
                if (q->priority < nearest) {
                    out.nearest_owner[p] = std::uint8_t(f);
                    nearest = q->priority;
                }
                const auto cost = f == preferred ? -1 : q->priority;
                if (cost < lowest) {
                    out.owner[p] = std::uint8_t(f);
                    lowest = cost;
                }
            }
        if (out.owner[p] == no_source)
            continue;
        ++out.covered;
        out.overlaps += out.coverage[p].count() > 1;
        out.coverage_fallback_pixels += out.owner[p] != preferred;
    }
    if (config.protect_nearest_seams) {
        for (std::size_t p = 0; p < area; ++p) {
            const auto a = out.nearest_owner[p],b = out.owner[p];
            if (a == b)
                continue;
            const auto before = sources.sample(a,p,width),after = sources.sample(b,p,width);
            if (!before || !after)
                throw std::logic_error("Coarse proposal changed spherical visibility");
            out.proposed_new_clips += !introduced_clip(before->linear_rgb,out.applied_gains[a]) &&
                                      introduced_clip(after->linear_rgb,out.applied_gains[b]);
        }
        visit_neighbours(width,[&](std::size_t a,std::size_t b,bool) {
            const auto prior = transition(sources,out,a,b,out.nearest_owner[a],out.nearest_owner[b]);
            const auto proposed = transition(sources,out,a,b,out.owner[a],out.owner[b]);
            out.proposed_worse_edges += !may_replace(prior,proposed);
        });
        if (!out.cut_converged || out.proposed_worse_edges || out.proposed_new_clips) {
            out.owner = out.nearest_owner;
            out.coarse_proposal_refused = true;
        }
    }
    audit_and_repair(sources, out, config);
    for (std::size_t p = 0; p < area; ++p) {
        const auto owner = out.owner[p];
        if (owner == no_source)
            continue;
        const auto coordinate = sources.sample(owner,p,width);
        if (!coordinate || !out.coverage[p].test(owner))
            throw std::logic_error("Repaired owner has no original sample");
        const auto &raw = coordinate->linear_rgb;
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
        const auto near_a = out.nearest_owner[a],near_b = out.nearest_owner[b];
        const auto prior = transition(sources,out,a,b,near_a,near_b);
        out.nearest_seam_edges += near_a != near_b;
        out.nearest_conflicting_seams += prior.risk == 2;
        out.nearest_unmeasured_seams += prior.risk == 3;
        out.nearest_seam_risk[a] = std::max(out.nearest_seam_risk[a],prior.risk);
        out.nearest_seam_risk[b] = std::max(out.nearest_seam_risk[b],prior.risk);
        if (first == second)
            return;
        ++out.seam_edges;
        out.wrap_seam_edges += wrap;
        const auto t = transition(sources, out, a, b, first, second);
        out.nearest_worse_edges += !may_replace(prior,t);
        out.conflicting_seams += t.risk == 2;
        out.unmeasured_seams += t.risk == 3;
        out.maximum_seam_excess = std::max(out.maximum_seam_excess, t.excess);
        out.seam_risk[a] = std::max(out.seam_risk[a], t.risk);
        out.seam_risk[b] = std::max(out.seam_risk[b], t.risk);
    });
    if (out.conflicting_seams > out.initial_conflicting_seams || out.unmeasured_seams > out.initial_unmeasured_seams)
        throw std::logic_error("Spherical repair increased the full-resolution failure count");
    if (config.protect_nearest_seams && out.nearest_worse_edges)
        throw std::logic_error("Guarded spherical seam worsened a nearest-source transition");
    return out;
}
SphericalComposition compose_spherical(std::span<const RgbImage> images,
                                        std::span<const RotationCamera> cameras,
                                        const SphericalCompositionConfig &config) {
    if (images.size() != cameras.size())
        throw std::invalid_argument("Spherical camera count differs from its RGB sources");
    std::size_t total = 0;
    for (std::size_t f = 0; f < images.size(); ++f) {
        const auto &im = images[f];
        const auto &k = cameras[f].intrinsics();
        const auto area = checked_area(im.width,im.height);
        if (im.width != k.width || im.height != k.height || area > maximum_original_image_pixels ||
            area > maximum_original_series_pixels-total || im.pixels.size() != 3*area)
            throw std::invalid_argument("Spherical camera aperture differs from its RGB source");
        total += area;
    }
    std::array<double,256> linear{};
    for (std::size_t i = 0; i < linear.size(); ++i)
        linear[i] = srgb_to_linear(i/255.);
    return compose_spherical_samples(images.size(),[&](std::size_t f,std::size_t p,std::size_t width)
        -> std::optional<SphericalSourceSample> {
        const auto q = cameras[f].original_coordinate(spherical_ray(p,width,config.longitude_offset));
        if (!q)
            return {};
        return SphericalSourceSample{reconstruct_native_border(images[f],q->x,q->y,linear,
                                      NativeBorderReconstruction::constant_edge).linear_rgb,
                                     distance_from_centre(cameras[f].intrinsics(),*q)};
    },config);
}
SphericalColourUpdateAudit audit_spherical_colour_update(const SphericalComposition &basis,
                                                         const SphericalSourceSampler &original,
                                                         const SphericalSourceSampler &alternative) {
    const auto width = basis.rgb.width,n = basis.applied_gains.size();
    if (!original || !alternative || !width || basis.rgb.height != width/2 ||
        basis.owner.size() != checked_area(width,basis.rgb.height) || n < 2 || n > maximum_spherical_sources)
        throw std::invalid_argument("Invalid fixed-owner colour comparison");
    SphericalComposition candidate;
    candidate.rgb.width = width;
    candidate.rgb.height = basis.rgb.height;
    candidate.applied_gains.resize(n,{1,1,1});
    const Sources before{n,original},after{n,alternative};
    SphericalColourUpdateAudit result;
    for (std::size_t i = 0; i < basis.owner.size(); ++i) {
        const auto f = basis.owner[i];
        if (f == no_source)
            continue;
        if (f >= n)
            throw std::invalid_argument("Unknown fixed spherical owner");
        const auto raw = original(f,i,width),proposed = alternative(f,i,width);
        if (!raw || !proposed)
            throw std::logic_error("Colour update changed source support");
        bool clipped = false;
        for (std::size_t c = 0; c < 3; ++c)
            clipped |= raw->linear_rgb[c] < 1 && raw->linear_rgb[c]*basis.applied_gains[f][c] <= 1 &&
                       proposed->linear_rgb[c] > 1;
        result.new_clipped_centres += clipped;
    }
    visit_neighbours(width,[&](std::size_t a,std::size_t b,bool) {
        const auto s = basis.owner[a],t = basis.owner[b];
        const auto old = transition(before,basis,a,b,s,t);
        const auto now = transition(after,candidate,a,b,s,t);
        result.worse_edges += !may_replace(old,now);
        result.conflicting_edges += now.risk == 2;
        result.unmeasured_edges += now.risk == 3;
    });
    return result;
}

SphericalCoverageExtension guard_spherical_coverage_extension(const SphericalComposition &basis,
                                                               std::span<const std::uint8_t> proposed,
                                                               const SphericalSourceSampler &observed,
                                                               SphericalExtensionColour colour,
                                                               const SphericalExtensionWitness &shared_footprint) {
    using Status = SphericalExtensionStatus;
    const auto width = basis.rgb.width,n = basis.applied_gains.size();
    if (!observed || width < 2 || width%2 || basis.rgb.height != width/2 ||
        basis.owner.size() != checked_area(width,basis.rgb.height) || proposed.size() != basis.owner.size() ||
        !n || n > maximum_spherical_sources)
        throw std::invalid_argument("Invalid spherical coverage extension");

    SphericalCoverageExtension result;
    result.status.resize(proposed.size(),Status::none);
    const Sources sources{n,observed};
    for (std::size_t p = 0; p < proposed.size(); ++p) {
        const auto old = basis.owner[p],candidate = proposed[p];
        if (old != no_source && (old >= n || candidate != no_source))
            throw std::invalid_argument("Coverage extension changed an existing spherical owner");
        if (candidate == no_source)
            continue;
        if (candidate >= n)
            throw std::invalid_argument("Unknown coverage extension owner");
        const auto sample = observed(candidate,p,width);
        if (!sample)
            throw std::logic_error("Coverage extension lacks a sampled original");
        const auto &gain = basis.applied_gains[candidate];
        bool clips = false;
        for (std::size_t c = 0; c < gain.size(); ++c)
            clips |= sample->linear_rgb[c] < 1 && sample->linear_rgb[c]*gain[c] >= 1;
        result.status[p] = clips ? Status::saturated : Status::adopted;
    }
    const auto failure = [](Transition t) {
        return t.risk == 3 ? Status::unmeasured : t.risk == 2 ? Status::excess : Status::none;
    };
    for (std::size_t p = 0; p < proposed.size(); ++p) {
        if (result.status[p] != Status::adopted)
            continue;
        visit_incident(p,width,[&](std::size_t q,bool) {
            const auto t = transition(sources,basis,p,q,proposed[p],basis.owner[q],colour,shared_footprint);
            result.status[p] = std::max(result.status[p],failure(t));
        });
    }

    // Evaluate new-to-new edges against the same eligibility snapshot.
    // Neither scan direction nor longitude wrap decides which endpoint stays.
    auto approved = result.status;
    visit_neighbours(width,[&](std::size_t a,std::size_t b,bool) {
        if (result.status[a] != Status::adopted || result.status[b] != Status::adopted)
            return;
        const auto status = failure(transition(sources,basis,a,b,proposed[a],proposed[b],colour,shared_footprint));
        approved[a] = std::max(approved[a],status);
        approved[b] = std::max(approved[b],status);
    });
    result.status = std::move(approved);
    visit_neighbours(width,[&](std::size_t a,std::size_t b,bool) {
        const bool added_a = result.status[a] == Status::adopted,added_b = result.status[b] == Status::adopted;
        if (!added_a && !added_b)
            return;
        const auto s = added_a ? proposed[a] : basis.owner[a],t = added_b ? proposed[b] : basis.owner[b];
        if (s == no_source || t == no_source || s == t)
            return;
        const auto measured = transition(sources,basis,a,b,s,t,colour,shared_footprint);
        if (measured.risk != 1)
            throw std::logic_error("Coverage extension retained an unsupported transition");
        ++result.added_source_edges;
        result.maximum_excess = std::max(result.maximum_excess,measured.excess);
    });
    return result;
}

SphericalReprojection guard_spherical_reprojection(
    const SphericalComposition &basis,const SphericalSourceSampler &original,
    std::span<const std::optional<SphericalReprojectionSample>> proposals) {
    const auto w = basis.rgb.width,n = basis.applied_gains.size();
    if (!original || w<2 || w%2 || basis.rgb.height!=w/2 || n<2 || n>maximum_spherical_sources ||
        basis.owner.size()!=checked_area(w,basis.rgb.height) || proposals.size()!=basis.owner.size())
        throw std::invalid_argument("Invalid fixed-owner spherical reprojection");
    const Sources before{n,original};
    std::vector<bool> valid(proposals.size());
    for (std::size_t p=0;p<proposals.size();++p) {
        const auto f = basis.owner[p];
        if (f!=no_source && f>=n)
            throw std::invalid_argument("Unknown spherical reprojection owner");
        if (!proposals[p])
            continue;
        const auto &s = *proposals[p];
        if (f==no_source || s.witness>=n || s.witness==f ||
            !std::ranges::all_of(s.linear_rgb,[](double c){return std::isfinite(c) && c>=0 && c<=1;}))
            throw std::invalid_argument("Invalid spherical reprojection sample");
        const auto old = original(f,p,w);
        const auto witness = original(s.witness,p,w);
        if (!old || !witness)
            throw std::invalid_argument("Spherical reprojection is outside an acquired overlap");
        const auto &gain = basis.applied_gains[f];
        valid[p] = !loses_highlight(old->linear_rgb,s.linear_rgb) &&
            (!introduced_clip(s.linear_rgb,gain) || introduced_clip(old->linear_rgb,gain));
    }
    SphericalReprojection out;
    out.accepted.resize(proposals.size());
    const SphericalSourceSampler candidate = [&](std::size_t f,std::size_t p,std::size_t width)
        -> std::optional<SphericalSourceSample> {
        auto s = original(f,p,width);
        if (proposals[p] && f==basis.owner[p])
            s->linear_rgb = proposals[p]->linear_rgb;
        return s;
    };
    const Sources after{n,candidate};
    const auto internal_edge = [&](std::size_t a,std::size_t b,std::uint8_t owner) {
        const auto oa = before.colour(owner,a,w,basis.applied_gains).value();
        const auto ob = before.colour(owner,b,w,basis.applied_gains).value();
        const auto na = after.colour(owner,a,w,basis.applied_gains).value();
        const auto nb = after.colour(owner,b,w,basis.applied_gains).value();
        Channels gradient;
        for (std::size_t c=0;c<gradient.size();++c)
            gradient[c] = std::abs(oa[c]-ob[c]);
        for (const auto p : {a,b})
            if (proposals[p]) {
                const auto f = proposals[p]->witness;
                const auto x = before.colour(f,a,w,basis.applied_gains),y = before.colour(f,b,w,basis.applied_gains);
                if (x && y)
                    for (std::size_t c=0;c<gradient.size();++c)
                        gradient[c] = std::max(gradient[c],std::abs((*x)[c]-(*y)[c]));
            }
        for (std::size_t c=0;c<gradient.size();++c)
            if (std::abs(na[c]-nb[c])-gradient[c]>conflict)
                return false;
        return true;
    };
    visit_patch_components(w,proposals.size(),[&](auto p) {return proposals[p].has_value();},[&](auto component) {
        ++out.components;
        bool allowed=true;
        for (const auto a : component) {
            allowed &= valid[a];
            visit_incident(a,w,[&](std::size_t b,bool) {
                const auto f = basis.owner[a],g = basis.owner[b];
                if (g==no_source)
                    return;
                allowed &= f==g ? internal_edge(a,b,f) :
                    may_replace(transition(before,basis,a,b,f,g),transition(after,basis,a,b,f,g));
            });
        }
        if (allowed)
            for (const auto p : component)
                out.accepted[p]=true;
        else
            ++out.rejected_components;
    });
    const SphericalSourceSampler retained = [&](std::size_t f,std::size_t p,std::size_t width) {
        return out.accepted[p] ? candidate(f,p,width) : original(f,p,width);
    };
    const Sources final{n,retained};
    visit_neighbours(w,[&](std::size_t a,std::size_t b,bool) {
        if (out.accepted[a] || out.accepted[b])
            ++out.touched_edges;
        const auto f = basis.owner[a],g = basis.owner[b];
        const auto old = transition(before,basis,a,b,f,g),now = transition(final,basis,a,b,f,g);
        out.conflicting_before += old.risk==2;
        out.conflicting_after += now.risk==2;
        out.unmeasured_before += old.risk==3;
        out.unmeasured_after += now.risk==3;
        if (!may_replace(old,now))
            throw std::logic_error("A committed reprojection worsened a protected source transition");
    });
    return out;
}

std::vector<bool> select_isolated_spherical_patch(std::size_t width,std::size_t height,
                                                  std::span<const std::uint8_t> pinned,
                                                  std::span<const std::uint8_t> candidate) {
    if (width<2 || width%2 || height!=width/2 || pinned.size()!=checked_area(width,height) ||
        pinned.size()!=candidate.size())
        throw std::invalid_argument("Invalid spherical patch masks");
    std::vector<bool> accepted(candidate.size());
    visit_patch_components(width,candidate.size(),[&](auto p) {return candidate[p]!=0;},[&](auto component) {
        bool separate=true;
        for (const auto p : component) {
            separate &= !pinned[p];
            visit_incident(p,width,[&](auto q,bool) {separate &= !pinned[q];});
        }
        if (separate)
            for (const auto p : component)
                accepted[p]=true;
    });
    return accepted;
}

namespace {
using OwnerMask=SphericalSourceMask;
OwnerMask owner_bit(std::uint8_t camera) { return OwnerMask{}.set(camera); }

struct JointSeamProposal {
    std::vector<std::pair<std::size_t,std::uint8_t>> changes;
    std::size_t removed=0;
};

JointSeamProposal search_joint_seam(const Sources &source,const SphericalComposition &basis,
        std::span<const std::uint8_t> owner,std::span<const std::uint8_t> locked,
        std::size_t a,std::size_t b,int radius,std::size_t maximum_work,std::size_t &work) {
    const auto w=basis.rgb.width;
    struct Node {std::size_t pixel;int distance;OwnerMask domain;};
    struct Rule {
        std::size_t left,right;
        std::vector<OwnerMask> forward,reverse;
    };
    const auto domain_at=[&](std::size_t p) {
        const auto incumbent=owner[p];
        auto result=owner_bit(incumbent);
        if (locked[p])
            return result;
        const auto old=source.sample(incumbent,p,w);
        if (!old)
            throw std::logic_error("Frozen owner lost its measured sample");
        for (std::uint8_t f=0;f<source.count;++f) {
            if (f==incumbent)
                continue;
            const auto next=source.sample(f,p,w);
            if (next && !loses_highlight(old->linear_rgb,next->linear_rgb) &&
                (!introduced_clip(next->linear_rgb,basis.applied_gains[f]) ||
                 introduced_clip(old->linear_rgb,basis.applied_gains[incumbent])))
                result|=owner_bit(f);
        }
        return result;
    };
    std::vector<Node> nodes{{a,0,domain_at(a)},{b,0,domain_at(b)}};
    std::unordered_map<std::size_t,std::size_t> index{{a,0},{b,1}};
    for (std::size_t cursor=0;cursor<nodes.size();++cursor) {
        const auto node=nodes[cursor];
        if (node.distance==radius)
            continue;
        visit_incident(node.pixel,w,[&](auto q,bool) {
            if (owner[q]==no_source || index.contains(q))
                return;
            const auto domain=domain_at(q);
            if (domain.count()==1)
                return;
            index.emplace(q,nodes.size());
            nodes.push_back({q,node.distance+1,domain});
        });
    }
    if (nodes.size()>maximum_work-work) {
        work=maximum_work;
        return {};
    }
    work+=nodes.size();
    std::vector<Rule> rules;
    for (std::size_t i=0;i<nodes.size();++i) {
        auto &node=nodes[i];
        const auto p=node.pixel;
        visit_incident(p,w,[&](auto q,bool) {
            if (owner[q]==no_source)
                return;
            const auto prior=transition(source,basis,p,q,owner[p],owner[q]);
            const auto found=index.find(q);
            if (found==index.end()) {
                for (std::uint8_t f=0;f<source.count;++f)
                    if (node.domain.test(f) &&
                        !may_replace(prior,transition(source,basis,p,q,f,owner[q])))
                        node.domain.reset(f);
                return;
            }
            const auto j=found->second;
            if (j<=i)
                return;
            const bool target=i==0 && j==1;
            Rule rule{i,j,std::vector<OwnerMask>(source.count),std::vector<OwnerMask>(source.count)};
            for (std::uint8_t f=0;f<source.count;++f) {
                if (!node.domain.test(f))
                    continue;
                for (std::uint8_t g=0;g<source.count;++g) {
                    if (!nodes[j].domain.test(g))
                        continue;
                    const auto next=transition(source,basis,p,q,f,g);
                    if (may_replace(prior,next) && (!target || !next.failed())) {
                        rule.forward[f].set(g);
                        rule.reverse[g].set(f);
                    }
                }
            }
            rules.push_back(std::move(rule));
        });
    }
    std::vector<OwnerMask> initial;
    for (const auto &node:nodes)
        initial.push_back(node.domain);
    const auto revise=[](OwnerMask domain,const OwnerMask &peer,const std::vector<OwnerMask> &table) {
        for (std::size_t f=0;f<table.size();++f)
            if (domain.test(f) && (table[f]&peer).none())
                domain.reset(f);
        return domain;
    };
    std::vector<std::uint8_t> placement(nodes.size());
    const auto search_limit=std::min(maximum_work,work+512);
    const auto solve=[&](const auto &self,std::vector<OwnerMask> domain) -> bool {
        if (work==search_limit)
            return false;
        ++work;
        bool changed;
        do {
            changed=false;
            for (const auto &rule:rules) {
                auto &a=domain[rule.left],&b=domain[rule.right];
                const auto left=revise(a,b,rule.forward),right=revise(b,left,rule.reverse);
                if (left.none() || right.none())
                    return false;
                changed|=a!=left || b!=right;
                a=left;
                b=right;
            }
        } while (changed);
        for (std::size_t i=0;i<nodes.size();++i) {
            if (domain[i].none())
                return false;
            const auto incumbent=owner[nodes[i].pixel];
            placement[i]=incumbent;
            if (!domain[i].test(incumbent)) {
                std::uint8_t first=0;
                while (!domain[i].test(first))
                    ++first;
                placement[i]=first;
            }
        }
        const auto conflict=std::ranges::find_if(rules,[&](const Rule &rule) {
            return !rule.forward[placement[rule.left]].test(placement[rule.right]);
        });
        if (conflict==rules.end())
            return true;
        const auto best=[&](std::size_t p){return domain[p].count();};
        const auto branch=best(conflict->left)<=best(conflict->right) ? conflict->left:conflict->right;
        auto available=domain[branch];
        if (available.count()==1)
            throw std::logic_error("Arc consistency retained an incompatible singleton");
        const auto preferred=owner_bit(placement[branch]);
        domain[branch]=preferred;
        if (self(self,domain))
            return true;
        available.reset(placement[branch]);
        domain[branch]=available;
        return self(self,std::move(domain));
    };
    if (!solve(solve,std::move(initial)))
        return {};
    JointSeamProposal out;
    for (std::size_t i=0;i<nodes.size();++i) {
        const auto p=nodes[i].pixel;
        if (placement[i]==owner[p])
            continue;
        out.changes.emplace_back(p,placement[i]);
        visit_incident(p,w,[&](auto q,bool) {
            const auto found=index.find(q);
            const auto next=found==index.end() ? owner[q] : placement[found->second];
            if (next!=owner[q] && q<p)
                return;
            const auto before=transition(source,basis,p,q,owner[p],owner[q]);
            const auto after=transition(source,basis,p,q,placement[i],next);
            if (!may_replace(before,after))
                throw std::logic_error("Joint seam proposal escaped its certified transition");
            out.removed+=before.failed() && !after.failed();
        });
    }
    return out;
}
} // namespace

FrozenSphericalSeamRepair repair_frozen_spherical_seam(
    const SphericalComposition &basis,const SphericalSourceSampler &original,
    std::span<const std::uint8_t> protected_pixels,std::size_t maximum_work) {
    const auto width=basis.rgb.width,n=basis.applied_gains.size(),area=basis.owner.size();
    if (!original || width<2 || width%2 || basis.rgb.height!=width/2 || n<2 || n>maximum_spherical_sources ||
        area!=checked_area(width,basis.rgb.height) || protected_pixels.size()!=area ||
        !maximum_work || maximum_work>524288)
        throw std::invalid_argument("Invalid frozen spherical seam repair");
    const Sources source{n,original};
    FrozenSphericalSeamRepair out;
    out.conflicts_by_pair_before.resize(n*n);
    out.conflicts_by_pair_after.resize(n*n);
    out.owner=basis.owner;
    out.risk.resize(area);
    for (const auto f : out.owner)
        if (f!=no_source && f>=n)
            throw std::invalid_argument("Unknown frozen seam owner");
    const auto review = [&](bool before) {
        visit_neighbours(width,[&](std::size_t a,std::size_t b,bool) {
            const auto prior=transition(source,basis,a,b,basis.owner[a],basis.owner[b]);
            if (before) {
                out.conflicts_before+=prior.risk==2;
                out.unmeasured_before+=prior.risk==3;
                if (prior.risk==2) {
                    const auto f=basis.owner[a],g=basis.owner[b];
                    ++out.conflicts_by_pair_before[n*std::min(f,g)+std::max(f,g)];
                }
                return;
            }
            const auto next=transition(source,basis,a,b,out.owner[a],out.owner[b]);
            if (!may_replace(prior,next))
                throw std::logic_error("Frozen seam repair worsened an original observed edge");
            out.risk[a]=std::max(out.risk[a],next.risk);
            out.risk[b]=std::max(out.risk[b],next.risk);
            out.conflicts_after+=next.risk==2;
            out.unmeasured_after+=next.risk==3;
            if (!next.failed())
                return;
            const auto f=out.owner[a],g=out.owner[b];
            bool third_camera_covers_edge=false;
            for (std::uint8_t camera=0;camera<n && !third_camera_covers_edge;++camera)
                if (camera!=f && camera!=g)
                    third_camera_covers_edge=source.sample(camera,a,width) && source.sample(camera,b,width);
            // A risk-3 edge has no shared incumbent observation.
            out.unmeasured_without_common_camera+=next.risk==3 && !third_camera_covers_edge;
            if (next.risk==2) {
                ++out.conflicts_by_pair_after[n*std::min(f,g)+std::max(f,g)];
                out.conflicts_without_third_camera+=!third_camera_covers_edge;
                const auto first=source.sample(f,a,width).value(),second=source.sample(g,b,width).value();
                const auto saturated=[](double channel) {return channel>=1;};
                out.conflicts_with_saturated_owner+=std::ranges::any_of(first.linear_rgb,saturated) ||
                                                   std::ranges::any_of(second.linear_rgb,saturated);
            }
        });
    };
    review(true);
    std::vector<std::size_t> stamp(area);
    std::size_t attempt=0;
    const auto safe_sample = [&](std::uint8_t f,std::size_t p) {
        if (protected_pixels[p] || out.owner[p]==no_source || out.owner[p]==f)
            return false;
        const auto old=source.sample(out.owner[p],p,width),next=source.sample(f,p,width);
        return old && next && !loses_highlight(old->linear_rgb,next->linear_rgb) &&
            (!introduced_clip(next->linear_rgb,basis.applied_gains[f]) ||
             introduced_clip(old->linear_rgb,basis.applied_gains[out.owner[p]]));
    };
    const auto links = [&](std::size_t p,const auto &visit) {
        const auto x=p%width,row=p-x;
        visit(row+(x+width-1)%width,1U,2U);
        visit(row+(x+1)%width,2U,1U);
        if (p>=width)visit(p-width,4U,8U);
        if (p+width<area)visit(p+width,8U,4U);
    };
    auto remaining=out.conflicts_before+out.unmeasured_before;
    while (remaining && !out.budget_exhausted) {
        const auto moves=out.moves;
        for (std::uint8_t f=0;f<n && remaining && !out.budget_exhausted;++f) {
            std::vector<std::uint8_t> allowed(area),edges(area);
            for (std::size_t p=0;p<area;++p)
                allowed[p]=safe_sample(f,p);
            if (std::ranges::none_of(allowed,[](auto v) {return v!=0;}))
                continue;
            ++out.graph_passes;
            std::vector<std::size_t> blocked;
            visit_neighbours(width,[&](std::size_t a,std::size_t b,bool) {
                const auto x=out.owner[a],y=out.owner[b];
                if (x==f || y==f || x==no_source || y==no_source || (!allowed[a] && !allowed[b]))
                    return;
                const auto before=transition(source,basis,a,b,x,y);
                const auto vertical=b==a+width;
                if (allowed[a] && !may_replace(before,transition(source,basis,a,b,f,y))) {
                    edges[a]|=vertical ? 8 : 2;
                    if (!allowed[b])
                        blocked.push_back(a);
                }
                if (allowed[b] && !may_replace(before,transition(source,basis,a,b,x,f))) {
                    edges[b]|=vertical ? 4 : 1;
                    if (!allowed[a])
                        blocked.push_back(b);
                }
            });
            // Every path to an impossible switch also makes its ancestors
            // impossible. Propagate once instead of rewalking them per seam.
            for (const auto p : blocked)
                if (allowed[p]) {
                    allowed[p]=0;
                    ++out.blocked_switch_centres;
                }
            for (std::size_t j=0;j<blocked.size();++j)
                links(blocked[j],[&](std::size_t p,unsigned,unsigned incoming) {
                    if (allowed[p] && (edges[p]&incoming)) {
                        allowed[p]=0;
                        blocked.push_back(p);
                        ++out.blocked_switch_centres;
                    }
                });
            std::vector<std::size_t> proposal;
            visit_neighbours(width,[&](std::size_t a,std::size_t b,bool) {
                if (!remaining || out.budget_exhausted)
                    return;
                const auto x=out.owner[a],y=out.owner[b];
                if (!transition(source,basis,a,b,x,y).failed())
                    return;
                const bool left=allowed[a] && x!=f,right=allowed[b] && y!=f;
                proposal.clear();
                if (left && !transition(source,basis,a,b,f,y).failed())
                    proposal.push_back(a);
                else if (right && !transition(source,basis,a,b,x,f).failed())
                    proposal.push_back(b);
                else if (left && right)
                    proposal={a,b};
                else
                    return;
                ++attempt;
                for (const auto p : proposal)
                    stamp[p]=attempt;
                for (std::size_t i=0;i<proposal.size();++i) {
                    if (out.work_nodes==maximum_work) {
                        out.budget_exhausted=true;
                        return;
                    }
                    ++out.work_nodes;
                    const auto p=proposal[i];
                    links(p,[&](std::size_t q,unsigned outgoing,unsigned) {
                        if (!(edges[p]&outgoing) || out.owner[q]==f || stamp[q]==attempt)
                            return;
                        if (!allowed[q])
                            throw std::logic_error("An eligible seam path requires a forbidden switch");
                        stamp[q]=attempt;
                        proposal.push_back(q);
                    });
                }
                std::size_t removed=0;
                for (const auto p : proposal)
                    visit_incident(p,width,[&](std::size_t q,bool) {
                        if (stamp[q]==attempt && q<p)
                            return;
                        const auto before=transition(source,basis,p,q,out.owner[p],out.owner[q]);
                        const auto after=transition(source,basis,p,q,f,stamp[q]==attempt ? f : out.owner[q]);
                        if (!may_replace(before,after))
                            throw std::logic_error("A propagated candidate left an unsafe boundary");
                        removed+=before.failed() && !after.failed();
                    });
                if (!removed || removed>remaining)
                    throw std::logic_error("The propagated seam did not improve its seed");
                for (const auto p : proposal)
                    out.owner[p]=f;
                remaining-=removed;
                ++out.moves;
            });
        }
        if (out.moves==moves)
            break;
    }
    if (remaining && !out.budget_exhausted) {
        visit_neighbours(width,[&](std::size_t a,std::size_t b,bool) {
            if (!remaining || out.work_nodes==maximum_work ||
                !transition(source,basis,a,b,out.owner[a],out.owner[b]).failed())
                return;
            for (const auto radius:{1,2,4}) {
                if (out.work_nodes==maximum_work)
                    return;
                ++out.joint_trials;
                const auto proposal=search_joint_seam(source,basis,out.owner,protected_pixels,
                                                      a,b,radius,maximum_work,out.work_nodes);
                if (!proposal.removed)
                    continue;
                if (proposal.removed>remaining)
                    throw std::logic_error("Joint seam removed more failures than were measured");
                for (const auto &[pixel,owner]:proposal.changes)
                    out.owner[pixel]=owner;
                remaining-=proposal.removed;
                ++out.joint_moves;
                ++out.moves;
                return;
            }
        });
        out.budget_exhausted=out.work_nodes==maximum_work;
    }
    for (std::size_t p=0;p<area;++p)
        out.changed_pixels+=out.owner[p]!=basis.owner[p];
    review(false);
    return out;
}
} // namespace panorama
