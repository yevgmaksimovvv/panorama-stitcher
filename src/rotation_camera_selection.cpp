#include "panorama/rotation_camera_selection.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <map>
#include <numeric>
#include <stdexcept>
#include <tuple>

namespace panorama {
namespace {
struct Sets {
    std::vector<std::size_t> parent, size;
    explicit Sets(std::size_t n) : parent(n), size(n, 1) { std::iota(parent.begin(), parent.end(), 0); }
    std::size_t root(std::size_t i) {
        while (parent[i] != i) {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        return i;
    }
    bool join(std::size_t a, std::size_t b) {
        a = root(a);
        b = root(b);
        if (a == b)
            return false;
        if (size[a] < size[b])
            std::swap(a, b);
        parent[b] = a;
        size[a] += size[b];
        return true;
    }
};
struct Endpoint {
    std::size_t frame;
    Point2d p;
};
auto key(const Endpoint &p) { return std::tuple{p.frame, p.p.x, p.p.y}; }
SeriesFitMatch canonical(SeriesFitMatch m) {
    if (m.source > m.target) {
        std::swap(m.source, m.target);
        std::swap(m.points.left, m.points.right);
    }
    return m;
}
auto key(const SeriesFitMatch &m) {
    return std::tuple{m.source,        m.target,         m.points.left.x,
                      m.points.left.y, m.points.right.x, m.points.right.y};
}
double hull_fraction(std::vector<Point2d> p, const SeriesFrame &frame) {
    const auto less = [](auto a, auto b) { return std::tie(a.x, a.y) < std::tie(b.x, b.y); };
    const auto cross = [](auto a, auto b, auto c) {
        return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
    };
    std::sort(p.begin(), p.end(), less);
    p.erase(std::unique(p.begin(), p.end(), [](auto a, auto b) { return a.x == b.x && a.y == b.y; }),
            p.end());
    if (p.size() < 3)
        return 0;
    std::vector<Point2d> h;
    for (auto q : p) {
        while (h.size() > 1 && cross(h[h.size() - 2], h.back(), q) <= 0)
            h.pop_back();
        h.push_back(q);
    }
    const auto lower = h.size();
    for (std::size_t i = p.size() - 1; i-- > 0;) {
        auto q = p[i];
        while (h.size() > lower && cross(h[h.size() - 2], h.back(), q) <= 0)
            h.pop_back();
        h.push_back(q);
    }
    double area = 0;
    for (std::size_t i = 1; i < h.size(); ++i)
        area += h[i - 1].x * h[i].y - h[i - 1].y * h[i].x;
    return std::abs(area) / (2. * frame.width * frame.height);
}
struct Seed {
    bool connected = false;
    std::vector<Homography> tree, relaxed;
};
Seed training_seed(std::span<const SeriesFrame> frames, std::span<const SeriesFitMatch> training,
                   std::size_t reference) {
    struct Edge {
        std::size_t a, b, count;
        Homography h, inverse;
    };
    std::map<std::pair<std::size_t, std::size_t>, std::vector<PointPair>> pairs;
    for (const auto &m : training)
        pairs[{m.source, m.target}].push_back(m.points);
    std::vector<Edge> edges;
    for (const auto &[pair, points] : pairs) {
        if (points.size() < SeriesGraphConfig{}.minimum_support)
            continue;
        const auto h = fit_homography(points);
        const auto inverse = h ? invert_homography(*h) : std::nullopt;
        if (h && inverse)
            edges.push_back({pair.first, pair.second, points.size(), *h, *inverse});
    }
    std::sort(edges.begin(), edges.end(), [](const auto &a, const auto &b) {
        if (a.count != b.count)
            return a.count > b.count;
        return std::tie(a.a, a.b) < std::tie(b.a, b.b);
    });
    Sets components(frames.size());
    std::vector<Edge> tree;
    for (const auto &edge : edges)
        if (components.join(edge.a, edge.b))
            tree.push_back(edge);
    Seed out;
    if (tree.size() + 1 != frames.size())
        return out;
    out.tree.assign(frames.size(), identity_homography);
    std::vector<bool> reached(frames.size());
    reached[reference] = true;
    for (std::size_t round = 1; round < frames.size(); ++round)
        for (const auto &e : tree) {
            const auto add = [&](std::size_t parent, std::size_t child, const Homography &h) {
                if (reached[parent] && !reached[child]) {
                    const auto pose = multiply_homographies(out.tree[parent], h);
                    if (!pose)
                        return false;
                    out.tree[child] = *pose;
                    reached[child] = true;
                }
                return true;
            };
            if (!add(e.a, e.b, e.inverse) || !add(e.b, e.a, e.h))
                return Seed{};
        }
    if (!std::all_of(reached.begin(), reached.end(), [](bool v) { return v; }))
        return Seed{};
    out.connected = true;
    SeriesRefinementConfig relaxation;
    // Only sparse coordinates are fitted. The source size is independent of
    // the working-image budget used to construct the initial match graph.
    relaxation.maximum_image_pixels = maximum_original_image_pixels;
    relaxation.maximum_total_pixels = maximum_original_series_pixels;
    const auto fit = refine_series_projective(frames, training, out.tree, reference, relaxation);
    if (fit.improved_fit && fit.proposed.size() == frames.size())
        out.relaxed = fit.proposed;
    return out;
}
bool qualified(const RotationCameraBundle &fit) {
    return fit.converged && !fit.focal_domain_limited && !fit.lens_domain_limited &&
           !fit.numerically_stalled && fit.parameters && fit.numerical_rank == fit.parameters;
}
} // namespace
void validate_rotation_camera_selection_config(const RotationCameraSelectionConfig &c) {
    if (c.folds < 2 || c.folds > 8 || c.columns < 2 || c.columns > 32 || c.rows < 2 || c.rows > 32 ||
        !std::isfinite(c.grouping_radius) || c.grouping_radius <= 0 || c.grouping_radius > 16 ||
        c.minimum_validation_tracks_per_frame < 8 || c.minimum_validation_tracks_per_frame > 1000 ||
        !std::isfinite(c.minimum_validation_hull_fraction) || c.minimum_validation_hull_fraction <= 0 ||
        c.minimum_validation_hull_fraction > 1 || !c.maximum_group_distance_checks ||
        c.maximum_group_distance_checks > 128'000'000)
        throw std::invalid_argument("Invalid camera family validation protocol/work budget");
}
RotationCameraSelection select_rotation_camera_family(std::span<const SeriesFrame> frames,
                                                      std::span<const SeriesFitMatch> matches,
                                                      std::size_t reference,
                                                      const RotationCameraSelectionConfig &c,
                                                      const RotationCameraConfig &camera_config,
                                                      const RotationCameraBundleConfig &bundle_config) {
    validate_rotation_camera_selection_config(c);
    validate_rotation_camera_bundle_config(bundle_config);
    validate_rotation_camera_config(camera_config);
    if (frames.size() < 2 || frames.size() > 15 || reference >= frames.size() || matches.empty() ||
        matches.size() > bundle_config.maximum_matches ||
        bundle_config.shared_normalized_focal !=
            (camera_config.intrinsics == RotationCameraIntrinsics::shared_normalized_focal))
        throw std::invalid_argument("Invalid camera family fitting context");
    for (const auto &f : frames)
        if (f.width < 2 || f.height < 2 || checked_area(f.width, f.height) > maximum_original_image_pixels)
            throw std::invalid_argument("Invalid camera family sensor");
    RotationCameraSelection out;
    out.reference = reference;
    out.configuration = c;
    out.camera_configuration = camera_config;
    out.candidates[1].family = RotationCameraFamily::division;
    out.bundle_configuration = bundle_config;
    out.frames.assign(frames.begin(), frames.end());
    out.matches.assign(matches.begin(), matches.end());
    std::vector<SeriesFitMatch> ordered;
    std::vector<Endpoint> points;
    for (auto m : matches) {
        if (m.source >= frames.size() || m.target >= frames.size() || m.source == m.target ||
            !std::isfinite(m.weight) || m.weight <= 0 || m.weight > 1)
            throw std::invalid_argument("Invalid camera family observation");
        m = canonical(m);
        for (const auto &[f, p] : {std::pair{m.source, m.points.left}, std::pair{m.target, m.points.right}}) {
            if (!std::isfinite(p.x) || !std::isfinite(p.y) || p.x < -.5 || p.y < -.5 ||
                p.x > frames[f].width - .5 || p.y > frames[f].height - .5)
                throw std::invalid_argument("Camera family point outside native sensor");
            points.push_back({f, p});
        }
        ordered.push_back(m);
    }
    std::sort(ordered.begin(), ordered.end(), [](const auto &a, const auto &b) { return key(a) < key(b); });
    for (std::size_t i = 1; i < ordered.size(); ++i)
        if (key(ordered[i - 1]) == key(ordered[i]))
            throw std::invalid_argument(
                "Duplicate camera fitting correspondence is not independent evidence");
    std::sort(points.begin(), points.end(), [](const auto &a, const auto &b) { return key(a) < key(b); });
    points.erase(std::unique(points.begin(), points.end(),
                             [](const auto &a, const auto &b) { return key(a) == key(b); }),
                 points.end());
    const auto endpoint = [&](std::size_t frame, Point2d p) {
        return std::size_t(std::lower_bound(points.begin(), points.end(), Endpoint{frame, p},
                                            [](const auto &a, const auto &b) { return key(a) < key(b); }) -
                           points.begin());
    };
    Sets sets(points.size());
    for (const auto &m : ordered)
        sets.join(endpoint(m.source, m.points.left), endpoint(m.target, m.points.right));
    using Bin = std::tuple<std::size_t, long long, long long>;
    std::map<Bin, std::vector<std::size_t>> bins;
    for (std::size_t i = 0; i < points.size(); ++i) {
        const auto &p = points[i];
        const auto x = static_cast<long long>(std::floor(p.p.x / c.grouping_radius)),
                   y = static_cast<long long>(std::floor(p.p.y / c.grouping_radius));
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
                const auto bin = bins.find({p.frame, x + dx, y + dy});
                if (bin == bins.end())
                    continue;
                for (auto other : bin->second) {
                    if (out.group_distance_checks == c.maximum_group_distance_checks) {
                        out.completed = true;
                        out.status = "refused_camera_model_grouping_budget";
                        return out;
                    }
                    ++out.group_distance_checks;
                    const auto q = points[other].p;
                    if (std::hypot(p.p.x - q.x, p.p.y - q.y) <= c.grouping_radius)
                        sets.join(i, other);
                }
            }
        bins[{p.frame, x, y}].push_back(i);
    }
    std::map<std::size_t, std::size_t> group_ids;
    std::vector<std::size_t> point_groups(points.size());
    for (std::size_t i = 0; i < points.size(); ++i) {
        const auto root = sets.root(i);
        auto [entry, inserted] = group_ids.try_emplace(root, out.tracks.size());
        if (inserted) {
            RotationCameraTrack track;
            track.anchor_normalized = {2, 2};
            out.tracks.push_back(track);
        }
        point_groups[i] = entry->second;
        auto &track = out.tracks[entry->second];
        ++track.points;
        const auto &p = points[i];
        const Point2d normalized{(p.p.x + .5) / frames[p.frame].width, (p.p.y + .5) / frames[p.frame].height};
        if (std::tie(normalized.x, normalized.y) <
            std::tie(track.anchor_normalized.x, track.anchor_normalized.y))
            track.anchor_normalized = normalized;
    }
    for (auto &t : out.tracks) {
        const auto x = std::min(c.columns - 1, std::size_t(t.anchor_normalized.x * c.columns));
        const auto y = std::min(c.rows - 1, std::size_t(t.anchor_normalized.y * c.rows));
        t.fold = (x + 2 * y) % c.folds;
    }
    for (const auto &m : matches) {
        const auto g = point_groups[endpoint(m.source, m.points.left)];
        out.observation_tracks.push_back(g);
        out.observation_folds.push_back(out.tracks[g].fold);
        ++out.tracks[g].observations;
    }
    std::vector<std::size_t> ordered_groups;
    for (const auto &m : ordered)
        ordered_groups.push_back(point_groups[endpoint(m.source, m.points.left)]);
    for (unsigned family = 0; family < 2; ++family) {
        out.candidates[family].family =
            family ? RotationCameraFamily::division : RotationCameraFamily::pinhole;
        out.candidates[family].folds.resize(c.folds);
    }
    for (std::size_t fold = 0; fold < c.folds; ++fold) {
        std::vector<SeriesFitMatch> training;
        std::vector<std::size_t> validation;
        for (std::size_t i = 0; i < ordered.size(); ++i)
            if (out.tracks[ordered_groups[i]].fold == fold)
                validation.push_back(i);
            else
                training.push_back(ordered[i]);
        std::vector<std::vector<Point2d>> validation_points(frames.size());
        std::vector<std::vector<std::size_t>> validation_groups(frames.size());
        std::size_t track_count = 0;
        for (const auto &t : out.tracks)
            track_count += t.fold == fold;
        for (std::size_t i = 0; i < points.size(); ++i)
            if (out.tracks[point_groups[i]].fold == fold) {
                validation_points[points[i].frame].push_back(points[i].p);
                validation_groups[points[i].frame].push_back(point_groups[i]);
            }
        bool spread = true;
        for (std::size_t f = 0; f < frames.size(); ++f) {
            auto &g = validation_groups[f];
            std::sort(g.begin(), g.end());
            g.erase(std::unique(g.begin(), g.end()), g.end());
            spread = spread && g.size() >= c.minimum_validation_tracks_per_frame &&
                     hull_fraction(validation_points[f], frames[f]) >= c.minimum_validation_hull_fraction;
        }
        const auto seed = spread ? training_seed(frames, training, reference) : Seed{};
        std::vector<std::vector<Homography>> seeds;
        if (seed.connected) {
            seeds.push_back(seed.tree);
            if (!seed.relaxed.empty())
                seeds.push_back(seed.relaxed);
        }
        for (unsigned family = 0; family < 2; ++family) {
            auto &result = out.candidates[family].folds[fold];
            result.training_observations = training.size();
            result.validation_observations = validation.size();
            result.validation_tracks = track_count;
            result.training_tree = seed.tree;
            result.training_seed = seed.relaxed;
            if (!spread) {
                result.status = "insufficient_spatial_validation_support";
                continue;
            }
            if (!seed.connected) {
                result.status = "disconnected_training_camera_graph";
                continue;
            }
            auto config = bundle_config;
            config.refine_division_lenses = family != 0;
            config.shared_division_coefficient &= config.refine_division_lenses;
            const auto init =
                initialize_rotation_cameras(frames, seeds, training, reference, camera_config, config);
            result.starts = init.starts.size();
            if (!init.selected) {
                result.status = "unavailable_training_camera_initializer";
                continue;
            }
            result.selected_start = *init.selected;
            const auto model =
                estimate_rotation_cameras(frames, seeds[*init.selected], reference, camera_config);
            const auto fit = refine_rotation_cameras(model.cameras, training, reference, config);
            result.status = fit.status;
            result.numerical_rank = fit.numerical_rank;
            result.parameters = fit.parameters;
            result.training_cost = fit.final_cost;
            result.cameras = fit.proposed;
            if (!qualified(fit))
                continue;
            std::vector<double> loss(out.tracks.size()), weight(out.tracks.size());
            bool observable = true;
            for (auto i : validation) {
                const auto &m = ordered[i];
                const auto e =
                    rotation_camera_residual(fit.proposed[m.source], fit.proposed[m.target], m.points);
                if (!e.valid) {
                    observable = false;
                    break;
                }
                double value = 0;
                for (unsigned d = 0; d < 2; ++d) {
                    const auto r = std::hypot(e.residual[2 * d], e.residual[2 * d + 1]),
                               h = config.huber_pixels;
                    value += r <= h ? .5 * r * r : h * (r - .5 * h);
                }
                const auto g = ordered_groups[i];
                loss[g] += .5 * m.weight * value;
                weight[g] += m.weight;
            }
            if (!observable) {
                result.status = "unobservable_heldout_camera_projection";
                continue;
            }
            double mean = 0;
            for (std::size_t g = 0; g < out.tracks.size(); ++g)
                if (out.tracks[g].fold == fold) {
                    if (!(weight[g] > 0))
                        throw std::logic_error("Camera validation lost a whole track");
                    mean += loss[g] / weight[g];
                }
            result.validation_loss = mean / track_count;
            if (!std::isfinite(result.validation_loss)) {
                result.status = "nonfinite_heldout_camera_loss";
                continue;
            }
            result.qualified = true;
            result.status = "qualified_out_of_fit_camera_validation";
        }
    }
    for (auto &candidate : out.candidates) {
        candidate.qualified = std::all_of(candidate.folds.begin(), candidate.folds.end(),
                                          [](const auto &f) { return f.qualified; });
        if (!candidate.qualified)
            continue;
        double mean = 0;
        for (const auto &fold : candidate.folds)
            mean += fold.validation_loss;
        candidate.mean_loss = mean / c.folds;
        double variance = 0;
        for (const auto &fold : candidate.folds)
            variance += std::pow(fold.validation_loss - candidate.mean_loss, 2);
        candidate.standard_error = std::sqrt(variance / (c.folds * (c.folds - 1)));
    }
    out.selected = choose_validated_camera_family(out.candidates);
    out.completed = true;
    out.available = out.selected.has_value();
    out.status = !out.available ? "refused_camera_model_validation_support"
                 : *out.selected == RotationCameraFamily::pinhole
                     ? "pinhole_selected_by_out_of_fit_one_se_rule"
                     : "division_selected_by_out_of_fit_one_se_rule";
    return out;
}
std::uint64_t rotation_camera_selection_fingerprint(const RotationCameraSelection &s) {
    std::uint64_t hash = 14695981039346656037ULL;
    const auto integer = [&](std::uint64_t n) {
        for (unsigned b = 0; b < 8; ++b) {
            hash ^= (n >> (8 * b)) & 255;
            hash *= 1099511628211ULL;
        }
    };
    const auto real = [&](double v) { integer(std::bit_cast<std::uint64_t>(v == 0 ? 0. : v)); };
    const auto string = [&](std::string_view v) {
        integer(v.size());
        for (unsigned char c : v) {
            hash ^= c;
            hash *= 1099511628211ULL;
        }
    };
    const auto matrices = [&](const auto &poses) {
        integer(poses.size());
        for (const auto &h : poses)
            for (auto v : h)
                real(v);
    };
    string("rotation_camera_selection_v1");
    integer(s.completed);
    integer(s.available);
    string(s.status);
    integer(s.reference);
    integer(s.group_distance_checks);
    integer(s.selected ? unsigned(*s.selected) + 1 : 0);
    const auto &c = s.configuration;
    integer(c.folds);
    integer(c.columns);
    integer(c.rows);
    real(c.grouping_radius);
    integer(c.minimum_validation_tracks_per_frame);
    real(c.minimum_validation_hull_fraction);
    integer(c.maximum_group_distance_checks);
    const auto &k = s.camera_configuration;
    integer(unsigned(k.intrinsics));
    integer(k.maximum_polar_iterations);
    real(k.focal.minimum_ratio);
    real(k.focal.maximum_ratio);
    real(k.focal.minimum_profile_curvature);
    real(k.focal.maximum_orthogonality_error);
    integer(k.focal.grid_samples);
    integer(k.focal.refinement_steps);
    const auto &b = s.bundle_configuration;
    integer(b.maximum_iterations);
    integer(b.maximum_damping_trials);
    integer(b.maximum_matches);
    real(b.huber_pixels);
    real(b.initial_damping);
    real(b.maximum_rotation_increment);
    real(b.maximum_log_focal_increment);
    real(b.minimum_focal_ratio);
    real(b.maximum_focal_ratio);
    integer(b.shared_normalized_focal);
    integer(b.refine_division_lenses);
    real(b.maximum_division_increment);
    if (b.shared_division_coefficient)
        integer(1);
    integer(s.frames.size());
    for (const auto &f : s.frames) {
        integer(f.width);
        integer(f.height);
    }
    integer(s.matches.size());
    for (const auto &m : s.matches) {
        integer(m.source);
        integer(m.target);
        real(m.points.left.x);
        real(m.points.left.y);
        real(m.points.right.x);
        real(m.points.right.y);
        real(m.weight);
    }
    integer(s.tracks.size());
    for (const auto &t : s.tracks) {
        integer(t.fold);
        integer(t.points);
        integer(t.observations);
        real(t.anchor_normalized.x);
        real(t.anchor_normalized.y);
    }
    integer(s.observation_tracks.size());
    for (auto n : s.observation_tracks)
        integer(n);
    integer(s.observation_folds.size());
    for (auto n : s.observation_folds)
        integer(n);
    for (const auto &candidate : s.candidates) {
        integer(unsigned(candidate.family));
        integer(candidate.qualified);
        real(candidate.mean_loss);
        real(candidate.standard_error);
        integer(candidate.folds.size());
        for (const auto &f : candidate.folds) {
            integer(f.qualified);
            string(f.status);
            integer(f.training_observations);
            integer(f.validation_observations);
            integer(f.validation_tracks);
            integer(f.numerical_rank);
            integer(f.parameters);
            integer(f.starts);
            integer(f.selected_start);
            real(f.training_cost);
            real(f.validation_loss);
            matrices(f.training_tree);
            matrices(f.training_seed);
            integer(f.cameras.size());
            for (const auto &camera : f.cameras)
                integer(rotation_camera_fingerprint(camera));
        }
    }
    return hash;
}
std::optional<RotationCameraFamily>
choose_validated_camera_family(const std::array<RotationCameraFamilyScore, 2> &scores) {
    if (scores[0].family != RotationCameraFamily::pinhole ||
        scores[1].family != RotationCameraFamily::division)
        throw std::invalid_argument("Camera family score order changed");
    for (const auto &s : scores)
        if (s.qualified && (!std::isfinite(s.mean_loss) || s.mean_loss < 0 ||
                            !std::isfinite(s.standard_error) || s.standard_error < 0))
            throw std::invalid_argument("Qualified camera score is not finite");
    const auto &plain = scores[0], &radial = scores[1];
    if (plain.qualified && (!radial.qualified || plain.mean_loss <= radial.mean_loss + radial.standard_error))
        return RotationCameraFamily::pinhole;
    if (radial.qualified)
        return RotationCameraFamily::division;
    return {};
}
} // namespace panorama
