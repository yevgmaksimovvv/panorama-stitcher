#include "panorama/scene_geometry_selection.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <stdexcept>
namespace panorama {
namespace {
bool qualified(const ProjectiveLensBundle &f) {
    return f.converged && !f.source_domain_limited && !f.numerically_stalled && f.parameters &&
           f.parameters == f.numerical_rank;
}
bool score_fold(SceneGeometryFold &out, const SceneGeometrySelection &s, std::size_t fold, double huber) {
    const auto &data = s.camera_validation;
    const auto reference = data.reference;
    const ProjectiveLensChart chart{data.frames[reference], out.sources[reference].homography()};
    std::vector<double> loss(data.tracks.size()), weight(data.tracks.size());
    for (std::size_t i = 0; i < data.matches.size(); ++i)
        if (data.observation_folds[i] == fold) {
            const auto &m = data.matches[i];
            const auto e =
                projective_lens_residual(out.sources[m.source], out.sources[m.target], m.points, chart);
            if (!e.valid)
                return false;
            double value = 0;
            for (unsigned d = 0; d < 2; ++d) {
                const auto r = std::hypot(e.residual[2 * d], e.residual[2 * d + 1]);
                value += r <= huber ? .5 * r * r : huber * (r - .5 * huber);
            }
            const auto group = data.observation_tracks[i];
            loss[group] += .5 * m.weight * value;
            weight[group] += m.weight;
        }
    double mean = 0;
    for (std::size_t g = 0; g < data.tracks.size(); ++g)
        if (data.tracks[g].fold == fold) {
            if (!(weight[g] > 0))
                throw std::logic_error("Scene validation lost a whole track");
            mean += loss[g] / weight[g];
        }
    out.validation_loss = mean / out.tracks;
    return std::isfinite(out.validation_loss);
}
} // namespace
std::optional<SceneGeometryFamily>
choose_validated_scene_geometry(const std::array<SceneGeometryScore, 4> &scores) {
    std::optional<std::size_t> best;
    for (std::size_t i = 0; i < scores.size(); ++i) {
        const auto &s = scores[i];
        if (unsigned(s.family) != i)
            throw std::invalid_argument("Scene geometry family order changed");
        if (!s.qualified)
            continue;
        if (!s.parameters || !std::isfinite(s.mean_loss) || s.mean_loss < 0 ||
            !std::isfinite(s.standard_error) || s.standard_error < 0)
            throw std::invalid_argument("Invalid qualified scene prediction score");
        if (!best || s.mean_loss < scores[*best].mean_loss ||
            (s.mean_loss == scores[*best].mean_loss && s.parameters < scores[*best].parameters))
            best = i;
    }
    if (!best)
        return {};
    const auto threshold = scores[*best].mean_loss + scores[*best].standard_error;
    auto selected = *best;
    for (std::size_t i = 0; i < scores.size(); ++i)
        if (scores[i].qualified && scores[i].mean_loss <= threshold &&
            scores[i].parameters < scores[selected].parameters)
            selected = i;
    return scores[selected].family;
}
SceneGeometrySelection select_scene_geometry(std::span<const SeriesFrame> frames,
                                             std::span<const SeriesFitMatch> matches, std::size_t reference,
                                             const RotationCameraSelectionConfig &protocol,
                                             const RotationCameraConfig &camera,
                                             const RotationCameraBundleConfig &rotation,
                                             const ProjectiveLensBundleConfig &projective) {
    validate_projective_lens_bundle_config(projective);
    if (projective.huber_pixels != rotation.huber_pixels)
        throw std::invalid_argument("Scene families require one identical native-pixel loss");
    SceneGeometrySelection out;
    out.projective_configuration = projective;
    out.camera_validation =
        select_rotation_camera_family(frames, matches, reference, protocol, camera, rotation);
    const auto &data = out.camera_validation;
    const auto n = frames.size();
    for (unsigned i = 0; i < 4; ++i) {
        auto &score = out.candidates[i];
        score.family = static_cast<SceneGeometryFamily>(i);
        score.parameters = i == 0 ? 4 * n - 3 : i == 1 ? 5 * n - 3 : i == 2 ? 8 * (n - 1) : 8 * (n - 1) + n;
        score.folds.resize(protocol.folds);
    }
    if (data.observation_folds.size() != matches.size()) {
        out.completed = true;
        out.status = "refused_scene_geometry_grouping_budget";
        return out;
    }
    for (unsigned i = 0; i < 2; ++i) {
        auto &score = out.candidates[i];
        const auto &old = data.candidates[i];
        score.qualified = old.qualified;
        score.mean_loss = old.mean_loss;
        score.standard_error = old.standard_error;
        for (std::size_t f = 0; f < protocol.folds; ++f) {
            const auto &a = old.folds[f];
            auto &b = score.folds[f];
            b.qualified = a.qualified;
            b.status = a.status;
            b.training = a.training_observations;
            b.validation = a.validation_observations;
            b.tracks = a.validation_tracks;
            b.rank = a.numerical_rank;
            b.parameters = a.parameters;
            b.selected_start = a.selected_start;
            b.training_cost = a.training_cost;
            b.validation_loss = a.validation_loss;
        }
    }
    for (std::size_t fold = 0; fold < protocol.folds; ++fold) {
        std::vector<SeriesFitMatch> training;
        for (std::size_t i = 0; i < matches.size(); ++i)
            if (data.observation_folds[i] != fold)
                training.push_back(matches[i]);
        const auto &seed_data = data.candidates[0].folds[fold];
        std::vector<std::vector<Homography>> seeds;
        if (!seed_data.training_tree.empty())
            seeds.push_back(seed_data.training_tree);
        if (!seed_data.training_seed.empty())
            seeds.push_back(seed_data.training_seed);
        for (unsigned family = 2; family < 4; ++family) {
            auto &result = out.candidates[family].folds[fold];
            result.training = training.size();
            result.validation = matches.size() - training.size();
            result.tracks = seed_data.validation_tracks;
            if (seeds.empty()) {
                result.status = "unavailable_spatial_training_seed";
                continue;
            }
            auto config = projective;
            config.refine_division_lenses = family == 3;
            std::optional<ProjectiveLensBundle> best;
            for (std::size_t start = 0; start < seeds.size(); ++start) {
                std::vector<ProjectiveLensSource> sources;
                try {
                    for (std::size_t f = 0; f < n; ++f)
                        sources.emplace_back(frames[f], seeds[start][f]);
                } catch (const std::invalid_argument &) {
                    result.status = "unavailable_projective_training_seed";
                    continue;
                }
                const auto fit = refine_projective_lens_sources(sources, training, reference, config);
                if (!best || (qualified(fit) && !qualified(*best)) ||
                    (qualified(fit) == qualified(*best) && fit.final_cost >= 0 &&
                     (best->final_cost < 0 || fit.final_cost < best->final_cost))) {
                    best = fit;
                    result.selected_start = start;
                }
            }
            if (!best) {
                result.status = "unavailable_projective_training_seed";
                continue;
            }
            result.status = best->status;
            result.rank = best->numerical_rank;
            result.parameters = best->parameters;
            result.training_cost = best->final_cost;
            result.sources = best->proposed;
            if (!qualified(*best))
                continue;
            if (!score_fold(result, out, fold, config.huber_pixels)) {
                result.status = "unobservable_heldout_scene_projection";
                continue;
            }
            result.qualified = true;
            result.status = "qualified_out_of_fit_projective_geometry";
        }
    }
    for (unsigned family = 2; family < 4; ++family) {
        auto &score = out.candidates[family];
        score.qualified =
            std::all_of(score.folds.begin(), score.folds.end(), [](const auto &f) { return f.qualified; });
        if (!score.qualified)
            continue;
        double mean = 0;
        for (const auto &f : score.folds)
            mean += f.validation_loss;
        score.mean_loss = mean / protocol.folds;
        double variance = 0;
        for (const auto &f : score.folds)
            variance += std::pow(f.validation_loss - score.mean_loss, 2);
        score.standard_error = std::sqrt(variance / (protocol.folds * (protocol.folds - 1)));
    }
    out.selected = choose_validated_scene_geometry(out.candidates);
    out.available = out.selected.has_value();
    out.completed = true;
    out.status =
        out.available ? "scene_geometry_selected_before_rgb" : "refused_scene_geometry_validation_support";
    return out;
}
std::uint64_t scene_geometry_selection_fingerprint(const SceneGeometrySelection &s) {
    std::uint64_t hash = 14695981039346656037ULL;
    const auto add = [&](std::uint64_t n) {
        for (unsigned i = 0; i < 8; ++i) {
            hash ^= (n >> (8 * i)) & 255;
            hash *= 1099511628211ULL;
        }
    };
    const auto real = [&](double x) { add(std::bit_cast<std::uint64_t>(x == 0 ? 0. : x)); };
    const auto text = [&](std::string_view v) {
        add(v.size());
        for (unsigned char c : v) {
            hash ^= c;
            hash *= 1099511628211ULL;
        }
    };
    text("scene_geometry_selection_v1");
    add(s.completed);
    add(s.available);
    text(s.status);
    add(s.selected ? unsigned(*s.selected) + 1 : 0);
    add(rotation_camera_selection_fingerprint(s.camera_validation));
    const auto &c = s.projective_configuration;
    add(c.maximum_iterations);
    add(c.maximum_damping_trials);
    add(c.maximum_matches);
    real(c.huber_pixels);
    real(c.initial_damping);
    real(c.maximum_pose_increment);
    real(c.maximum_division_increment);
    add(c.refine_division_lenses);
    for (const auto &m : s.candidates) {
        add(unsigned(m.family));
        add(m.qualified);
        add(m.parameters);
        real(m.mean_loss);
        real(m.standard_error);
        add(m.folds.size());
        for (const auto &f : m.folds) {
            add(f.qualified);
            text(f.status);
            add(f.training);
            add(f.validation);
            add(f.tracks);
            add(f.rank);
            add(f.parameters);
            add(f.selected_start);
            real(f.training_cost);
            real(f.validation_loss);
            add(f.sources.size());
            for (const auto &source : f.sources)
                add(projective_lens_fingerprint(source));
        }
    }
    return hash;
}
} // namespace panorama
