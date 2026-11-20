#include "native_probe_io.hpp"
#include "panorama/rotation_camera_selection_io.hpp"
#include "reference_camera_projection.hpp"
#include <algorithm>
#include <array>
#include <iomanip>
#include <iostream>
#include <tuple>
using namespace panorama;
using namespace verification::native_io;
int main(int argc, char **argv) {
    try {
        require(argc == 3, "Supply saved model-selection evidence and new independent proof directory");
        const auto input = fs::canonical(argv[1]), output = fs::weakly_canonical(argv[2]);
        require(!fs::exists(output), "Camera selection proof must be new");
        const auto parameters = csv(input / "configuration.csv", 7),
                   bundle = csv(input / "bundle-configuration.csv", 12),
                   optics = csv(input / "camera-configuration.csv", 8),
                   sensors = csv(input / "frames.csv", 3),
                   points = csv(input / "fitting-matches.csv", 7, 32'000'000),
                   roles = csv(input / "observation-roles.csv", 3, 32'000'000),
                   groups = csv(input / "groups.csv", 6, 32'000'000),
                   fold_rows = csv(input / "folds.csv", 13),
                   camera_rows = csv(input / "training-cameras.csv", 20),
                   scores = csv(input / "family-scores.csv", 5);
        require(parameters.size() == 1 && bundle.size() == 1 && optics.size() == 1 && scores.size() == 2 &&
                    points.size() == roles.size(),
                "Incomplete camera selection protocol");
        RotationCameraSelectionConfig config;
        const auto &p = parameters[0];
        config.folds = index(p[0]);
        config.columns = index(p[1]);
        config.rows = index(p[2]);
        config.grouping_radius = number(p[3]);
        config.minimum_validation_tracks_per_frame = index(p[4]);
        config.minimum_validation_hull_fraction = number(p[5]);
        config.maximum_group_distance_checks = index(p[6]);
        RotationCameraBundleConfig b;
        const auto &r = bundle[0];
        b.maximum_iterations = index(r[0]);
        b.maximum_damping_trials = index(r[1]);
        b.maximum_matches = index(r[2]);
        b.huber_pixels = number(r[3]);
        b.initial_damping = number(r[4]);
        b.maximum_rotation_increment = number(r[5]);
        b.maximum_log_focal_increment = number(r[6]);
        b.minimum_focal_ratio = number(r[7]);
        b.maximum_focal_ratio = number(r[8]);
        b.shared_normalized_focal = bool(index(r[9]));
        b.refine_division_lenses = bool(index(r[10]));
        b.maximum_division_increment = number(r[11]);
        if (fs::exists(input / "lens-sharing.csv")) {
            const auto sharing = csv(input / "lens-sharing.csv", 1);
            require(sharing.size() == 1 && index(sharing[0][0]) == 1, "Malformed lens sharing policy");
            b.shared_division_coefficient = true;
        }
        RotationCameraConfig k;
        const auto &o = optics[0];
        k.intrinsics = static_cast<RotationCameraIntrinsics>(index(o[0]));
        k.maximum_polar_iterations = index(o[1]);
        k.focal.minimum_ratio = number(o[2]);
        k.focal.maximum_ratio = number(o[3]);
        k.focal.minimum_profile_curvature = number(o[4]);
        k.focal.maximum_orthogonality_error = number(o[5]);
        k.focal.grid_samples = index(o[6]);
        k.focal.refinement_steps = index(o[7]);
        // The reference is stored in the JSON header; parse that numeric field only.
        std::ifstream header(input / "metrics.json");
        const std::string state((std::istreambuf_iterator<char>(header)), {});
        const std::string field = "\"reference\":";
        auto position = state.find(field);
        require(position != std::string::npos, "Selection reference absent");
        position += field.size();
        const auto reference = std::stoull(state.substr(position));
        std::vector<SeriesFrame> frames;
        for (const auto &s : sensors) {
            require(index(s[0]) == frames.size(), "Source slots changed");
            frames.push_back({index(s[1]), index(s[2])});
        }
        std::vector<SeriesFitMatch> matches;
        for (const auto &m : points)
            matches.push_back({index(m[0]),
                               index(m[1]),
                               {{number(m[2]), number(m[3])}, {number(m[4]), number(m[5])}},
                               number(m[6])});
        const auto replay = select_rotation_camera_family(frames, matches, reference, config, k, b);
        write_rotation_camera_selection(output / "replay", replay);
        for (const auto name :
             {"metrics.json", "configuration.csv", "bundle-configuration.csv", "camera-configuration.csv",
              "frames.csv", "fitting-matches.csv", "groups.csv", "observation-roles.csv", "folds.csv",
              "training-seeds.csv", "training-cameras.csv", "family-scores.csv"}) {
            std::ifstream before(input / name, std::ios::binary),
                after(output / "replay" / name, std::ios::binary);
            require(before && after &&
                        std::equal(std::istreambuf_iterator<char>(before), {},
                                   std::istreambuf_iterator<char>(after), {}),
                    "Deterministic saved model choice did not replay byte-for-byte");
        }
        std::array<std::vector<std::vector<RotationCamera>>, 2> cameras;
        for (auto &family : cameras)
            family.resize(config.folds);
        for (const auto &row : camera_rows) {
            const unsigned family = row[0] == "pinhole" ? 0 : 1;
            const auto fold = index(row[1]);
            require(fold < config.folds && index(row[2]) == cameras[family][fold].size(),
                    "Fold camera order changed");
            Homography rotation{};
            for (unsigned j = 0; j < 9; ++j)
                rotation[j] = number(row[j + 11]);
            cameras[family][fold].emplace_back(PinholeIntrinsics{index(row[3]), index(row[4]), number(row[5]),
                                                                 number(row[6]), number(row[7]),
                                                                 number(row[8])},
                                               rotation, number(row[9]));
            require(cameras[family][fold].back().aperture_radius_squared() == number(row[10]),
                    "Fold camera lens scale changed");
        }
        std::array<std::vector<double>, 2> fold_losses;
        for (auto &family : fold_losses)
            family.assign(config.folds, -1);
        double maximum_error = 0;
        std::size_t checked = 0;
        for (const auto &f : fold_rows) {
            const unsigned family = f[0] == "pinhole" ? 0 : 1;
            const auto fold = index(f[1]);
            if (!index(f[2]))
                continue;
            require(fold < config.folds && cameras[family][fold].size() == frames.size(),
                    "Qualified fold lost a source camera");
            std::vector<long double> sum(groups.size()), weight(groups.size());
            std::size_t observations = 0;
            for (std::size_t i = 0; i < matches.size(); ++i) {
                require(index(roles[i][0]) == i, "Original observation role order changed");
                if (index(roles[i][2]) != fold)
                    continue;
                const auto group = index(roles[i][1]);
                require(group < groups.size() && index(groups[group][1]) == fold, "Whole-track role changed");
                const auto &m = matches[i];
                const auto forward = verification::reference_camera_projection(
                    cameras[family][fold][m.source], cameras[family][fold][m.target], m.points.left);
                const auto backward = verification::reference_camera_projection(
                    cameras[family][fold][m.target], cameras[family][fold][m.source], m.points.right);
                const auto loss = [&](Point2d a, Point2d expected) {
                    const auto error =
                                   std::hypot((long double)a.x - expected.x, (long double)a.y - expected.y),
                               h = (long double)b.huber_pixels;
                    return error <= h ? .5L * error * error : h * (error - .5L * h);
                };
                sum[group] +=
                    .5L * m.weight * (loss(forward, m.points.right) + loss(backward, m.points.left));
                weight[group] += m.weight;
                ++observations;
                ++checked;
            }
            long double mean = 0;
            std::size_t tracks = 0;
            for (std::size_t g = 0; g < groups.size(); ++g)
                if (index(groups[g][1]) == fold) {
                    require(weight[g] > 0, "Independent scorer lost a validation track");
                    mean += sum[g] / weight[g];
                    ++tracks;
                }
            require(observations == index(f[4]) && tracks == index(f[5]),
                    "Independent scorer changed validation coverage");
            mean /= tracks;
            maximum_error = std::max(maximum_error, double(std::abs(mean - number(f[11]))));
            require(std::abs(mean - number(f[11])) < 1e-8L * (1 + std::abs(mean)),
                    "Held-out loss differs from independent native-pixel projection");
            fold_losses[family][fold] = double(mean);
        }
        std::array<double, 2> mean{}, se{};
        std::array<bool, 2> qualified{};
        for (unsigned family = 0; family < 2; ++family) {
            qualified[family] = std::all_of(fold_losses[family].begin(), fold_losses[family].end(),
                                            [](auto v) { return v >= 0; });
            require(qualified[family] == bool(index(scores[family][1])), "Candidate qualification changed");
            if (!qualified[family])
                continue;
            for (auto v : fold_losses[family])
                mean[family] += v;
            mean[family] /= config.folds;
            double variance = 0;
            for (auto v : fold_losses[family])
                variance += (v - mean[family]) * (v - mean[family]);
            se[family] = std::sqrt(variance / (config.folds * (config.folds - 1)));
            require(std::abs(mean[family] - number(scores[family][2])) < 1e-8 * (1 + mean[family]) &&
                        std::abs(se[family] - number(scores[family][3])) < 1e-8 * (1 + se[family]),
                    "Independent fold mean or uncertainty differs");
        }
        int selected = -1;
        if (qualified[0] && (!qualified[1] || mean[0] <= mean[1] + se[1]))
            selected = 0;
        else if (qualified[1])
            selected = 1;
        for (unsigned family = 0; family < 2; ++family)
            require(bool(index(scores[family][4])) == (selected == int(family)),
                    "One-SE model decision differs from independent scores");
        std::ofstream proof(output / "verification.json");
        proof << std::setprecision(17)
              << "{\"selection_replayed_byte_identically\":true,\"original_observations\":" << matches.size()
              << ",\"independent_heldout_residuals\":" << checked * 4
              << ",\"maximum_fold_loss_difference\":" << maximum_error
              << ",\"one_se_decision_independently_verified\":true,\"rgb_used_for_selection\":false,"
                 "\"publication_permitted\":false}\n";
        finish(proof);
        std::cout << "Independent held-out scoring " << checked
                  << " observations / maximum fold-loss difference " << maximum_error << '\n';
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
