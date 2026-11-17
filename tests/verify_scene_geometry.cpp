#include "native_probe_io.hpp"
#include "panorama/scene_geometry_io.hpp"
#include "reference_projective_lens.hpp"
#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iostream>
using namespace panorama;
using namespace verification::native_io;
int main(int argc, char **argv) {
    try {
        require(argc == 3, "Supply scene selection folder and new independent planar proof directory");
        const auto input = fs::canonical(argv[1]), output = fs::weakly_canonical(argv[2]);
        require(!fs::exists(output), "Scene proof must be new");
        const auto base = input / "camera-validation";
        const auto matches = csv(base / "fitting-matches.csv", 7, 32'000'000),
                   roles = csv(base / "observation-roles.csv", 3, 32'000'000),
                   groups = csv(base / "groups.csv", 6, 32'000'000), folds = csv(input / "folds.csv", 12),
                   models = csv(input / "projective-fold-sources.csv", 18),
                   scores = csv(input / "family-scores.csv", 6),
                   config = csv(input / "projective-configuration.csv", 8),
                   protocol = csv(base / "configuration.csv", 7);
        require(scores.size() == 4 && config.size() == 1 && protocol.size() == 1 &&
                    matches.size() == roles.size(),
                "Incomplete scene proof input");
        const auto fold_count = index(protocol[0][0]);
        const auto huber = number(config[0][3]);
        std::array<std::vector<std::vector<ProjectiveLensSource>>, 2> sources;
        for (auto &family : sources)
            family.resize(fold_count);
        for (const auto &m : models) {
            const unsigned family = m[0] == "projective" ? 0 : 1;
            const auto fold = index(m[1]);
            require(fold < fold_count && index(m[2]) == sources[family][fold].size(),
                    "Scene fold source order differs");
            Homography h{};
            for (unsigned k = 0; k < 9; ++k)
                h[k] = number(m[k + 6]);
            sources[family][fold].emplace_back(SeriesFrame{index(m[3]), index(m[4])}, h, number(m[5]));
            require(sources[family][fold].back().certificate().injective == bool(index(m[15])),
                    "Saved whole-source certificate did not reproduce");
        }
        std::array<std::vector<double>, 2> losses;
        for (auto &family : losses)
            family.assign(fold_count, -1);
        double maximum = 0;
        std::size_t observations = 0;
        for (const auto &f : folds) {
            if (f[0] != "projective" && f[0] != "projective_division")
                continue;
            if (!index(f[2]))
                continue;
            const unsigned family = f[0] == "projective" ? 0 : 1;
            const auto fold = index(f[1]);
            require(fold < fold_count, "Invalid scene fold");
            std::vector<long double> sum(groups.size()), weight(groups.size());
            std::size_t count = 0;
            for (std::size_t i = 0; i < matches.size(); ++i) {
                require(index(roles[i][0]) == i, "Original scene observation reordered");
                if (index(roles[i][2]) != fold)
                    continue;
                const auto group = index(roles[i][1]);
                require(group < groups.size() && index(groups[group][1]) == fold,
                        "Track crossed a validation fold");
                const auto &m = matches[i];
                const auto a = index(m[0]), b = index(m[1]);
                const Point2d p{number(m[2]), number(m[3])}, q{number(m[4]), number(m[5])};
                const auto forward = verification::reference_plane_pair(
                               sources[family][fold].at(a), sources[family][fold].at(b), p, false),
                           back = verification::reference_plane_pair(sources[family][fold].at(b),
                                                                     sources[family][fold].at(a), q, false);
                require(forward && back, "Independent held-out plane projection unobservable");
                const auto loss = [&](Point2d actual, Point2d expected) {
                    const auto r = std::hypot((long double)actual.x - expected.x,
                                              (long double)actual.y - expected.y),
                               h = (long double)huber;
                    return r <= h ? .5L * r * r : h * (r - .5L * h);
                };
                const auto w = number(m[6]);
                sum[group] += .5L * w * (loss(*forward, q) + loss(*back, p));
                weight[group] += w;
                ++count;
                ++observations;
            }
            long double mean = 0;
            std::size_t tracks = 0;
            for (std::size_t g = 0; g < groups.size(); ++g)
                if (index(groups[g][1]) == fold) {
                    require(weight[g] > 0, "Whole validation track was dropped");
                    mean += sum[g] / weight[g];
                    ++tracks;
                }
            require(count == index(f[4]) && tracks == index(f[5]), "Scene held-out population changed");
            mean /= tracks;
            maximum = std::max(maximum, double(std::abs(mean - number(f[10]))));
            require(std::abs(mean - number(f[10])) < 1e-8L * (1 + std::abs(mean)),
                    "Planar predictive loss differs from independent projection/bisection");
            losses[family][fold] = double(mean);
        }
        for (unsigned family = 0; family < 2; ++family) {
            const auto &v = losses[family];
            const bool qualified = std::all_of(v.begin(), v.end(), [](double x) { return x >= 0; });
            const auto &s = scores[family + 2];
            require(qualified == bool(index(s[1])), "Planar model qualification changed");
            if (!qualified)
                continue;
            double mean = 0;
            for (auto x : v)
                mean += x;
            mean /= fold_count;
            double variance = 0;
            for (auto x : v)
                variance += (x - mean) * (x - mean);
            const auto se = std::sqrt(variance / (fold_count * (fold_count - 1)));
            require(std::abs(mean - number(s[3])) < 1e-8 * (1 + mean) &&
                        std::abs(se - number(s[4])) < 1e-8 * (1 + se),
                    "Independent planar mean/standard error differs");
        }
        int best = -1;
        for (unsigned i = 0; i < 4; ++i)
            if (index(scores[i][1]) && (best < 0 || number(scores[i][3]) < number(scores[best][3])))
                best = int(i);
        int selected = best;
        if (best >= 0) {
            const auto threshold = number(scores[best][3]) + number(scores[best][4]);
            for (unsigned i = 0; i < 4; ++i)
                if (index(scores[i][1]) && number(scores[i][3]) <= threshold &&
                    index(scores[i][2]) < index(scores[selected][2]))
                    selected = int(i);
        }
        for (unsigned i = 0; i < 4; ++i)
            require(bool(index(scores[i][5])) == (selected == int(i)),
                    "Scene one-SE complexity decision changed");
        fs::create_directories(output);
        std::ofstream proof(output / "verification.json");
        proof << std::setprecision(17) << "{\"independent_planar_heldout_observations\":" << observations
              << ",\"maximum_fold_loss_difference\":" << maximum
              << ",\"all_declared_planar_validation_rows_checked\":true,\"four_family_one_se_decision_"
                 "checked\":true,\"rotation_scores_require_camera_proof\":true,\"rgb_used_for_selection\":"
                 "false,\"publication_permitted\":false}\n";
        finish(proof);
        std::cout << "Independent planar held-out projections " << observations
                  << " / maximum loss difference " << maximum << '\n';
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
