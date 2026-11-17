#include "panorama/rotation_camera_io.hpp"
#include "panorama/rotation_camera_selection_io.hpp"
#include "reference_camera_projection.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
using namespace panorama;
namespace {
void require(bool v, const char *message) {
    if (!v)
        throw std::runtime_error(message);
}
template <class F> void rejects(F action) {
    bool caught = false;
    try {
        action();
    } catch (const std::invalid_argument &) {
        caught = true;
    }
    require(caught, "Invalid or stale camera-family context accepted");
}
Homography multiply(const Homography &a, const Homography &b) {
    Homography c{};
    for (unsigned r = 0; r < 3; ++r)
        for (unsigned j = 0; j < 3; ++j)
            for (unsigned k = 0; k < 3; ++k)
                c[3 * r + j] += a[3 * r + k] * b[3 * k + j];
    return c;
}
Homography axis(unsigned i, double angle) {
    const auto c = std::cos(angle), s = std::sin(angle);
    return i == 0   ? Homography{1, 0, 0, 0, c, -s, 0, s, c}
           : i == 1 ? Homography{c, 0, s, 0, 1, 0, -s, 0, c}
                    : Homography{c, -s, 0, s, c, 0, 0, 0, 1};
}
struct Fixture {
    std::vector<SeriesFrame> frames;
    std::vector<SeriesFitMatch> matches;
};
Fixture fixture(bool division) {
    Fixture data;
    data.frames.assign(5, {800, 600});
    const RotationCamera origin({800, 600, 700, 700, 399.5, 299.5}, identity_homography);
    std::vector<RotationCamera> truth;
    for (unsigned f = 0; f < 5; ++f) {
        const double t = double(f) - 2;
        const auto rotation = multiply(multiply(axis(1, .09 * t), axis(0, .035 * (f % 3))), axis(2, .01 * t));
        truth.emplace_back(PinholeIntrinsics{800, 600, 650 + 40. * f, 650 + 40. * f, 399.5, 299.5}, rotation,
                           division ? -.08 + .04 * f : 0);
    }
    // Independent projection/bisection from known world bearings, with one
    // deterministic measurement perturbation per physical point and frame.
    for (unsigned y = 0; y < 9; ++y)
        for (unsigned x = 0; x < 11; ++x) {
            const Point2d p{399.5 + 700 * (-.48 + .096 * x), 299.5 + 700 * (-.32 + .08 * y)};
            std::vector<std::optional<Point2d>> observed;
            for (unsigned f = 0; f < 5; ++f) {
                auto q = verification::try_reference_camera_projection(origin, truth[f], p);
                if (q) {
                    q->x += .03 * std::sin(.7 * x + 1.3 * y + f);
                    q->y += .03 * std::cos(1.1 * x - .6 * y + .3 * f);
                    if (q->x < 1 || q->y < 1 || q->x > 798 || q->y > 598)
                        q.reset();
                }
                observed.push_back(q);
            }
            for (unsigned f = 0; f < 5; ++f)
                for (unsigned target = f + 1; target < 5; ++target)
                    if (observed[f] && observed[target])
                        data.matches.push_back({f, target, {*observed[f], *observed[target]}, 1});
        }
    return data;
}
void chosen(bool division) {
    const auto f = fixture(division);
    const auto s = select_rotation_camera_family(f.frames, f.matches, 2);
    std::cout << s.status << " / tracks " << s.tracks.size() << " / losses " << s.candidates[0].mean_loss
              << " vs " << s.candidates[1].mean_loss << '\n';
    require(s.available &&
                s.selected == (division ? RotationCameraFamily::division : RotationCameraFamily::pinhole),
            "Known camera family not selected by held-out geometry");
    for (const auto &candidate : s.candidates)
        require(candidate.qualified && candidate.folds.size() == 3,
                "Known camera family lacks complete fold qualification");
}
void grouping() {
    const auto f = fixture(true);
    const auto s = select_rotation_camera_family(f.frames, f.matches, 2);
    require(s.observation_tracks.size() == f.matches.size() && s.observation_folds.size() == f.matches.size(),
            "Validation grouping erased an observation");
    std::size_t total = 0;
    for (const auto &fold : s.candidates[0].folds) {
        total += fold.validation_observations;
        require(fold.training_observations + fold.validation_observations == f.matches.size(),
                "Fold dropped original fitting rows");
    }
    require(total == f.matches.size(), "A row was validated zero or multiple times");
    // Independent all-pairs separation check, not the production spatial bins.
    for (std::size_t i = 0; i < f.matches.size(); ++i)
        for (std::size_t j = 0; j < i; ++j)
            for (const auto &[a, p] : {std::pair{f.matches[i].source, f.matches[i].points.left},
                                       std::pair{f.matches[i].target, f.matches[i].points.right}})
                for (const auto &[b, q] : {std::pair{f.matches[j].source, f.matches[j].points.left},
                                           std::pair{f.matches[j].target, f.matches[j].points.right}})
                    if (a == b && std::hypot(p.x - q.x, p.y - q.y) <= 3)
                        require(s.observation_tracks[i] == s.observation_tracks[j] &&
                                    s.observation_folds[i] == s.observation_folds[j],
                                "Shared/nearby source coordinates leaked across validation folds");
}
void order() {
    auto f = fixture(true);
    const auto first = select_rotation_camera_family(f.frames, f.matches, 2);
    std::reverse(f.matches.begin(), f.matches.end());
    for (auto &m : f.matches) {
        std::swap(m.source, m.target);
        std::swap(m.points.left, m.points.right);
    }
    const auto reversed = select_rotation_camera_family(f.frames, f.matches, 2);
    require(first.selected == reversed.selected, "Row order/direction changed selected camera family");
    for (unsigned model = 0; model < 2; ++model) {
        require(first.candidates[model].mean_loss == reversed.candidates[model].mean_loss,
                "Canonical fitting/scoring changed under observation permutation");
        for (unsigned fold = 0; fold < 3; ++fold)
            require(first.candidates[model].folds[fold].cameras ==
                        reversed.candidates[model].folds[fold].cameras,
                    "Training rig changed under observation permutation");
    }
    const std::array<std::size_t, 5> permutation{3, 0, 4, 1, 2};
    auto permuted = f.frames;
    for (std::size_t i = 0; i < 5; ++i)
        permuted[permutation[i]] = f.frames[i];
    for (auto &m : f.matches) {
        m.source = permutation[m.source];
        m.target = permutation[m.target];
    }
    const auto remapped = select_rotation_camera_family(permuted, f.matches, permutation[2]);
    require(remapped.selected == first.selected, "Camera numbering changed the known-family decision");
    require(remapped.observation_folds == reversed.observation_folds,
            "Camera numbering changed spatial validation roles");
}
void leakage() {
    auto f = fixture(true);
    const auto before = select_rotation_camera_family(f.frames, f.matches, 2);
    const auto entry = std::find_if(before.tracks.begin(), before.tracks.end(),
                                    [](const auto &t) { return t.fold == 0 && t.observations > 3; });
    require(entry != before.tracks.end(), "Leakage control lacks a validation track");
    const auto group = std::size_t(entry - before.tracks.begin());
    for (std::size_t i = 0; i < f.matches.size(); ++i)
        if (before.observation_tracks[i] == group) {
            auto &m = f.matches[i];
            m.points.left.y += .001 * (m.source + 1);
            m.points.right.y += .001 * (m.target + 1);
        }
    const auto after = select_rotation_camera_family(f.frames, f.matches, 2);
    require(before.observation_folds == after.observation_folds,
            "Leakage control accidentally changed its fixed spatial fold roles");
    bool score_changed = false;
    for (unsigned model = 0; model < 2; ++model) {
        const auto &a = before.candidates[model].folds[0], &b = after.candidates[model].folds[0];
        require(a.training_tree == b.training_tree && a.training_seed == b.training_seed &&
                    a.cameras == b.cameras && a.training_cost == b.training_cost,
                "Held-out coordinates leaked into their training seed or camera fit");
        score_changed |= a.validation_loss != b.validation_loss;
    }
    require(score_changed, "Held-out perturbation never reached independent scoring");
}
void refusal() {
    Fixture f;
    f.frames.assign(5, {800, 600});
    for (unsigned i = 0; i < 5; ++i)
        for (unsigned j = i + 1; j < 5; ++j)
            f.matches.push_back({i, j, {{300, 200}, {300, 200}}, 1});
    const auto s = select_rotation_camera_family(f.frames, f.matches, 2);
    require(s.completed && !s.available && !s.selected && s.tracks.size() == 1,
            "Insufficient independent geometry silently fell back to a claimed model");
    require(s.observation_tracks.size() == f.matches.size(),
            "Unsupported geometry lost original observations");
}
void invalid() {
    auto f = fixture(true);
    RotationCameraSelectionConfig c;
    c.folds = 1;
    rejects([&] { select_rotation_camera_family(f.frames, f.matches, 2, c); });
    c = {};
    c.grouping_radius = 0;
    rejects([&] { select_rotation_camera_family(f.frames, f.matches, 2, c); });
    auto duplicate = f.matches;
    duplicate.push_back(duplicate.front());
    rejects([&] { select_rotation_camera_family(f.frames, duplicate, 2); });
    auto alias = f.matches.front();
    alias.points.left.x += .1;
    alias.points.right.x += .1;
    f.matches.push_back(alias);
    c = {};
    c.maximum_group_distance_checks = 1;
    const auto budget = select_rotation_camera_family(f.frames, f.matches, 2, c);
    require(budget.completed && !budget.available &&
                budget.status == "refused_camera_model_grouping_budget" && budget.tracks.empty(),
            "Exhausted grouping work yielded partial validation roles");
    RotationCameraConfig camera;
    camera.maximum_polar_iterations = 0;
    rejects([&] { select_rotation_camera_family(f.frames, f.matches, 2, {}, camera); });
}
void writer() {
    const auto f = fixture(true);
    auto s = select_rotation_camera_family(f.frames, f.matches, 2);
    const auto root =
        std::filesystem::temp_directory_path() /
        ("panorama-selection-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    write_rotation_camera_selection(root, s);
    s.candidates[1].mean_loss += 1;
    rejects([&] { write_rotation_camera_selection(root / "stale", s); });
    require(!std::filesystem::exists(root / "stale"), "Stale model choice created an output");
    std::filesystem::remove_all(root);
}
void review_refusal() {
    const std::vector<RgbImage> images(2, RgbImage{64, 64, std::vector<std::uint8_t>(64 * 64 * 3)});
    const std::vector<Homography> poses(2, identity_homography);
    const std::array<std::vector<Homography>, 1> seeds{poses};
    const std::array<NativeGeometryPair, 1> pairs{{{0, 1, true}}};
    const std::array<SeriesFitMatch, 1> points{{{0, 1, {{10, 10}, {10, 10}}, 1}}};
    std::size_t callbacks = 0;
    const auto review = review_rotation_camera_hypotheses(
        images, seeds, poses, pairs, points, 1, [&](auto, auto) { ++callbacks; }, {}, true);
    require(review.completed && !review.image_supported && !review.initialization && !review.bundle &&
                review.model_selection && !review.model_selection->available && callbacks == 0,
            "Unavailable automatic selection fell back to a model or inspected RGB");
    require(review.model.reference == 1, "Refused automatic selection changed the declared reference source");
    const auto root = std::filesystem::temp_directory_path() /
                      ("panorama-selection-refusal-" +
                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    write_rotation_camera_review(root, images, review);
    require(std::filesystem::exists(root / "model-selection/metrics.json") &&
                !std::filesystem::exists(root / "native-audit"),
            "Refused model choice lost its evidence or produced a camera audit");
    auto changed = review;
    changed.model_selection->candidates[0].mean_loss = 1;
    rejects([&] { write_rotation_camera_review(root / "stale", images, changed); });
    require(!std::filesystem::exists(root / "stale"), "Stale camera selection created review output");
    std::filesystem::remove_all(root);
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 2, "Supply camera-selection case");
        const std::string_view name = argv[1];
        if (name == "pinhole")
            chosen(false);
        else if (name == "rule") {
            std::array<RotationCameraFamilyScore, 2> scores;
            scores[0].family = RotationCameraFamily::pinhole;
            scores[1].family = RotationCameraFamily::division;
            for (auto &s : scores) {
                s.qualified = true;
                s.mean_loss = 1;
                s.standard_error = .02;
            }
            scores[0].mean_loss = 1.01;
            require(choose_validated_camera_family(scores) == RotationCameraFamily::pinhole,
                    "Small validation gain unjustifiably selected the more complex camera");
            scores[0].mean_loss = 1.03;
            require(choose_validated_camera_family(scores) == RotationCameraFamily::division,
                    "Clear held-out improvement failed to select the radial camera");
            scores[1].qualified = false;
            require(choose_validated_camera_family(scores) == RotationCameraFamily::pinhole,
                    "Unqualified radial camera influenced selection");
            scores[0].qualified = false;
            require(!choose_validated_camera_family(scores), "Missing validation silently selected a camera");
            scores[0].qualified = true;
            scores[0].mean_loss = std::numeric_limits<double>::quiet_NaN();
            rejects([&] { (void)choose_validated_camera_family(scores); });
        } else if (name == "division")
            chosen(true);
        else if (name == "grouping")
            grouping();
        else if (name == "order")
            order();
        else if (name == "leakage")
            leakage();
        else if (name == "refusal")
            refusal();
        else if (name == "invalid")
            invalid();
        else if (name == "writer")
            writer();
        else if (name == "review_refusal")
            review_refusal();
        else
            throw std::invalid_argument("Unknown camera-selection case");
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
