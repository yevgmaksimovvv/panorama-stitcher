#include "native_probe_io.hpp"
#include "panorama/rotation_camera_initialization.hpp"
#include "panorama/rotation_camera_io.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
using namespace panorama;
namespace {
void require(bool value, const char *message) {
    if (!value)
        throw std::runtime_error(message);
}
template <class F> void rejects(F action) {
    bool rejected = false;
    try {
        action();
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    require(rejected, "Malformed multi-start context was silently skipped");
}
Homography multiply(const Homography &a, const Homography &b) {
    Homography c{};
    for (unsigned r = 0; r < 3; ++r)
        for (unsigned j = 0; j < 3; ++j)
            for (unsigned k = 0; k < 3; ++k)
                c[3 * r + j] += a[3 * r + k] * b[3 * k + j];
    return c;
}
Homography rotation(double yaw, double pitch) {
    const auto c = std::cos(yaw), s = std::sin(yaw), a = std::cos(pitch), b = std::sin(pitch);
    return multiply({c, 0, s, 0, 1, 0, -s, 0, c}, {1, 0, 0, 0, a, -b, 0, b, a});
}
// Independent unbounded sensor projection, never production
// original_coordinate/residual.
Point2d projection(const RotationCamera &a, const RotationCamera &b, Point2d p) {
    const auto &ka = a.intrinsics(), &kb = b.intrinsics();
    const auto &ra = a.camera_to_world(), &rb = b.camera_to_world();
    const long double local[]{(p.x - ka.cx) / ka.fx, (p.y - ka.cy) / ka.fy, 1};
    long double world[3]{}, target[3]{};
    for (unsigned r = 0; r < 3; ++r)
        for (unsigned c = 0; c < 3; ++c)
            world[r] += ra[3 * r + c] * local[c];
    for (unsigned r = 0; r < 3; ++r)
        for (unsigned c = 0; c < 3; ++c)
            target[r] += rb[3 * c + r] * world[c];
    require(target[2] > 0, "Independent fitting residual lost positive depth");
    return {double(kb.fx * target[0] / target[2] + kb.cx), double(kb.fy * target[1] / target[2] + kb.cy)};
}
struct Fixture {
    std::vector<SeriesFrame> frames;
    std::vector<RotationCamera> truth;
    std::vector<std::vector<Homography>> seeds;
    std::vector<SeriesFitMatch> matches;
};
Fixture fixture() {
    Fixture f;
    std::vector<RotationCamera> biased;
    for (unsigned i = 0; i < 5; ++i) {
        f.frames.push_back({321, 257});
        const auto offset = double(i) - 2, focal = 230. + 18 * i;
        const auto r = rotation(.07 * offset, .025 * std::sin(offset));
        f.truth.emplace_back(PinholeIntrinsics{321, 257, focal, focal, 160, 128}, r);
        biased.emplace_back(PinholeIntrinsics{321, 257, 1.18 * focal, 1.18 * focal, 160, 128},
                            i == 2 ? r : multiply(rotation(.012 * std::cos(i), .01 * std::sin(i)), r));
    }
    for (unsigned a = 0; a < 5; ++a)
        for (unsigned b = a + 1; b < 5; ++b)
            for (unsigned y = 48; y <= 208; y += 32)
                for (unsigned x = 64; x <= 256; x += 32) {
                    const Point2d p{double(x), double(y)};
                    const auto q = projection(f.truth[a], f.truth[b], p);
                    if (q.x >= 0 && q.x <= 320 && q.y >= 0 && q.y <= 256)
                        f.matches.push_back({a, b, {p, q}, .1});
                }
    const auto seed = [&](const auto &cameras) {
        std::vector<Homography> poses;
        const auto focal = cameras[2].intrinsics().fx;
        const Homography common{focal, 0, 160, 0, focal, 128, 0, 0, 1};
        for (const auto &c : cameras) {
            const auto &k = c.intrinsics();
            poses.push_back(
                multiply(common, multiply(c.camera_to_world(), Homography{1 / k.fx, 0, -k.cx / k.fx, 0,
                                                                          1 / k.fy, -k.cy / k.fy, 0, 0, 1})));
        }
        return poses;
    };
    f.seeds.push_back(seed(biased));
    f.seeds.push_back(seed(f.truth));
    f.seeds.push_back(std::vector<Homography>(5, identity_homography)); // Unobservable focal initializer.
    return f;
}
long double independent_cost(std::span<const RotationCamera> cameras, std::span<const SeriesFitMatch> matches,
                             double huber) {
    long double total = 0;
    const auto loss = [&](Point2d actual, Point2d target) {
        const auto distance = std::hypot((long double)actual.x - target.x, (long double)actual.y - target.y);
        return distance <= huber ? distance * distance / 2 : huber * (distance - huber / 2);
    };
    for (const auto &m : matches)
        total += m.weight *
                 (loss(projection(cameras[m.source], cameras[m.target], m.points.left), m.points.right) +
                  loss(projection(cameras[m.target], cameras[m.source], m.points.right), m.points.left));
    return total;
}
void selection() {
    const auto f = fixture();
    const auto result = initialize_rotation_cameras(f.frames, f.seeds, f.matches, 2);
    require(result.qualified && result.selected && result.starts.size() == 3 && !result.starts[2].available,
            "Numerical multi-start did not retain/exclude the unobservable start");
    double minimum = 1e100;
    for (std::size_t i = 0; i < f.seeds.size(); ++i) {
        const auto model = estimate_rotation_cameras(f.frames, f.seeds[i], 2);
        if (!model.available)
            continue;
        const auto fit = refine_rotation_cameras(model.cameras, f.matches, 2);
        const auto cost = independent_cost(fit.proposed, f.matches, fit.configuration.huber_pixels);
        require(std::abs(cost - fit.final_cost) < 1e-8L * (1 + cost),
                "Multi-start objective differs from independent two-way "
                "native-pixel Huber cost");
        if (result.starts[i].qualified)
            minimum = std::min(minimum, fit.final_cost);
        if (i == *result.selected) {
            double maximum = 0;
            for (const auto &m : f.matches) {
                const auto p = projection(fit.proposed[m.source], fit.proposed[m.target], m.points.left);
                maximum = std::max(maximum, std::hypot(p.x - m.points.right.x, p.y - m.points.right.y));
            }
            require(maximum < 1e-3, "Selected camera model disagrees with "
                                    "independent known sensor points");
            std::cout << "Independent maximum sensor error " << maximum << " / matches " << f.matches.size()
                      << '\n';
        }
    }
    require(result.starts[*result.selected].final_cost == minimum,
            "Initializer selected a model using something other than qualified "
            "minimum training cost");
}
void order() {
    auto f = fixture();
    const auto a = initialize_rotation_cameras(f.frames, f.seeds, f.matches, 2);
    std::reverse(f.seeds.begin(), f.seeds.end());
    const auto b = initialize_rotation_cameras(f.frames, f.seeds, f.matches, 2);
    require(a.selected && b.selected && a.qualified && b.qualified &&
                a.seeds[*a.selected] == b.seeds[*b.selected],
            "Seed enumeration changed the unique cost winner");
    require(a.matches.size() == f.matches.size() && b.matches.size() == f.matches.size(),
            "A start changed the fixed training observation count");
    for (std::size_t i = 0; i < f.matches.size(); ++i)
        require(a.matches[i].source == b.matches[i].source && a.matches[i].target == b.matches[i].target &&
                    a.matches[i].weight == b.matches[i].weight &&
                    a.matches[i].points.left.x == b.matches[i].points.left.x &&
                    a.matches[i].points.left.y == b.matches[i].points.left.y &&
                    a.matches[i].points.right.x == b.matches[i].points.right.x &&
                    a.matches[i].points.right.y == b.matches[i].points.right.y,
                "Camera starts selected different observations/weights");
}
void budget() {
    const auto f = fixture();
    RotationCameraBundleConfig config;
    config.maximum_iterations = 1;
    const auto result =
        initialize_rotation_cameras(f.frames, std::span(f.seeds).first(1), f.matches, 2, {}, config);
    require(result.selected && !result.qualified && !result.starts[0].qualified &&
                !result.starts[0].converged,
            "Exhausted optimization budget was called calibrated");
}
void invalid() {
    auto f = fixture();
    rejects([&] { initialize_rotation_cameras(f.frames, {}, f.matches, 2); });
    auto many = f.seeds;
    many.resize(33, many[0]);
    rejects([&] { initialize_rotation_cameras(f.frames, many, f.matches, 2); });
    f.seeds[0].pop_back();
    rejects([&] { initialize_rotation_cameras(f.frames, f.seeds, f.matches, 2); });
    f = fixture();
    f.matches[0].weight = 0;
    rejects([&] { initialize_rotation_cameras(f.frames, std::span(f.seeds).last(1), f.matches, 2); });
    f = fixture();
    f.matches[0].points.right.x = 321;
    rejects([&] { initialize_rotation_cameras(f.frames, std::span(f.seeds).last(1), f.matches, 2); });
    f = fixture();
    RotationCameraBundleConfig config;
    config.maximum_iterations = 0;
    rejects(
        [&] { initialize_rotation_cameras(f.frames, std::span(f.seeds).last(1), f.matches, 2, {}, config); });
    std::vector<RgbImage> images(5, RgbImage{321, 257, std::vector<std::uint8_t>(321 * 257 * 3)});
    std::vector<NativeGeometryPair> pairs{{0, 1, true}};
    const auto &sampling = f.seeds[1];
    const auto unavailable =
        review_rotation_camera_hypotheses(images, std::span(f.seeds).last(1), sampling, pairs, f.matches, 2);
    require(unavailable.completed && !unavailable.model.available && !unavailable.image_supported,
            "Unobservable camera initialization acquired an image-support decision");
    images[0].pixels.pop_back();
    rejects([&] {
        review_rotation_camera_hypotheses(images, std::span(f.seeds).last(1), sampling, pairs, f.matches, 2);
    });
    images[0].pixels.push_back(0);
    pairs.push_back(pairs[0]);
    rejects([&] {
        review_rotation_camera_hypotheses(images, std::span(f.seeds).last(1), sampling, pairs, f.matches, 2);
    });
}
void saved(const std::filesystem::path &root, const std::filesystem::path &proof) {
    namespace fs = std::filesystem;
    using verification::native_io::csv;
    using verification::native_io::finish;
    using verification::native_io::index;
    using verification::native_io::number;
    require(!fs::exists(proof), "Saved initialization proof output must be new");
    const auto camera_rows = csv(root / "bundle/initial-cameras.csv", 16),
               seed_rows = csv(root / "initialization/seeds.csv", 11),
               match_rows = csv(root / "initialization/fitting-matches.csv", 7),
               start_rows = csv(root / "initialization/starts.csv", 12),
               sampling_rows = csv(root / "initialization/frozen-sampling-poses.csv", 10),
               context = csv(root / "initialization/context.csv", 3);
    std::vector<SeriesFrame> frames;
    for (const auto &r : camera_rows) {
        require(index(r[0]) == frames.size(), "Saved camera source order differs");
        frames.push_back({index(r[1]), index(r[2])});
    }
    std::vector<std::vector<Homography>> seeds(start_rows.size());
    for (const auto &r : seed_rows) {
        const auto i = index(r[0]);
        require(i < seeds.size() && index(r[1]) == seeds[i].size(), "Saved initialization order differs");
        Homography h{};
        for (unsigned j = 0; j < 9; ++j)
            h[j] = number(r[j + 2]);
        seeds[i].push_back(h);
    }
    std::vector<SeriesFitMatch> matches;
    for (const auto &r : match_rows)
        matches.push_back({index(r[0]),
                           index(r[1]),
                           {{number(r[2]), number(r[3])}, {number(r[4]), number(r[5])}},
                           number(r[6])});
    require(context.size() == 1 && index(context[0][1]) == frames.size() &&
                index(context[0][2]) == seeds.size(),
            "Saved initialization context dimensions differ");
    const auto reference = index(context[0][0]);
    const auto replay = initialize_rotation_cameras(frames, seeds, matches, reference);
    double maximum_cost_error = 0;
    std::size_t residuals = 0;
    for (std::size_t i = 0; i < replay.starts.size(); ++i) {
        const auto &s = replay.starts[i];
        const auto &r = start_rows[i];
        require(index(r[0]) == i && bool(index(r[1])) == (replay.selected && *replay.selected == i) &&
                    bool(index(r[2])) == s.available && bool(index(r[3])) == s.qualified &&
                    bool(index(r[4])) == s.converged && bool(index(r[5])) == s.focal_domain_limited &&
                    bool(index(r[6])) == s.numerically_stalled && number(r[7]) == s.initial_cost &&
                    number(r[8]) == s.final_cost && index(r[9]) == s.numerical_rank &&
                    index(r[10]) == s.parameters && r[11] == s.status,
                "Saved initializer decisions differ from deterministic original-match "
                "replay");
        if (!s.available)
            continue;
        const auto model = estimate_rotation_cameras(frames, seeds[i], reference);
        const auto fit = refine_rotation_cameras(model.cameras, matches, reference);
        const auto cost = independent_cost(fit.proposed, matches, fit.configuration.huber_pixels);
        maximum_cost_error = std::max(maximum_cost_error, double(std::abs(cost - fit.final_cost)));
        require(std::abs(cost - fit.final_cost) <= 1e-8L * (1 + cost),
                "Saved real-photo objective differs from independent pixel "
                "reprojection");
        residuals += 4 * matches.size();
    }
    std::vector<Homography> sampling;
    for (const auto &r : sampling_rows) {
        require(index(r[0]) == sampling.size(), "Saved sampling source order differs");
        Homography h{};
        for (unsigned j = 0; j < 9; ++j)
            h[j] = number(r[j + 1]);
        sampling.push_back(h);
    }
    const auto pair_rows = csv(root / "bundle/proposed-native/pairs.csv", 17),
               edge_rows = csv(root.parent_path() / "edges.csv", 12);
    std::vector<NativeGeometryPair> pairs;
    require(pair_rows.size() == edge_rows.size(), "Physical family lost a submitted pair");
    for (std::size_t i = 0; i < pair_rows.size(); ++i) {
        const auto &p = pair_rows[i], &e = edge_rows[i];
        require(index(p[1]) == index(e[1]) && index(p[2]) == index(e[2]) && index(p[3]) == index(e[3]),
                "Rejected H graph changed accepted direct-pair obligations");
        pairs.push_back({index(p[1]), index(p[2]), bool(index(p[3]))});
    }
    std::vector<RgbImage> images;
    for (std::size_t f = 0; f < frames.size(); ++f)
        images.push_back(read_rgb8(root.parent_path() / ("F" + std::to_string(f) + ".png")));
    const auto review = review_rotation_camera_hypotheses(images, seeds, sampling, pairs, matches, reference);
    require(review.initialization && review.initialization->selected == replay.selected,
            "Saved RGB replay changed its training winner");
    write_rotation_camera_review(proof / "review", images, review);
    std::ofstream out(proof / "verification.json");
    out << std::setprecision(17) << std::boolalpha << "{\"training_starts_replayed\":" << replay.starts.size()
        << ",\"same_original_pixel_training_matches\":" << matches.size()
        << ",\"independent_reprojection_residual_components\":" << residuals
        << ",\"maximum_independent_training_cost_error\":" << maximum_cost_error
        << ",\"all_direct_pair_obligations_unchanged\":true,\"one_frozen_"
           "sampling_chart\":true"
        << ",\"native_rgb_replayed\":true,\"native_image_supported\":" << review.image_supported
        << ",\"quality_thresholds_changed\":false,\"publication_permitted\":"
           "false}\n";
    finish(out);
    std::cout << "Saved real-photo starts " << replay.starts.size() << " / independent residuals "
              << residuals << " / maximum cost error " << maximum_cost_error << '\n';
}
} // namespace
int main(int argc, char **argv) {
    try {
        if (argc == 4 && std::string_view(argv[1]) == "--saved") {
            saved(argv[2], argv[3]);
            return 0;
        }
        require(argc == 2, "Supply initialization test case");
        const std::string_view test = argv[1];
        if (test == "selection")
            selection();
        else if (test == "order")
            order();
        else if (test == "budget")
            budget();
        else if (test == "invalid")
            invalid();
        else
            throw std::invalid_argument("Unknown initialization test");
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
