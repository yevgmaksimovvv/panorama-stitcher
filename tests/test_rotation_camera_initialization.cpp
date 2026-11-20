#include "reference_camera_projection.hpp"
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
    return verification::reference_camera_projection(a, b, p);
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
    RotationCameraBundleConfig configuration;
    const auto settings = csv(root / "bundle/configuration.csv", 10);
    require(settings.size() == 1, "Saved bundle configuration absent");
    const auto &c = settings[0];
    configuration.maximum_iterations = index(c[0]);
    configuration.maximum_damping_trials = index(c[1]);
    configuration.maximum_matches = index(c[2]);
    configuration.huber_pixels = number(c[3]);
    configuration.initial_damping = number(c[4]);
    configuration.maximum_rotation_increment = number(c[5]);
    configuration.maximum_log_focal_increment = number(c[6]);
    configuration.minimum_focal_ratio = number(c[7]);
    configuration.maximum_focal_ratio = number(c[8]);
    configuration.shared_normalized_focal = bool(index(c[9]));
    if (fs::exists(root / "bundle/lens-configuration.csv")) {
        const auto lens = csv(root / "bundle/lens-configuration.csv", 2);
        require(lens.size() == 1 && index(lens[0][0]) <= 1, "Saved lens configuration malformed");
        configuration.refine_division_lenses = bool(index(lens[0][0]));
        configuration.maximum_division_increment = number(lens[0][1]);
    }
    if (fs::exists(root / "bundle/lens-sharing.csv")) {
        const auto sharing = csv(root / "bundle/lens-sharing.csv", 1);
        require(sharing.size() == 1 && index(sharing[0][0]) == 1, "Saved lens sharing malformed");
        configuration.shared_division_coefficient = true;
    }
    const auto camera_rows =
                   verification::native_io::camera_csv(root / "bundle/initial-cameras.csv", 16).rows,
               seed_rows = csv(root / "initialization/seeds.csv", 11),
               match_rows = csv(root / "initialization/fitting-matches.csv", 7),
               start_rows =
                   csv(root / "initialization/starts.csv", configuration.refine_division_lenses ? 13 : 12),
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
    RotationCameraConfig camera_config;
    if (configuration.shared_normalized_focal)
        camera_config.intrinsics = RotationCameraIntrinsics::shared_normalized_focal;
    const auto replay =
        initialize_rotation_cameras(frames, seeds, matches, reference, camera_config, configuration);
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
        if (configuration.refine_division_lenses)
            require(bool(index(r[12])) == s.lens_domain_limited, "Saved lens-domain decision changed");
        if (!s.available)
            continue;
        const auto model = estimate_rotation_cameras(frames, seeds[i], reference, camera_config);
        const auto fit = refine_rotation_cameras(model.cameras, matches, reference, configuration);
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
    const auto pair_file = fs::exists(root / "bundle/proposed-native/pairs.csv")
                               ? root / "bundle/proposed-native/pairs.csv"
                               : root / "native-audit/pairs.csv";
    const auto pair_rows = csv(pair_file, 17);
    std::vector<NativeGeometryPair> pairs;
    const auto edge_file = root.parent_path() / "edges.csv";
    if (fs::exists(edge_file)) {
        const auto edge_rows = csv(edge_file, 12);
        require(pair_rows.size() == edge_rows.size(), "Physical family lost a submitted pair");
        for (std::size_t i = 0; i < pair_rows.size(); ++i) {
            const auto &p = pair_rows[i], &e = edge_rows[i];
            require(index(p[1]) == index(e[1]) && index(p[2]) == index(e[2]) && index(p[3]) == index(e[3]),
                    "Rejected H graph changed accepted direct-pair obligations");
            pairs.push_back({index(p[1]), index(p[2]), bool(index(p[3]))});
        }
    } else {
        const auto links = csv(root.parent_path() / "links.csv", 5);
        require(frames.size() >= 5 && links.size() == frames.size() && pair_rows.size() == links.size(),
                "Ordered camera review lost a loop obligation");
        for (std::size_t i = 0; i < links.size(); ++i) {
            const auto from = i == 0 ? 0 : i - 1;
            const auto to = i == 0 ? frames.size() - 1 : i;
            const auto &link = i == 0 ? links.back() : links[i - 1];
            const auto &p = pair_rows[i];
            require(index(p[0]) == i && index(p[3]) == 1 && index(p[1]) == from && index(p[2]) == to &&
                        index(link[0]) == from && index(link[1]) == to,
                    "Ordered camera review changed the required closure or adjacent pair");
            pairs.push_back({from, to, true});
        }
    }
    std::vector<RgbImage> images;
    for (std::size_t f = 0; f < frames.size(); ++f)
        images.push_back(read_rgb8(root.parent_path() / ("F" + std::to_string(f) + ".png")));
    const auto review = review_rotation_camera_hypotheses(images, seeds, sampling, pairs, matches, reference,
                                                          {}, configuration);
    const auto sources = csv(pair_file.parent_path() / "sources.csv", 4);
    require(sources.size() == images.size(), "Saved native source binding count differs");
    for (std::size_t i = 0; i < images.size(); ++i)
        require(index(sources[i][0]) == i && index(sources[i][1]) == images[i].width &&
                    index(sources[i][2]) == images[i].height &&
                    std::stoull(sources[i][3]) == rgb8_fingerprint(images[i]),
                "Saved model remeasurement changed the original RGB source");
    require(review.initialization && review.initialization->selected == replay.selected,
            "Saved RGB replay changed its training winner");
    write_rotation_camera_review(proof / "review", images, review);
    const auto policy = csv(pair_file.parent_path() / "query-policy.csv", 10);
    require(policy.size() == 1 &&
                (policy[0][0] == "source_harris" || policy[0][0] == "source_harris_positive"),
            "Query completion comparison needs a source-Harris predecessor");
    std::ifstream before(pair_file.parent_path() / "observations.csv"),
        after(proof / "review/native-audit/observations.csv");
    std::string a, b;
    require(bool(std::getline(before, a)) && bool(std::getline(after, b)) && a == b,
            "Native observation schemas differ");
    std::size_t kept = 0, added = 0, rows = 0;
    while (std::getline(before, a)) {
        require(bool(std::getline(after, b)), "New query ledger lost original cells");
        const auto old_row = verification::native_io::row(a), new_row = verification::native_io::row(b);
        require(old_row.size() == 26 && new_row.size() == 26, "Native observation schema changed");
        if (old_row.back() != "source_no_harris_corner") {
            require(old_row == new_row,
                    "Query completion changed an existing measured or failed observation");
            ++kept;
        } else {
            require(std::equal(old_row.begin(), old_row.begin() + 5, new_row.begin()),
                    "Query completion changed source cell identities");
            added += new_row.back() != "source_no_harris_corner";
        }
        ++rows;
    }
    require(!std::getline(after, b) && !before.bad() && !after.bad(),
            "Query ledgers differ in size or read integrity");
    std::ofstream out(proof / "verification.json");
    out << std::setprecision(17) << std::boolalpha << "{\"training_starts_replayed\":" << replay.starts.size()
        << ",\"same_original_pixel_training_matches\":" << matches.size()
        << ",\"independent_reprojection_residual_components\":" << residuals
        << ",\"maximum_independent_training_cost_error\":" << maximum_cost_error
        << ",\"native_query_policy\":\"source_harris_positive_v1\",\"old_source_queries_and_measurements_"
           "unchanged\":"
        << kept << ",\"previously_empty_source_cells_filled\":" << added << ",\"fixed_ledger_rows\":" << rows
        << ",\"all_direct_pair_obligations_unchanged\":true,\"one_frozen_"
           "sampling_chart\":true"
        << ",\"native_rgb_remeasured\":true,\"native_image_supported\":" << review.image_supported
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
