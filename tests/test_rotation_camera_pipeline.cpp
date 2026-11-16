#include "panorama/detail/raster_canvas.hpp"
#include "panorama/native_image_geometry_io.hpp"
#include "panorama/rotation_camera_io.hpp"
#include "reference_rotation_camera_rgba.hpp"
#include "rotation_photo_fixture.hpp"
#include "series_cli.hpp"
#include <chrono>
#include <iomanip>
#include <iostream>
#include <sstream>
using namespace panorama;
using namespace verification::native_io;
namespace {
std::string read(const fs::path &p) {
    std::ifstream in(p);
    require(bool(in), "Missing camera pipeline evidence");
    return {std::istreambuf_iterator<char>(in), {}};
}
std::vector<RotationCamera> cameras(const fs::path &p) {
    const auto rows = csv(p, 17);
    std::vector<RotationCamera> out;
    for (std::size_t f = 0; f < rows.size(); ++f) {
        const auto &r = rows[f];
        require(index(r[0]) == f, "Saved camera source order differs");
        Homography m{};
        for (unsigned j = 0; j < 9; ++j)
            m[j] = number(r[j + 8]);
        out.emplace_back(PinholeIntrinsics{index(r[2]), index(r[3]), number(r[4]), number(r[5]), number(r[6]),
                                           number(r[7])},
                         m);
    }
    return out;
}
Point2d reference_project(const RotationCamera &a, const RotationCamera &b, Point2d pixel) {
    const auto &ka = a.intrinsics(), &kb = b.intrinsics();
    const auto &ra = a.camera_to_world(), &rb = b.camera_to_world();
    const std::array<long double, 3> p{(pixel.x - ka.cx) / ka.fx, (pixel.y - ka.cy) / ka.fy, 1};
    std::array<long double, 3> w{}, q{};
    for (unsigned r = 0; r < 3; ++r)
        for (unsigned c = 0; c < 3; ++c)
            w[r] += ra[3 * r + c] * p[c];
    for (unsigned r = 0; r < 3; ++r)
        for (unsigned c = 0; c < 3; ++c)
            q[r] += rb[3 * c + r] * w[c];
    require(q[2] > 0, "Known controlled camera match has negative depth");
    return {double(kb.fx * q[0] / q[2] + kb.cx), double(kb.fy * q[1] / q[2] + kb.cy)};
}
void recovery_picture(const fs::path &path, const std::vector<RgbImage> &images,
                      const RotationCameraImageReview &r, double known_error) {
    const auto before = render_rotation_camera_rays(images, r.model.cameras),
               after = render_rotation_camera_rays(images, selected_rotation_cameras(r));
    const auto width = before.directions.width, height = before.directions.height;
    std::size_t lx = width, rx = 0, ty = height, by = 0;
    for (std::size_t p = 0; p < width * height; ++p)
        if (before.directions.source_mask[p] || after.directions.source_mask[p]) {
            lx = std::min(lx, p % width);
            rx = std::max(rx, p % width);
            ty = std::min(ty, p / width);
            by = std::max(by, p / width);
        }
    require(lx <= rx && ty <= by, "Recovery comparison has no observed source directions");
    const auto crop = [&](const RgbImage &image) {
        RgbImage out{rx - lx + 1, by - ty + 1, std::vector<std::uint8_t>((rx - lx + 1) * (by - ty + 1) * 3)};
        for (std::size_t y = 0; y < out.height; ++y)
            for (std::size_t x = 0; x < out.width; ++x)
                for (unsigned c = 0; c < 3; ++c)
                    out.pixels[3 * (y * out.width + x) + c] =
                        image.pixels[3 * ((ty + y) * width + lx + x) + c];
        return out;
    };
    detail::raster::Canvas sheet(1680, 860);
    sheet.text(20, 20, "NEW PHYSICAL MODEL / UNSUPPORTED INITIALIZER CONTROL", 2);
    sheet.text(20, 62, "SAME RGB / SAME WORLD WINDOW / MISSING DIRECTIONS STAY GREY / NO LOCAL SHIFT APPLIED",
               1);
    sheet.text(20, 108, "INITIAL SEED / ZERO VALID NATIVE MATCHES", 2);
    sheet.text(860, 108, "FITTED HYPOTHESIS / 10 OF 10 LINKS", 2);
    sheet.fit(crop(before.checkerboard), 20, 150, 800, 560);
    sheet.fit(crop(after.checkerboard), 860, 150, 800, 560);
    std::ostringstream number;
    number << std::fixed << std::setprecision(4) << known_error;
    sheet.text(20, 745,
               "NO ACCEPTED BASELINE / NO FROZEN GAIN CLAIM / MAX KNOWN SENSOR ERROR " + number.str() + " PX",
               1);
    sheet.text(20, 780,
               "CONTROL VIEWS GENERATED FROM ONE REAL PHOTO / NOT INDEPENDENTLY CAPTURED PHOTOGRAPHS", 1);
    sheet.text(20, 815,
               "GEOMETRY CONTROL ONLY / COLOUR, SEAMS AND CONTINUOUS SPHERICAL COVERAGE NOT CERTIFIED", 1);
    sheet.save(path);
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 3 || (argc == 4 && std::string_view(argv[3]) == "--retain"),
                "Supply real photograph, output parent and optional --retain");
        const bool retain = argc == 4;
        auto root = fs::weakly_canonical(argv[2]);
        if (!retain)
            root /= "run-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
        require(!fs::exists(root), "RGB camera pipeline evidence must be new");
        const auto data = verification::camera_photo::controlled(fs::canonical(argv[1]), root, false);
        std::vector<std::string> args{"panorama_align_series", (root / "result").string()};
        for (std::size_t f = 0; f < data.images.size(); ++f)
            args.push_back((root / "input" / ("F" + std::to_string(f) + ".png")).string());
        args.insert(args.end(), {"--rotation-camera-review", "--attempts", "0"});
        std::vector<std::string_view> views;
        for (const auto &arg : args)
            views.push_back(arg);
        std::ostringstream out, err;
        const auto code = run_align_series(views, out, err);
        std::ofstream(root / "console.txt") << out.str() << err.str();
        std::cout << "Camera ordinary RGB pipeline " << root << '\n' << out.str() << err.str();
        require(code == 0, "Ordinary RGB camera pipeline returned an error");
        const auto review = root / "result/rotation-camera-review";
        const auto metrics = read(review / "metrics.json"), state = read(root / "result/pipeline-state.json");
        require(verification::json_root_flag(metrics, "native_image_supported") &&
                    verification::json_root_flag(metrics, "new_hypothesis_assessed") &&
                    verification::json_root_flag(metrics, "new_hypothesis_complete_source_domains") &&
                    verification::json_root_flag(metrics, "new_hypothesis_fitting_positive_depth") &&
                    !verification::json_root_flag(metrics, "bundle_refinement_assessed") &&
                    !verification::json_root_flag(metrics, "bundle_adopted") &&
                    !verification::json_root_flag(metrics, "bundle_frozen_targets_nonregressing") &&
                    !verification::json_root_flag(metrics, "publication_permitted") &&
                    verification::json_root_flag(state, "processing_completed") &&
                    verification::json_root_flag(state, "rotation_camera_native_image_supported") &&
                    !verification::json_root_flag(state, "panorama_permitted"),
                "RGB-derived camera fit failed independent native gates or bypassed publication policy");
        const auto rig = cameras(review / "cameras.csv");
        require(rig.size() == 5, "Camera pipeline lost a submitted source");
        const auto checked = verification::camera_ray_oracle::independent_coverage(
            sample_spherical_ray_coverage(rig, 1024, 512), data.images, review);
        std::vector<RotationCamera> truth;
        for (std::size_t f = 0; f < 5; ++f)
            truth.emplace_back(
                PinholeIntrinsics{321, 257, data.known_focals[f], data.known_focals[f], 160, 128},
                data.known_rotations[f]);
        double maximum_error = 0;
        std::size_t positions = 0;
        for (unsigned f = 0; f < 5; ++f)
            for (unsigned target = 0; target < 5; ++target)
                if (target != f)
                    for (unsigned y = 0; y <= 8; ++y)
                        for (unsigned x = 0; x <= 8; ++x) {
                            const Point2d p{-.5 + 321. * x / 8, -.5 + 257. * y / 8};
                            const auto expected = reference_project(truth[f], truth[target], p);
                            if (expected.x < -.5 || expected.y < -.5 || expected.x > 320.5 ||
                                expected.y > 256.5)
                                continue;
                            const auto actual = reference_project(rig[f], rig[target], p);
                            maximum_error = std::max(
                                maximum_error, std::hypot(actual.x - expected.x, actual.y - expected.y));
                            ++positions;
                        }
        require(positions > 1000 && maximum_error <= rotation_camera_native_config().maximum_median_drift,
                "RGB-derived cameras disagree with independent known native coordinates");
        const auto pose_rows = csv(root / "result/diagnostic-poses.csv", 10),
                   edge_rows = csv(root / "result/edges.csv", 12),
                   match_rows = csv(review / "bundle/fitting-matches.csv", 7);
        std::vector<Homography> poses;
        std::vector<NativeGeometryPair> pairs;
        std::vector<SeriesFitMatch> matches;
        for (const auto &r : pose_rows) {
            Homography h{};
            for (unsigned c = 0; c < 9; ++c)
                h[c] = number(r[c + 1]);
            poses.push_back(h);
        }
        for (const auto &r : edge_rows)
            pairs.push_back({index(r[1]), index(r[2]), bool(index(r[5]))});
        for (const auto &r : match_rows)
            matches.push_back({index(r[0]),
                               index(r[1]),
                               {{number(r[2]), number(r[3])}, {number(r[4]), number(r[5])}},
                               number(r[6])});
        std::size_t reference = poses.size();
        for (std::size_t f = 0; f < poses.size(); ++f) {
            bool identity = poses[f][8] != 0;
            for (unsigned j = 0; j < 9 && identity; ++j)
                identity = std::abs(poses[f][j] / poses[f][8] - identity_homography[j]) < 1e-12;
            if (identity) {
                require(reference == poses.size(), "Ambiguous source reference camera");
                reference = f;
            }
        }
        require(reference < poses.size(), "Missing initial source reference camera");
        const auto replay = review_rotation_camera_images(data.images, poses, pairs, reference, {},
                                                          rotation_camera_native_config(), {}, matches);
        require(replay.bundle_adopted && replay.image_supported,
                "Replayed RGB-only camera bundle changed its decision");
        const auto replayed_cameras = selected_rotation_cameras(replay);
        for (std::size_t f = 0; f < rig.size(); ++f)
            require(replayed_cameras[f].camera_to_world() == rig[f].camera_to_world() &&
                        replayed_cameras[f].intrinsics().fx == rig[f].intrinsics().fx,
                    "Saved camera model differs from its owned original-RGB fitting inputs");
        const auto rejects_stale = [&](const RotationCameraImageReview &stale) {
            bool rejected = false;
            try {
                write_rotation_camera_review(root / "stale-must-not-exist", data.images, stale);
            } catch (const std::invalid_argument &) {
                rejected = true;
            }
            require(rejected && !fs::exists(root / "stale-must-not-exist"),
                    "Stale camera bundle evidence was exported");
        };
        auto stale = replay;
        stale.bundle->matches[0].points.left.x += .125;
        rejects_stale(stale);
        stale = replay;
        stale.bundle_visibility->complete_source_domains = false;
        rejects_stale(stale);
        stale = replay;
        stale.bundle_adopted = false;
        rejects_stale(stale);
        stale = replay;
        stale.bundle->proposed[0] = increment_rotation_camera(stale.bundle->proposed[0], {.001, 0, 0}, 0);
        rejects_stale(stale);
        auto biased = replay.model.cameras;
        for (std::size_t f = 0; f < biased.size(); ++f)
            if (f != reference)
                biased[f] = increment_rotation_camera(biased[f],
                                                      {.015, .07 * (double(f) - double(reference)), 0}, .10);
        const auto biased_poses = rotation_camera_pose_matrices(biased, reference);
        std::vector<std::vector<Homography>> seeds{biased_poses, biased_poses};
        // Both stress seeds come from image-derived cameras. Their fixed bias
        // is unrelated to the known evaluation poses. Sampling stays frozen.
        seeds[1][0][2] += .001;
        std::size_t fresh_audit_pairs = 0;
        const auto multi = review_rotation_camera_hypotheses(
            data.images, seeds, poses, pairs, matches, reference, [&](std::size_t done, std::size_t total) {
                require(total == pairs.size() && done == fresh_audit_pairs + 1,
                        "New hypothesis repeated/reset its native audit after selection");
                ++fresh_audit_pairs;
            });
        require(multi.initialization && multi.initialization->qualified && multi.image_supported &&
                    multi.native.sampling_reference_poses == poses && fresh_audit_pairs == pairs.size() &&
                    multi.kind == RotationCameraReviewKind::new_physical_hypothesis &&
                    multi.hypothesis_visibility && !multi.bundle_adopted && !multi.bundle_guard &&
                    !multi.bundle_baseline_native && !multi.bundle_proposal_native,
                "Training-selected camera start failed fixed-chart RGB controls");
        const auto seed_audit = audit_native_image_geometry(data.images, multi.model.camera_poses, pairs,
                                                            rotation_camera_native_config(), {}, {}, {},
                                                            poses, multi.model.cameras);
        require(!seed_audit.image_alignment_supported,
                "Stress initializer was already supported; new-hypothesis regression was not exercised");
        require(
            std::none_of(seed_audit.observations.begin(), seed_audit.observations.end(),
                         [](const auto &o) { return o.match_valid; }),
            "Stress initializer acquired valid frozen targets; zero-baseline regression was not exercised");
        const auto old_guard = assess_native_refinement(seed_audit, multi.native);
        require(!old_guard.material_gain,
                "An initializer with zero valid targets was reported to have measured refinement gain");
        if (retain)
            write_native_image_geometry(root / "seed-control-audit", data.images, multi.model.camera_poses,
                                        seed_audit, seed_audit.configuration, false);
        const auto new_rig = selected_rotation_cameras(multi);
        double new_maximum_error = 0;
        std::size_t new_positions = 0;
        for (unsigned f = 0; f < 5; ++f)
            for (unsigned target = 0; target < 5; ++target)
                if (target != f)
                    for (unsigned y = 0; y <= 8; ++y)
                        for (unsigned x = 0; x <= 8; ++x) {
                            const Point2d p{-.5 + 321. * x / 8, -.5 + 257. * y / 8};
                            const auto expected = reference_project(truth[f], truth[target], p);
                            if (expected.x < -.5 || expected.y < -.5 || expected.x > 320.5 ||
                                expected.y > 256.5)
                                continue;
                            const auto actual = reference_project(new_rig[f], new_rig[target], p);
                            new_maximum_error = std::max(
                                new_maximum_error, std::hypot(actual.x - expected.x, actual.y - expected.y));
                            ++new_positions;
                        }
        require(new_positions > 1000 &&
                    new_maximum_error <= rotation_camera_native_config().maximum_median_drift,
                "Fresh physical model disagrees with independent known original sensor coordinates");
        write_rotation_camera_review(root / "multistart-review", data.images, multi);
        if (retain)
            recovery_picture(root / "recovery.png", data.images, multi, new_maximum_error);
        auto changed_multi = multi;
        changed_multi.initialization->starts[0].final_cost += .1;
        rejects_stale(changed_multi);
        changed_multi = multi;
        changed_multi.initialization->matches[0].weight *= .5;
        rejects_stale(changed_multi);
        changed_multi = multi;
        changed_multi.sampling_reference_poses[0][2] += .1;
        rejects_stale(changed_multi);
        changed_multi = multi;
        changed_multi.kind = RotationCameraReviewKind::initializer_refinement;
        rejects_stale(changed_multi);
        changed_multi = multi;
        changed_multi.bundle_adopted = true;
        rejects_stale(changed_multi);
        changed_multi = multi;
        changed_multi.bundle_guard.emplace();
        rejects_stale(changed_multi);
        changed_multi = multi;
        changed_multi.hypothesis_visibility->fitting_observations_positive_depth = false;
        rejects_stale(changed_multi);
        auto wrong_images = data.images;
        std::swap(wrong_images.front(), wrong_images.back());
        const auto wrong =
            review_rotation_camera_hypotheses(wrong_images, seeds, poses, pairs, matches, reference);
        require(
            wrong.initialization && wrong.initialization->qualified && !wrong.image_supported &&
                !wrong.native.image_alignment_supported,
            "New hypothesis accepted stale fitting correspondences after source photographs were swapped");
        if (retain)
            write_rotation_camera_review(root / "wrong-frame-review", wrong_images, wrong);
        std::ofstream proof(root / "verification.json");
        proof
            << std::setprecision(17)
            << "{\"production_received_rgb_paths_only\":true,\"known_poses_used_only_for_control_generation_"
               "and_evaluation\":true,\"independently_captured_series\":false,\"held_out_scene\":false"
            << ",\"independent_native_coordinate_checks\":" << positions
            << ",\"maximum_known_native_transfer_error\":" << maximum_error
            << ",\"new_hypothesis_known_native_coordinate_checks\":" << new_positions
            << ",\"new_hypothesis_maximum_known_native_transfer_error\":" << new_maximum_error
            << ",\"new_hypothesis_rgb_audit_passes\":1,\"unsupported_seed_control\":true"
            << ",\"seed_valid_native_matches\":0,\"unsupported_seed_refinement_gain\":false"
            << ",\"wrong_source_photographs_refused\":true,\"new_hypothesis_claims_frozen_gain\":false"
            << ",\"all_rgba_pixels_checked\":" << checked.rgba_pixels
            << ",\"maximum_rgb8_code_error\":" << checked.maximum_code_error
            << ",\"stale_bundle_contexts_rejected\":11,\"training_multistart_rgb_verified\":true,\"new_"
               "camera_"
               "hypothesis_supported\":true,\"initializer_refinement_control_adopted\":true,\"quality_"
               "thresholds_"
               "changed\":false,\"publication_permitted\":false}\n";
        finish(proof);
        proof.close();
        std::cout << "Camera RGB-derived maximum known native error " << maximum_error << " / RGBA "
                  << checked.rgba_pixels << " / new hypothesis known error " << new_maximum_error
                  << " / stale contexts rejected 11\n";
        if (!retain)
            fs::remove_all(root);
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
