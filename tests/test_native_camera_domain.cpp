#include "native_probe_io.hpp"
#include "panorama/native_image_geometry_io.hpp"
#include "panorama/rotation_camera_io.hpp"
#include "sha256.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <numbers>
using namespace panorama;
using namespace verification::native_io;
namespace {
struct Fixture {
    std::vector<RgbImage> images;
    std::vector<RotationCamera> cameras;
    std::vector<Homography> poses;
    std::vector<NativeGeometryPair> pairs;
};
Fixture fixture() {
    Fixture out;
    const std::size_t width = 241, height = 161;
    const double focal = 140;
    for (unsigned i = 0; i < 8; ++i) {
        const double yaw = i * std::numbers::pi / 4, c = std::cos(yaw), s = std::sin(yaw);
        out.cameras.emplace_back(PinholeIntrinsics{width, height, focal, focal, 120, 80},
                                 Homography{c, 0, s, 0, 1, 0, -s, 0, c});
        RgbImage image{width, height, std::vector<std::uint8_t>(3 * width * height)};
        for (std::size_t y = 0; y < height; ++y)
            for (std::size_t x = 0; x < width; ++x) {
                const double u = (double(x) - 120) / focal, v = (double(y) - 80) / focal,
                             n = std::sqrt(u * u + v * v + 1);
                // Independent analytic world radiance, not production camera projection.
                const auto xx = (c * u + s) / n, yy = v / n, zz = (-s * u + c) / n;
                for (unsigned channel = 0; channel < 3; ++channel) {
                    const auto phase = .7 * channel;
                    const auto linear = .5 + .14 * std::sin(24 * xx + 17 * yy + 31 * zz + phase) +
                                        .13 * std::cos(37 * xx - 29 * yy + 11 * zz - phase) +
                                        .12 * std::sin(15 * xx + 41 * yy - 13 * zz + 2 * phase);
                    const auto encoded =
                        linear <= .0031308 ? 12.92 * linear : 1.055 * std::pow(linear, 1 / 2.4) - .055;
                    image.pixels[3 * (y * width + x) + channel] = std::uint8_t(std::lround(255 * encoded));
                }
            }
        out.images.push_back(std::move(image));
    }
    out.poses = rotation_camera_pose_matrices(out.cameras, 0);
    for (unsigned a = 0; a < 8; ++a)
        for (unsigned b = a + 1; b < 8; ++b)
            out.pairs.push_back({a, b, b == a + 1 || (a == 0 && b == 7)});
    return out;
}
void ring(const fs::path &output = {}) {
    const auto f = fixture();
    const auto result = review_rotation_camera_images(
        f.images, f.poses, f.pairs, 0, {}, rotation_camera_native_config(),
        [](auto done, auto total) { std::cout << "ring_native " << done << '/' << total << std::endl; });
    std::size_t supported = 0, required = 0, opposite_eligible = 0;
    for (const auto &p : result.native.pairs) {
        supported += p.supported;
        required += p.required;
        if (p.second - p.first == 4)
            opposite_eligible += p.eligible;
    }
    std::cout << result.status << " / required " << required << " / supported " << supported
              << " / opposite eligible " << opposite_eligible << " / eligible behind "
              << result.eligible_behind_camera << std::endl;
    if (!output.empty()) {
        write_rotation_camera_review(output, f.images, result);
        std::ofstream provenance(output / "control-provenance.json");
        provenance << "{\"analytic_world_radiance_control\":true,\"independently_captured_photographs\":"
                      "false,\"known_control_poses_supplied\":true,\"tests_camera_domain_and_rgb_matching_"
                      "not_pose_recovery\":true,\"camera_views\":8,\"unordered_pairs\":28,\"required_"
                      "neighbour_pairs\":8,\"quality_thresholds_changed\":false}\n";
        finish(provenance);
    }
    require(result.completed && result.image_supported && result.native.required_graph_connected,
            "Physically consistent RGB ring was refused; optional nonoverlap cannot be treated as a failed "
            "image match");
    require(opposite_eligible == 0 && result.eligible_behind_camera == 0,
            "Antipodal camera patches entered image matching");
    require(result.native.observations.size() == 28 * 2 * 24 * 18, "Circle audit dropped planned queries");
}
NativeImageGeometryAudit audited(const Fixture &f, std::span<const RotationCamera> cameras,
                                 std::span<const Homography> poses, std::span<const NativeGeometryPair> pairs,
                                 const std::function<void(std::size_t, std::size_t)> &progress = {}) {
    return audit_native_image_geometry(f.images, poses, pairs, rotation_camera_native_config(), progress, {},
                                       {}, f.poses, cameras);
}
template <class F> void rejects(F call) {
    bool failed = false;
    try {
        call();
    } catch (const std::exception &) {
        failed = true;
    }
    require(failed, "Invalid/stale camera-domain context was accepted");
}
void required() {
    auto f = fixture();
    for (auto &p : f.pairs)
        if (p.first == 0 && p.second == 4)
            p.required = true;
    const auto a = audited(f, f.cameras, f.poses, f.pairs);
    require(a.processing_completed && !a.image_alignment_supported && a.required_graph_connected,
            "An impossible mandatory camera link was waived, or genuine ring connectivity was lost");
    const auto p = std::find_if(a.pairs.begin(), a.pairs.end(),
                                [](const auto &p) { return p.first == 0 && p.second == 4; });
    require(p != a.pairs.end() && p->required && !p->supported && p->eligible == 0 && p->matched == 0,
            "Required antipodal link gained a fabricated image comparison");
}
void binding() {
    const auto f = fixture();
    auto cameras = f.cameras;
    cameras[1] = increment_rotation_camera(cameras[1], {.01, 0, 0}, 0);
    rejects([&] { (void)audited(f, cameras, f.poses, f.pairs); });
    auto poses = f.poses;
    poses[1][2] += .125;
    rejects([&] { (void)audited(f, f.cameras, poses, f.pairs); });
    cameras = f.cameras;
    rejects([&] {
        (void)audited(f, cameras, f.poses, f.pairs, [&](auto done, auto) {
            if (done == 1)
                cameras[1] = increment_rotation_camera(cameras[1], {.01, 0, 0}, 0);
        });
    });
    const Homography chart{1, .02, 50, .01, 1, -37, .0003, -.0002, 1};
    poses.clear();
    for (std::size_t i = 0; i < f.poses.size(); ++i) {
        auto h = *multiply_homographies(chart, f.poses[i]);
        for (auto &v : h)
            v *= i % 2 ? -1e50 : 1e-50;
        poses.push_back(h);
    }
    require(rotation_camera_pose_context_matches(f.cameras, poses),
            "Valid common chart and homogeneous gauges changed camera binding");
    const auto a = audited(f, f.cameras, poses, f.pairs);
    require(a.source_cameras == f.cameras, "Native audit did not own the actual source camera snapshots");
}
void statistics() {
    const auto f = fixture();
    const auto physical = audited(f, f.cameras, f.poses, f.pairs), plane = audited(f, {}, f.poses, f.pairs);
    require(physical.observations.size() == plane.observations.size(),
            "Physical domain erased planned source queries");
    std::size_t old_behind = 0;
    for (std::size_t i = 0; i < physical.observations.size(); ++i) {
        const auto &a = physical.observations[i], &b = plane.observations[i];
        require(a.source_point.x == b.source_point.x && a.source_point.y == b.source_point.y &&
                    a.source_stddev == b.source_stddev && a.corner_fraction == b.corner_fraction,
                "Camera visibility changed source-only query selection or frozen statistics");
        const auto visible = [&](const auto &o) {
            const auto ray = f.cameras[o.source].original_direction(o.source_point);
            return ray && f.cameras[o.target].original_coordinate(*ray).has_value();
        };
        if (a.eligible)
            require(visible(a), "An acquired camera patch centre is physically invisible");
        old_behind += b.eligible && !visible(b);
    }
    require(old_behind > 0, "Control did not expose the old homography-only visibility error");
    std::cout << "All source statistics unchanged; image-plane-only impossible eligible queries "
              << old_behind << '\n';
}
void guard() {
    const auto f = fixture();
    const auto before = audited(f, f.cameras, f.poses, f.pairs);
    std::vector<Homography> poses;
    const Homography chart{1, .02, 50, .01, 1, -37, .0003, -.0002, 1};
    for (const auto &h : f.poses)
        poses.push_back(*multiply_homographies(chart, h));
    auto after = audited(f, f.cameras, poses, f.pairs);
    const auto result = assess_native_refinement(before, after);
    require(result.nonregressing && result.frozen_targets_nonregressing && !result.material_gain &&
                !result.points.empty(),
            "The frozen guard mistook a chart representation change for a physical camera update");
    for (const auto &p : result.points)
        require(p.error_before == p.error_after,
                "Frozen guard evaluated H proxies instead of the actual camera maps");
    after.source_cameras[1] = increment_rotation_camera(after.source_cameras[1], {.01, 0, 0}, 0);
    rejects([&] { (void)assess_native_refinement(before, after); });
}
void point_reference(const fs::path &output) {
    require(!output.empty() && !fs::exists(output), "Point-camera oracle needs a new explicit output");
    const auto f = fixture();
    NativeImageGeometryConfig config;
    const auto audit =
        audit_native_image_geometry(f.images, f.poses, f.pairs, config, {}, {}, {}, {}, f.cameras);
    write_native_image_geometry(output, f.images, f.poses, audit, config, false);
    fs::create_directories(output / "input");
    std::ofstream inputs(output / "inputs.csv");
    inputs << "frame,original_path,sha256\n";
    for (std::size_t i = 0; i < f.images.size(); ++i) {
        const auto path = fs::absolute(output / "input" / ("F" + std::to_string(i) + ".png"));
        write_rgb_png(path, f.images[i]);
        inputs << i << ',' << quote(path.string()) << ',' << verification::file_sha256(path) << '\n';
    }
    finish(inputs);
    std::ofstream provenance(output / "control-provenance.json");
    provenance
        << "{\"analytic_world_radiance_control\":true,\"independently_captured_photographs\":false,\"known_"
           "control_poses_supplied\":true,\"sampling\":\"point\",\"query_placement\":\"grid_centres\","
           "\"independent_oracle_scope\":\"raw_rgb_patch_distances_projections_and_aggregate_gates\"}\n";
    finish(provenance);
    std::cout << "Point-camera audit for independent raw-RGB oracle " << output << std::endl;
}
void writer() {
    const auto f = fixture();
    const auto audit = audited(f, f.cameras, f.poses, f.pairs);
    const auto root = fs::temp_directory_path() /
                      ("panorama-camera-snapshot-" +
                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    write_native_image_geometry(root, f.images, f.poses, audit, rotation_camera_native_config(), false);
    const auto rows = csv(root / "source-cameras.csv", 17);
    require(rows.size() == 8, "Native writer omitted camera source snapshots");
    for (std::size_t i = 0; i < rows.size(); ++i) {
        require(index(rows[i][0]) == i && rows[i][1] == std::to_string(audit.original_fingerprints[i]),
                "Serialized camera source identity differs");
        for (unsigned j = 0; j < 9; ++j)
            require(number(rows[i][j + 8]) == f.cameras[i].camera_to_world()[j],
                    "Native writer changed actual camera orientation");
    }
    auto changed = audit;
    changed.source_cameras[0] = increment_rotation_camera(changed.source_cameras[0], {.01, 0, 0}, 0);
    rejects([&] {
        write_native_image_geometry(root / "stale-must-not-exist", f.images, f.poses, changed,
                                    rotation_camera_native_config(), false);
    });
    require(!fs::exists(root / "stale-must-not-exist"), "Rejected camera snapshot created an output");
    fs::remove_all(root);
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 2 || argc == 4, "Supply camera-domain test and optional --output NEW_DIRECTORY");
        const std::string_view name(argv[1]);
        const auto output = argc == 4 ? fs::weakly_canonical(argv[3]) : fs::path{};
        if (argc == 4)
            require(std::string_view(argv[2]) == "--output" && !fs::exists(output),
                    "Circle output must be new");
        if (name == "ring")
            ring(output);
        else if (name == "required")
            required();
        else if (name == "binding")
            binding();
        else if (name == "statistics")
            statistics();
        else if (name == "guard")
            guard();
        else if (name == "writer")
            writer();
        else if (name == "point_reference")
            point_reference(output);
        else
            throw std::invalid_argument("Unknown camera-domain test");
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
