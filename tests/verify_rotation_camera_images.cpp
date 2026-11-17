#include "panorama/rotation_camera_io.hpp"
#include "reference_rotation_camera_rgba.hpp"
#include "rotation_photo_fixture.hpp"
#include <chrono>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numbers>
#include <stb_image.h>
using namespace panorama;
using namespace verification::native_io;
using namespace verification::camera_photo;
using namespace verification::camera_ray_oracle;
int main(int argc, char **argv) {
    try {
        if (argc == 4 && std::string_view(argv[1]) == "--refit-saved") {
            const auto input = fs::canonical(argv[2]), root = fs::weakly_canonical(argv[3]);
            require(!fs::exists(root), "Refitted camera output must be new");
            std::ifstream metadata(input / "geometry.json");
            const std::string state((std::istreambuf_iterator<char>(metadata)), {});
            require(verification::json_root_flag(state, "geometry_supported") &&
                        !verification::json_root_flag(state, "reference_matrices_loaded"),
                    "Refit needs an image-derived accepted initial working graph");
            const auto poses = csv(input / "diagnostic-poses.csv", 10), edges = csv(input / "edges.csv", 12),
                       observed = csv(input / "rotation-camera-review/bundle/fitting-matches.csv", 7);
            std::vector<RgbImage> images;
            std::vector<Homography> models;
            std::vector<NativeGeometryPair> pairs;
            std::vector<SeriesFitMatch> matches;
            std::size_t reference = poses.size();
            for (std::size_t f = 0; f < poses.size(); ++f) {
                require(index(poses[f][0]) == f, "Refit source order changed");
                images.push_back(read_rgb8(input / ("F" + std::to_string(f) + ".png")));
                Homography h{};
                for (unsigned c = 0; c < 9; ++c)
                    h[c] = number(poses[f][c + 1]);
                models.push_back(h);
                bool identity = h[8] != 0;
                for (unsigned c = 0; c < 9 && identity; ++c)
                    identity = std::abs(h[c] / h[8] - identity_homography[c]) < 1e-12;
                if (identity) {
                    require(reference == poses.size(), "Ambiguous refit reference");
                    reference = f;
                }
            }
            require(reference < poses.size(), "Missing refit reference");
            for (const auto &e : edges)
                pairs.push_back({index(e[1]), index(e[2]), bool(index(e[5]))});
            for (const auto &m : observed)
                matches.push_back({index(m[0]),
                                   index(m[1]),
                                   {{number(m[2]), number(m[3])}, {number(m[4]), number(m[5])}},
                                   number(m[6])});
            const auto result = review_rotation_camera_images(
                images, models, pairs, reference, {}, rotation_camera_native_config(),
                [](auto done, auto total) {
                    std::cout << "refit_native_rgb " << done << '/' << total << std::endl;
                },
                matches);
            write_rotation_camera_review(root, images, result);
            if (result.model.available) {
                const auto checked = independent_coverage(
                    sample_spherical_ray_coverage(selected_rotation_cameras(result), 1024, 512), images,
                    root);
                std::ofstream proof(root / "rgba-verification.json");
                proof << "{\"independent_source_direction_checks\":" << checked.directions
                      << ",\"all_rgba_pixels_checked\":" << checked.rgba_pixels
                      << ",\"maximum_rgb8_code_error\":" << checked.maximum_code_error
                      << ",\"different_rgb8_channels\":" << checked.different_rgb_channels
                      << ",\"alpha_and_source_slots_identical\":true,\"conditional_camera_model_only\":true,"
                         "\"registration_or_publication_upgrade\":false}\n";
                finish(proof);
            }
            std::ofstream provenance(root / "producer.csv");
            provenance << "source_run,poses_sha256,fitting_rows_sha256,edges_sha256,input_grid\n"
                       << quote(input.string()) << ','
                       << verification::file_sha256(input / "diagnostic-poses.csv") << ','
                       << verification::file_sha256(input /
                                                    "rotation-camera-review/bundle/fitting-matches.csv")
                       << ',' << verification::file_sha256(input / "edges.csv")
                       << ",unchanged_frozen_submitted_rgb\n";
            finish(provenance);
            std::cout << result.bundle_status << " / selected native support " << result.image_supported
                      << " / optimizer " << (result.bundle ? result.bundle->status : "none") << std::endl;
            return 0;
        }
        if (argc >= 4 && std::string_view(argv[1]) == "--verify-saved") {
            const auto root = fs::canonical(argv[2]);
            std::ifstream meta(root / "metrics.json");
            const std::string state((std::istreambuf_iterator<char>(meta)), {});
            require(verification::json_root_flag(state, "processing_completed") &&
                        verification::json_root_flag(state, "camera_hypothesis_available"),
                    "Saved camera review is incomplete");
            const auto table = camera_csv(root / "cameras.csv", 17);
            const auto &rows = table.rows;
            require(rows.size() == std::size_t(argc - 3), "Saved camera source slots differ");
            std::vector<RotationCamera> cameras;
            std::vector<RgbImage> images;
            for (std::size_t f = 0; f < rows.size(); ++f) {
                const auto &r = rows[f];
                images.push_back(read_rgb8(fs::canonical(argv[f + 3])));
                require(index(r[0]) == f && r[1] == std::to_string(rgb8_fingerprint(images.back())) &&
                            index(r[2]) == images.back().width && index(r[3]) == images.back().height,
                        "Saved camera RGB identity or sensor dimensions changed");
                Homography matrix{};
                for (unsigned k = 0; k < 9; ++k)
                    matrix[k] = number(r[8 + k]);
                cameras.emplace_back(PinholeIntrinsics{index(r[2]), index(r[3]), number(r[4]), number(r[5]),
                                                       number(r[6]), number(r[7])},
                                     matrix, table.division ? number(r[17]) : 0);
                if (table.division)
                    require(cameras.back().aperture_radius_squared() == number(r[18]),
                            "Saved division lens normalization changed");
            }
            require(!fs::exists(root / "rgba-verification.json"), "Saved camera RGBA proof already exists");
            const auto checked =
                independent_coverage(sample_spherical_ray_coverage(cameras, 1024, 512), images, root);
            std::ofstream proof(root / "rgba-verification.json");
            proof << "{\"independent_source_direction_checks\":" << checked.directions
                  << ",\"all_rgba_pixels_checked\":" << checked.rgba_pixels
                  << ",\"maximum_rgb8_code_error\":" << checked.maximum_code_error
                  << ",\"different_rgb8_channels\":" << checked.different_rgb_channels
                  << ",\"alpha_and_source_slots_identical\":true,\"conditional_camera_model_only\":true,"
                     "\"registration_or_publication_upgrade\":false}\n";
            finish(proof);
            std::cout << "Saved camera model: " << checked.rgba_pixels << " RGBA pixels, "
                      << checked.directions << " source directions, max RGB8 error "
                      << checked.maximum_code_error << std::endl;
            return 0;
        }
        const bool test_mode = argc >= 2 && std::string_view(argv[1]) == "--test-controlled";
        const bool known = test_mode || (argc >= 2 && std::string_view(argv[1]) == "--controlled");
        const bool mirror = known && argc == 5 && std::string_view(argv[4]) == "--mirror";
        require((known && (argc == 4 || mirror)) ||
                    (!known && argc == 6 && std::string_view(argv[1]) == "--captured"),
                "Usage: --controlled PHOTO NEW_OUTPUT [--mirror] | --captured FEATURES FROZEN_WORKING "
                "REFERENCE NEW_OUTPUT");
        auto root = fs::weakly_canonical(argv[known ? 3 : 5]);
        if (test_mode)
            root /= "run-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
        require(!fs::exists(root), "Camera verification output must be new");
        auto data = known ? controlled(fs::canonical(argv[2]), root, mirror)
                          : captured(fs::canonical(argv[2]), fs::canonical(argv[3]), index(argv[4]));
        const auto result = review_rotation_camera_images(
            data.images, data.poses, data.pairs, data.reference, {}, rotation_camera_native_config(),
            [](auto done, auto total) {
                std::cout << "camera_native_rgb " << done << '/' << total << std::endl;
            },
            data.fitting);
        fs::create_directories(root);
        write_rotation_camera_review(root / "review", data.images, result);
        std::size_t checked = 0;
        PixelCheck pixels;
        double rotation_error = 0, focal_error = 0;
        if (result.model.available) {
            pixels = independent_coverage(
                sample_spherical_ray_coverage(selected_rotation_cameras(result), 1024, 512), data.images,
                root / "review");
            checked = pixels.directions;
            if (known)
                for (std::size_t f = 0; f < data.images.size(); ++f) {
                    focal_error =
                        std::max(focal_error, std::abs(result.model.focal_pixels[f] - data.known_focals[f]));
                    for (unsigned c = 0; c < 9; ++c)
                        rotation_error =
                            std::max(rotation_error, std::abs(result.model.cameras[f].camera_to_world()[c] -
                                                              data.known_rotations[f][c]));
                }
        }
        std::size_t image_plane_eligible_behind = 0, image_plane_matched_behind = 0;
        if (mirror) {
            const auto blind =
                audit_native_image_geometry(data.images, result.model.camera_poses, data.pairs,
                                            rotation_camera_native_config(), {}, {}, {}, data.poses);
            for (const auto &o : blind.observations)
                if (o.eligible) {
                    const auto ray = result.model.cameras[o.source].original_direction(o.source_point);
                    const auto axis = result.model.cameras[o.target].optical_axis();
                    const bool behind = ray && (ray->x * axis.x + ray->y * axis.y + ray->z * axis.z) <= 0;
                    image_plane_eligible_behind += behind;
                    image_plane_matched_behind += behind && o.match_valid;
                }
            require(image_plane_matched_behind > 0 && result.eligible_behind_camera == 0 &&
                        result.matched_behind_camera == 0,
                    "Camera-domain matching did not prevent the image-plane antipodal false matches");
        }
        if (known) {
            require(result.model.available && result.model.rotation_compatible && rotation_error < 2e-7 &&
                        focal_error < 1e-4,
                    "Known camera/zoom control differs from recovered physical model");
            require(mirror ? (!result.image_supported && image_plane_matched_behind > 0)
                           : result.image_supported,
                    "Original RGB camera control failed, or antipodal mirrored correspondence was accepted");
            const auto rejects_stale = [&](const RotationCameraImageReview &stale,
                                           std::span<const RgbImage> images) {
                bool rejected = false;
                try {
                    write_rotation_camera_review(root / "stale-must-not-exist", images, stale);
                } catch (const std::invalid_argument &) {
                    rejected = true;
                }
                require(rejected && !fs::exists(root / "stale-must-not-exist"),
                        "Stale source/camera context was exported");
            };
            auto stale = result;
            stale.model.cameras[0] = RotationCamera(stale.model.cameras[0].intrinsics(), rotation(.4, 0, 0));
            rejects_stale(stale, data.images);
            stale = result;
            stale.native.sampling_reference_poses[0][2] += .1;
            rejects_stale(stale, data.images);
            stale = result;
            stale.visibility[0].physically_visible = !stale.visibility[0].physically_visible;
            rejects_stale(stale, data.images);
            auto changed = data.images;
            changed[0].pixels[0] ^= 1;
            rejects_stale(result, changed);
        }
        std::ofstream proof(root / "verification.json");
        proof << std::boolalpha << std::setprecision(17)
              << "{\"controlled_views_of_one_real_photo\":" << known
              << ",\"independently_captured_photographs\":" << !known << ",\"held_out_scene\":false"
              << ",\"mirrored_antipodal_negative_control\":" << mirror
              << ",\"image_plane_only_eligible_behind_camera\":" << image_plane_eligible_behind
              << ",\"image_plane_only_matched_behind_camera\":" << image_plane_matched_behind
              << ",\"camera_aware_eligible_behind_camera\":" << result.eligible_behind_camera
              << ",\"reference_evaluation_matrices_loaded\":false"
              << ",\"known_control_poses_supplied\":" << known
              << ",\"image_only_fitting_correspondences_supplied\":" << data.fitting.size()
              << ",\"direct_trigonometry_source_directions_checked\":" << checked
              << ",\"independent_rgba_pixels_checked\":" << pixels.rgba_pixels
              << ",\"maximum_reference_rgb8_code_error\":" << pixels.maximum_code_error
              << ",\"different_reference_rgb8_channels\":" << pixels.different_rgb_channels
              << ",\"rgba_reference_scope\":\"conditional_on_owned_camera_model\""
              << ",\"maximum_known_rotation_coefficient_error\":" << rotation_error
              << ",\"maximum_known_focal_pixel_error\":" << focal_error
              << ",\"native_image_supported\":" << result.image_supported
              << ",\"quality_thresholds_changed\":false,\"publication_permitted\":false}\n";
        finish(proof);
        proof.close();
        std::cout << result.status << " / focal " << result.model.focal.focal_ratio
                  << " / eligible invisible " << result.eligible_not_visible << " / matched invisible "
                  << result.matched_not_visible << " / checked directions " << checked << std::endl;
        if (test_mode)
            fs::remove_all(root);
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
