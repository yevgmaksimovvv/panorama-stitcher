#include "panorama/codecs.hpp"
#include "panorama/inverse_mesh.hpp"
#include "panorama/local_projective_model.hpp"
#include "panorama/native_features.hpp"
#include "panorama/native_image_geometry.hpp"
#include "panorama/native_mesh_construction.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace panorama;
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
RgbImage crop(const RgbImage &image, std::size_t x0, std::size_t y0, std::size_t w, std::size_t h) {
    RgbImage out{w, h, std::vector<std::uint8_t>(3 * w * h)};
    for (std::size_t y = 0; y < h; ++y)
        for (std::size_t x = 0; x < w; ++x)
            std::copy_n(image.pixels.begin() + std::ptrdiff_t(3 * ((y0 + y) * image.width + x0 + x)), 3,
                        out.pixels.begin() + std::ptrdiff_t(3 * (y * w + x)));
    return out;
}
RgbImage half(const RgbImage &image) {
    RgbImage out{image.width / 2, image.height / 2,
                 std::vector<std::uint8_t>(3 * (image.width / 2) * (image.height / 2))};
    for (std::size_t y = 0; y < out.height; ++y)
        for (std::size_t x = 0; x < out.width; ++x)
            for (unsigned c = 0; c < 3; ++c) {
                unsigned sum = 0;
                for (unsigned dy = 0; dy < 2; ++dy)
                    for (unsigned dx = 0; dx < 2; ++dx)
                        sum += image.pixels[3 * ((2 * y + dy) * image.width + 2 * x + dx) + c];
                out.pixels[3 * (y * out.width + x) + c] = std::uint8_t((sum + 2) / 4);
            }
    return out;
}
int main(int argc, char **argv) {
    try {
        require(argc == 2 || (argc == 3 && std::string_view(argv[2]) == "common-gaussian"), "Expected real photograph [common-gaussian]");
        const auto photo = read_rgb8(argv[1]);
        require(photo.width >= 200 && photo.height >= 180,
                "Native feature control needs a sufficiently large real photograph");
        const auto w = (photo.width - 48) / 2 * 2, h = (photo.height - 24) / 2 * 2;
        const std::vector<RgbImage> originals{crop(photo, 0, 0, w, h), crop(photo, 40, 16, w, h)};
        const std::vector<RgbImage> working{half(originals[0]), half(originals[1])};
        const std::vector<Homography> seed{identity_homography, {1, 0, 21, 0, 1, 7.5, 0, 0, 1}};
        std::size_t callbacks = 0;
        NativeFeatureConfig feature_config;
        if (argc == 3) {
            feature_config.matching.sampling = NativePatchSampling::common_footprint;
            feature_config.matching.descriptor = NativePatchDescriptor::gaussian_grid;
            feature_config.matching.search_radius = feature_config.wider_search_radius = 8;
        }
        const auto collected =
            collect_native_features(originals, working, seed, 0, feature_config, [&](const NativeFeatureProgress &p) {
                require(p.completed == ++callbacks && p.total == 2,
                        "Native feature progress lost a directed pair");
            });
        std::cout << "Native collection observations " << collected.observations.size() << " attempts "
                  << collected.attempts.size() << " planned " << collected.planned_queries << '\n';
        // This is a sparse corner collector, not the fixed-grid native auditor.
        // Require projective estimation support; check EVERY accepted coordinate
        // against independent ground truth rather than inventing extra corners.
        require(collected.observations.size() >= GeometryConfig{}.minimum_inliers && callbacks == 2,
                "Real-photo native feature collection lacks overlap support");
        require(collected.planned_queries <= 4096 &&
                    collected.observations.size() <= collected.planned_queries &&
                    collected.attempts.size() <= 2 * collected.planned_queries,
                "Native feature collection exceeded its declared work budget");
        double maximum = 0;
        for (const auto &o : collected.observations) {
            const double dx = o.source == 0 ? -40 : 40, dy = o.source == 0 ? -16 : 16;
            maximum = std::max(maximum, std::hypot(o.target_point.x - o.source_point.x - dx,
                                                   o.target_point.y - o.source_point.y - dy));
            require(std::abs((o.source_point.x - .5) / 2 - std::round((o.source_point.x - .5) / 2)) < 1e-9,
                    "Working corner lost the half-pixel convention on its native lift");
        }
        std::cout << "Controlled overlapping crops of real photo: " << collected.observations.size()
                  << " image-only matches; independent known-transform maximum " << maximum << " native px\n";
        require(maximum < .25,
                "Image-derived feature correspondences failed independent original-pixel geometry");
        std::vector<CoupledDeformationFrame> frames;
        for (std::size_t f = 0; f < originals.size(); ++f)
            frames.push_back({originals[f].width, originals[f].height, collected.native_poses[f], {}});
        const LocalProjectiveModel model(frames, collected.observations, 0);
        const auto construction = build_native_source_meshes(model);
        require(construction.complete && construction.meshes.size() == 2,
                "Production source-mesh construction did not complete on real-photo crops");
        const auto &mesh = construction.meshes[1];
        require(mesh.certificate().injective,
                "Real-photo known-transform mesh failed its global certificate");
        double mesh_error = 0;
        for (unsigned y = 0; y <= 20; ++y)
            for (unsigned x = 0; x <= 20; ++x) {
                const Point2d p{-.5 + double(x) / 20 * w, -.5 + double(y) / 20 * h};
                const auto mapped = mesh.original_to_reference(p);
                require(mapped.has_value(), "Real-photo mesh lost complete source coverage");
                mesh_error = std::max(mesh_error, std::hypot(mapped->x - p.x - 40, mapped->y - p.y - 16));
                const auto back = mesh.reference_to_original(*mapped);
                require(back && std::hypot(back->x - p.x, back->y - p.y) < 1e-6,
                        "Real-photo source mesh lost its inverse at the original boundary");
            }
        require(mesh_error < .25,
                "Complete image-only feature/model/mesh path failed independent crop geometry");
        std::cout << "Real-photo complete registration and source mesh: 441 unseen geometry queries, maximum "
                  << mesh_error << " native px\n";
        NativeImageGeometryConfig audit_config;
        audit_config.sampling = NativePatchSampling::common_footprint;
        const std::vector<NativeGeometryPair> pairs{{0, 1, true}};
        const auto audit = audit_native_image_geometry(originals, collected.native_poses, pairs,
                                                       audit_config, {}, {}, construction.meshes);
        const auto &pair = audit.pairs.front();
        std::cout << "Real-photo feature/model/mesh/native audit: matched " << pair.matched << '/'
                  << pair.eligible << " p95 " << pair.p95_drift << " cluster "
                  << pair.largest_failure_cluster << " supported " << pair.supported << '\n';
        require(audit.processing_completed && audit.image_alignment_supported &&
                    audit.required_graph_connected && pair.supported,
                "Learned real-photo crop geometry did not pass the unchanged fixed native audit");
        auto bad = NativeFeatureConfig{};
        bad.maximum_observations = 0;
        bool refused = false;
        try {
            (void)collect_native_features(originals, working, seed, 0, bad);
        } catch (const std::invalid_argument &) {
            refused = true;
        }
        require(refused, "Invalid native feature work budget was accepted");
        const std::vector<RgbImage> blank(2,
                                          RgbImage{160, 120, std::vector<std::uint8_t>(3 * 160 * 120, 128)});
        const std::vector<Homography> poses(2, identity_homography);
        require(collect_native_features(blank, blank, poses, 0).observations.empty(),
                "Textureless frames manufactured image correspondences");
        bad = NativeFeatureConfig{};
        bad.matching.maximum_roundtrip = 1;
        refused = false;
        try {
            (void)collect_native_features(blank, blank, poses, 0, bad);
        } catch (const std::invalid_argument &) {
            refused = true;
        }
        require(refused, "A textureless input bypassed native matching configuration validation");
        bad = NativeFeatureConfig{};
        bad.matching.sampling = NativePatchSampling::common_footprint;
        bad.matching.descriptor = NativePatchDescriptor::gaussian_grid;
        refused = false;
        try { (void)collect_native_features(blank, blank, poses, 0, bad); }
        catch (const std::invalid_argument &) { refused = true; }
        require(refused, "Common-footprint features silently used an unsupported point-only wide-border rescue");
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
