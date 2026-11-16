#pragma once
#include "colour_render_contract.hpp"
#include "image_feature_fixture.hpp"
#include "panorama/native_image_geometry_io.hpp"
#include "panorama/series_composition_visualization.hpp"
#include "panorama/series_photometry_visualization.hpp"
#include <iostream>

namespace verification {
struct ProjectiveReviewFixture {
    panorama::SeriesComposition baseline;
    panorama::SeriesPhotometry photometry;
};
// A conditional data review from a previously accepted IMAGE-ONLY working
// graph. The native audit is actually rerun and remains a publication gate.
// No evaluation homography or source-mesh UV is consumed here.
inline ProjectiveReviewFixture
projective_review_fixture(const ImageFeatureFixture &data, const std::filesystem::path &frozen,
                          const std::filesystem::path &features,
                          const std::optional<std::filesystem::path> &output = {}) {
    using namespace panorama;
    using namespace native_io;
    std::ifstream state(frozen / "geometry.json");
    require(bool(state), "Missing image-only working graph metadata");
    const std::string text((std::istreambuf_iterator<char>(state)), {});
    require(json_root_flag(text, "geometry_supported") && json_root_flag(text, "initial_graph_supported") &&
                !json_root_flag(text, "reference_matrices_loaded"),
            "Projective review needs an accepted working graph without evaluation matrices");
    SeriesPipelineResult geometry;
    geometry.geometry_supported = geometry.initial.graph.accepted = true;
    const auto poses = csv(frozen / "diagnostic-poses.csv", 10);
    const auto n = data.images.size();
    require(n >= 5 && n <= 15 && poses.size() == n, "Projective working source slots differ");
    std::size_t reference_count = 0;
    for (std::size_t f = 0; f < n; ++f) {
        const auto &im = data.images[f];
        const auto saved = read_rgb8(frozen / ("F" + std::to_string(f) + ".png"));
        require(index(poses[f][0]) == f && saved.width == im.width && saved.height == im.height &&
                    saved.pixels == im.pixels,
                "Projective working graph is not bound to these original decoded pixels");
        Homography h{};
        for (unsigned c = 0; c < 9; ++c)
            h[c] = number(poses[f][c + 1]);
        bool identity = h[8] != 0;
        for (unsigned c = 0; c < 9 && identity; ++c)
            identity = std::abs(h[c] / h[8] - identity_homography[c]) < 1e-12;
        if (identity) {
            geometry.initial.graph.reference = f;
            ++reference_count;
        }
        geometry.initial.frames.push_back({im.width, im.height});
        geometry.diagnostic_poses.push_back(h);
    }
    require(reference_count == 1, "Projective working chart needs a unique identity reference");
    const auto edges = csv(frozen / "edges.csv", 12);
    require(edges.size() == n * (n - 1) / 2, "Projective graph omitted a pair attempt");
    std::vector<NativeGeometryPair> pairs;
    std::vector<bool> seen(n * n);
    for (std::size_t e = 0; e < edges.size(); ++e) {
        const auto &r = edges[e];
        const auto a = index(r[1]), b = index(r[2]);
        require(index(r[0]) == e && a < b && b < n && !seen[a * n + b] && index(r[3]) <= 1 &&
                    index(r[5]) <= 1,
                "Projective graph changed original pair obligations");
        seen[a * n + b] = true;
        SeriesEdge edge;
        edge.source = a;
        edge.target = b;
        edge.mandatory_pair_gates_passed = bool(index(r[3]));
        geometry.initial.edges.push_back(edge);
        geometry.protected_edges.push_back(std::uint8_t(index(r[5])));
        pairs.push_back({a, b, bool(index(r[5]))});
    }
    NativeImageGeometryConfig native_config;
    native_config.sampling = NativePatchSampling::common_footprint;
    native_config.descriptor = NativePatchDescriptor::gaussian_grid;
    native_config.query_placement = NativeQueryPlacement::source_harris;
    native_config.maximum_inverse_iterations = 256;
    const auto audit = audit_native_image_geometry(
        data.images, geometry.diagnostic_poses, pairs, native_config,
        [](auto done, auto total) {
            std::cout << "actual_projective_native_audit " << done << '/' << total << std::endl;
        },
        {}, {}, geometry.diagnostic_poses);
    SeriesPhotometryConfig colour_config;
    std::cout << "Measuring colours through the SAME exact global homographies" << std::endl;
    ProjectiveReviewFixture out;
    out.photometry = estimate_series_photometry(data.images, geometry, colour_config);
    std::cout << "Actual colour status " << out.photometry.status << ", supported "
              << out.photometry.supported << ", attempts " << out.photometry.attempts << std::endl;
    SeriesCompositionConfig config;
    config.projection = SeriesProjectionMode::planar;
    config.pixel_support = PixelSupport::complete_pixels;
    config.feather_radius = 0;
    config.subpixel_bridge_evidence = true;
    config.convex_handoff_repair = true;
    config.prove_coverage_gaps = true;
    config.review_forced_native_border_conflicts = true;
    if (!out.photometry.supported)
        config.colour_policy = SeriesColourPolicy::original_colours_for_review;
    out.baseline = compose_series(data.images, geometry, out.photometry, config, {}, {}, &audit);
    std::cout << "Actual H baseline " << out.baseline.status << ", complete " << out.baseline.completed
              << ", native supported " << out.baseline.native_geometry_supported << std::endl;
    if (output) {
        require(!fs::exists(*output), "Projective point baseline output must be new");
        fs::create_directories(*output);
        write_series_photometry(*output / "colour", data.images, geometry, out.photometry, colour_config);
        if (out.photometry.supported)
            colour_contract::write(*output / "colour-render-contract",
                                   csv(features / "training-inputs.csv", 3), out.photometry);
        write_native_image_geometry(*output / "native-audit", data.images, geometry.diagnostic_poses, audit,
                                    native_config, false);
        write_series_composition(*output / "composition", out.baseline, n, config);
        std::ofstream canvas(*output / "canvas.csv"), manifest(*output / "producer.csv");
        canvas << "origin_x,origin_y,width,height\n"
               << out.baseline.origin_x << ',' << out.baseline.origin_y << ',' << out.baseline.panorama.width
               << ',' << out.baseline.panorama.height << '\n';
        manifest << "image_only_working_graph,image_features,working_graph_sha256,poses_sha256,edges_sha256\n"
                 << quote(frozen.string()) << ',' << quote(features.string()) << ','
                 << file_sha256(frozen / "geometry.json") << ','
                 << file_sha256(frozen / "diagnostic-poses.csv") << ',' << file_sha256(frozen / "edges.csv")
                 << '\n';
        finish(canvas);
        finish(manifest);
    }
    return out;
}
} // namespace verification
