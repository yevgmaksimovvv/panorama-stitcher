#include "colour_render_contract.hpp"
#include "image_feature_fixture.hpp"
#include "mesh_fixture.hpp"
#include "panorama/series_composition.hpp"
#include "panorama/series_composition_visualization.hpp"
#include "panorama/series_photometry_visualization.hpp"
#include "panorama/native_composition_evidence.hpp"
#include "panorama/native_image_geometry_io.hpp"
#include "reference_source_mesh.hpp"
#include <iomanip>
#include <iostream>
using namespace panorama;
using namespace verification::native_io;
int main(int argc, char **argv) {
    try {
        require(argc >= 5 && argc <= 7,
                "Usage: panorama_render_source_mesh FROZEN_RUN IMAGE_FEATURE_RUN "
                "MESH_RUN NEW_OUTPUT [IMMUTABLE_COLOUR_CONTRACT [MAX_HANDOFF_WORK_PIXELS]]");
        const auto frozen = fs::canonical(argv[1]), features = fs::canonical(argv[2]),
                   meshroot = fs::canonical(argv[3]), root = fs::weakly_canonical(argv[4]);
        require(!fs::exists(root), "Mesh RGB render output must be new");
        const auto data = verification::image_feature_fixture(features);
        require(csv(frozen / "inputs.csv", 3) == csv(meshroot / "training-inputs.csv", 3) &&
                    csv(frozen / "inputs.csv", 3) == csv(features / "training-inputs.csv", 3),
                "Mesh RGB source binding differs");
        std::ifstream state(frozen / "working/geometry.json");
        const std::string text((std::istreambuf_iterator<char>(state)), {});
        require(verification::json_root_flag(text, "geometry_supported") &&
                    verification::json_root_flag(text, "initial_graph_supported"),
                "Mesh RGB initial geometric graph was refused");
        const auto meshes = verification::source_mesh_fixture(meshroot);
        require(meshes.size() == data.images.size(), "Mesh RGB frame slots differ");
        SeriesPipelineResult geometry;
        geometry.geometry_supported = geometry.initial.graph.accepted = true;
        geometry.initial.graph.reference = data.reference;
        for (std::size_t f = 0; f < data.images.size(); ++f) {
            const auto &im = data.images[f];
            const auto working = read_rgb8(frozen / "working" / ("F" + std::to_string(f) + ".png"));
            require(im.width == working.width && im.height == working.height && im.pixels == working.pixels,
                    "Mesh RGB frozen reference must bind the same original pixel grid");
            geometry.initial.frames.push_back({im.width, im.height});
            geometry.diagnostic_poses.push_back(data.frames[f].pose);
        }
        const auto edges = csv(frozen / "working/edges.csv", 12);
        for (std::size_t e = 0; e < edges.size(); ++e) {
            const auto &r = edges[e];
            require(index(r[0]) == e && index(r[1]) < meshes.size() && index(r[2]) < meshes.size(),
                    "Frozen mesh edge index differs");
            SeriesEdge edge;
            edge.source = index(r[1]);
            edge.target = index(r[2]);
            edge.mandatory_pair_gates_passed = index(r[3]);
            geometry.initial.edges.push_back(edge);
            geometry.protected_edges.push_back(std::uint8_t(index(r[5])));
        }
        SeriesPhotometryConfig colour_config;
        std::cout << "Measuring ORIGINAL RGB through the actual whole-source meshes" << std::endl;
        const bool cached = argc >= 6;
        const auto colour =
            cached ? verification::colour_contract::read(fs::canonical(argv[5]),
                                                         csv(features / "training-inputs.csv", 3),
                                                         data.images, geometry.diagnostic_poses, {}, meshes)
                         .photo
                   : estimate_series_photometry(data.images, geometry, colour_config, {}, meshes);
        fs::create_directories(root);
        if (!cached) {
            write_series_photometry(root / "colour", data.images, geometry, colour, colour_config);
            if (colour.supported)
                verification::colour_contract::write(root / "colour-render-contract",
                                                     csv(features / "training-inputs.csv", 3), colour);
        }
        std::cout << "Mesh photometry " << colour.status << " supported " << colour.supported << " attempts "
                  << colour.attempts << std::endl;
        SeriesCompositionConfig config;
        config.projection = SeriesProjectionMode::planar;
        config.pixel_support = PixelSupport::complete_pixels;
        config.feather_radius = 0;
        config.subpixel_bridge_evidence = true;
        config.convex_handoff_repair = true;
        config.prove_coverage_gaps = true;
        config.review_forced_native_border_conflicts = true;
        if (argc == 7)
            config.maximum_convex_handoffs = index(argv[6]);
        const auto result = compose_series(data.images, geometry, colour, config, {}, meshes);
        {
            std::ofstream core(root / "atlas-core.csv");
            core << "ax,ay,aw,ah,bx,by,bw,bh,a_sources,b_sources";
            for (std::size_t f = 0; f < meshes.size(); ++f)
                core << ",allowed_to_" << f;
            core << '\n';
            for (const auto &e : result.atlas_constraint_core) {
                bool first = true;
                for (const auto &cell : {e.first_cell, e.second_cell})
                    for (auto v : cell) {
                        if (!first)
                            core << ',';
                        first = false;
                        core << v;
                    }
                core << ',' << e.first_sources << ',' << e.second_sources;
                for (std::size_t f = 0; f < meshes.size(); ++f)
                    core << ',' << e.allowed_target[f];
                core << '\n';
            }
            finish(core);
            std::ofstream origin(root / "canvas.csv");
            origin << "origin_x,origin_y,width,height\n"
                   << result.origin_x << ',' << result.origin_y << ',' << result.panorama.width << ','
                   << result.panorama.height << '\n';
            finish(origin);
        }
        const auto checked = verification::mesh_oracle::check(result, data.images, colour, meshes, true);
        const auto checked_gap_sources = verification::mesh_oracle::check_gaps(result, meshes);
        write_series_composition(root / "composition", result, meshes.size(), config);
        if (result.completed) {
            NativeImageGeometryConfig cell_config;
            cell_config.sampling = NativePatchSampling::common_footprint;
            cell_config.descriptor = NativePatchDescriptor::gaussian_grid;
            cell_config.query_placement = NativeQueryPlacement::source_harris;
            cell_config.maximum_inverse_iterations = 256;
            std::vector<NativeGeometryPair> cell_pairs;
            for (std::size_t e = 0; e < geometry.initial.edges.size(); ++e) {
                const auto &edge = geometry.initial.edges[e];
                cell_pairs.push_back({std::min(edge.source, edge.target), std::max(edge.source, edge.target), bool(geometry.protected_edges[e])});
            }
            const auto measured = audit_native_image_geometry(data.images, geometry.diagnostic_poses, cell_pairs,
                cell_config, {}, {}, meshes, geometry.diagnostic_poses);
            write_native_image_geometry(root / "native-landmark-audit", data.images, geometry.diagnostic_poses,
                                         measured, cell_config, false);
            const auto evidence = project_native_cell_evidence(data.images, result, measured);
            write_native_composition_evidence(root / "native-cell-evidence", result, evidence);
        }
        {
            std::ofstream trials(root / "joint-handoff-trials.csv");
            trials << std::setprecision(17)
                   << "pixels,existing,outer_rounds,links,iterations,changed,maximum_excess,outer_status,"
                      "status\n";
            for (const auto &t : result.joint_handoff_trials)
                trials << t.pixels << ',' << t.existing_pixels << ',' << t.outer_rounds << ',' << t.links
                       << ',' << t.iterations << ',' << t.changed_pixels << ',' << t.maximum_excess << ','
                       << t.outer_status << ',' << t.status << '\n';
            finish(trials);
        }
        if (!result.forced_native_border_conflicts.empty()) {
            std::ofstream joins(root / "forced-native-border-conflicts.csv");
            joins << std::setprecision(17)
                  << "first,second,first_source,second_source,ax,ay,bx,by,measured,excess,cross_jump\n";
            for (const auto &j : result.forced_native_border_conflicts)
                joins << j.first << ',' << j.second << ',' << j.first_source << ',' << j.second_source << ','
                      << j.first_original.x << ',' << j.first_original.y << ',' << j.second_original.x << ','
                      << j.second_original.y << ',' << j.measured << ',' << j.excess << ',' << j.cross_jump
                      << '\n';
            finish(joins);
        }
        if (!result.coverage_gaps.empty()) {
            std::ofstream gaps(root / "mesh-gap-proofs.csv");
            gaps << std::setprecision(17)
                 << "first,second,begin,end,source,normal_x,normal_y,support_upper,minimum_projection,"
                    "maximum_projection\n";
            for (const auto &g : result.coverage_gaps)
                for (std::size_t f = 0; f < g.proof.sources.size(); ++f) {
                    const auto &w = g.proof.sources[f];
                    const auto &p = *w.separating_plane;
                    gaps << g.first << ',' << g.second << ',' << g.proof.begin << ',' << g.proof.end << ','
                         << f << ',' << p.normal.x << ',' << p.normal.y << ',' << p.upper_bound << ','
                         << w.minimum_projection << ',' << w.maximum_projection << '\n';
                }
            finish(gaps);
        }
        if (result.completed) {
            write_rgb_png(root / "composition-review.png", result.panorama);
            write_rgb_png(root / "seams-review.png", result.seam_overlay);
            write_rgb_png(root / "source-map.png", result.source_map);
            if (!result.review_risk.empty()) {
                auto risk = result.coverage;
                for (std::size_t p = 0; p < result.review_risk.size(); ++p)
                    for (unsigned c = 0; c < 3; ++c)
                        risk.pixels[3 * p + c] = result.review_risk[p];
                write_rgb_png(root / "risk-bits.png", risk);
            }
            write_coverage_png(root / "composition-transparent-review.png", result.panorama, result.coverage);
        }
        std::ofstream meta(root / "verification.json");
        meta << std::setprecision(17)
             << "{\"whole_source_mesh_rgb_render\":true,\"colour_recomputed_on_actual_meshes\":"
             << (cached ? "false" : "true")
             << ",\"immutable_colour_contract_used\":" << (cached ? "true" : "false")
             << ",\"colour_geometry_context_checked\":true,\"colour_supported\":"
             << (colour.supported ? "true" : "false")
             << ",\"processing_completed\":" << (result.completed ? "true" : "false") << ",\"status\":\""
             << result.status << "\",\"seam_supported\":" << (result.seam_supported ? "true" : "false")
             << ",\"covered_pixels\":" << result.covered_pixels
             << ",\"review_atlas_optimized\":" << (result.review_atlas_optimized ? "true" : "false")
             << ",\"forced_native_border_conflicts\":" << result.forced_native_border_conflicts.size()
             << ",\"convex_handoff_pixels\":" << result.convex_handoffs.size()
             << ",\"maximum_convex_handoff_work_pixels\":" << config.maximum_convex_handoffs
             << ",\"conflicting_seam_edges\":" << result.conflicting_seam_edges
             << ",\"unknown_seam_edges\":" << result.unknown_seam_edges
             << ",\"atlas_core_nodes\":" << result.constraint_atlas_core_nodes
             << ",\"atlas_core_edges\":" << result.constraint_atlas_core_edges
             << ",\"proved_estimated_coverage_gaps\":" << result.coverage_gaps.size()
             << ",\"independent_gap_sources_checked\":" << checked_gap_sources
             << ",\"maximum_seam_excess\":" << result.maximum_seam_excess
             << ",\"independent_quadratic_inverse_coverage_queries\":" << checked.coverage_queries
             << ",\"independent_original_rgb_channels\":" << checked.channels
             << ",\"maximum_independent_float_error\":" << checked.maximum_float_error
             << ",\"maximum_independent_rgb8_error\":" << checked.maximum_code_error
             << ",\"quality_thresholds_changed\":false,\"evaluation_coordinates_consumed\":false,\"final_"
                "panorama\":false}\n";
        finish(meta);
        std::cout << "Mesh composition " << result.status << " covered " << result.covered_pixels
                  << " conflicts " << result.conflicting_seam_edges << " unknown "
                  << result.unknown_seam_edges << std::endl;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
