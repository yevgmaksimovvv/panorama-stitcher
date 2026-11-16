#include "evidence_space.hpp"
#include "native_probe_io.hpp"
#include "pair_support.hpp"
#include "panorama/native_image_geometry_io.hpp"
#include "panorama/native_refinement_guard.hpp"
#include "panorama/series_direct_refinement.hpp"
#include "sha256.hpp"
#include <algorithm>
#include <iomanip>
#include <iostream>

namespace {
using namespace panorama;
using namespace verification::native_io;
std::size_t native_reference(std::span<const Homography> poses) {
    std::optional<std::size_t> found;
    for (std::size_t frame = 0; frame < poses.size(); ++frame) {
        const auto &h = poses[frame];
        if (!std::isfinite(h[8]) || h[8] == 0)
            continue;
        bool identity = true;
        for (std::size_t k = 0; k < 9; ++k)
            identity &= std::isfinite(h[k] / h[8]) && std::abs(h[k] / h[8] - identity_homography[k]) < 1e-12;
        if (identity) {
            require(!found, "Ambiguous frozen native chart; pass --reference FRAME explicitly");
            found = frame;
        }
    }
    require(bool(found), "No identity native chart anchor; pass --reference FRAME explicitly");
    return *found;
}
std::vector<Homography> original_chart(std::span<const Homography> poses, const SeriesRefinement &fit) {
    require(fit.reference < poses.size() && fit.proposed.size() == poses.size(),
            "Native fitting reference/pose count changed");
    if (!fit.improved_fit)
        return {poses.begin(), poses.end()};
    require(fit.proposed[fit.reference] == identity_homography, "Direct fit moved its fixed reference");
    std::vector<Homography> candidate;
    for (const auto &h : fit.proposed) {
        const auto transformed = multiply_homographies(poses[fit.reference], h);
        require(bool(transformed), "Cannot restore original native chart");
        candidate.push_back(*transformed);
    }
    candidate[fit.reference] = poses[fit.reference]; // exact fixed camera, not just homogeneous equality
    return candidate;
}
void self_test() {
    std::vector<Homography> poses(3, identity_homography);
    poses[0][2] = 8;
    poses[2][2] = -9;
    require(native_reference(poses) == 1, "Native refinement inferred the wrong chart anchor");
    SeriesRefinement fit;
    fit.reference = 1;
    fit.improved_fit = true;
    fit.proposed = poses;
    poses[1][2] = 13; // explicit nonidentity chart anchor also restores without changing it
    const auto restored = original_chart(poses, fit);
    require(restored[1] == poses[1] && project(restored[0], {10, 20})->x == 31,
            "Native proposal changed the frozen chart/reference pose");
    fit.improved_fit = false;
    require(original_chart(poses, fit) == poses, "Rejected fitting silently rebased native coordinates");
    bool rejected = false;
    try {
        (void)native_reference(std::vector<Homography>(2, identity_homography));
    } catch (const std::runtime_error &) {
        rejected = true;
    }
    require(rejected, "Ambiguous native reference was chosen silently");
    std::cout << "native refinement chart binding controls passed\n";
}
NativeRefinementGuard frozen_check(const fs::path &root, const NativeImageGeometryAudit &base,
                                   const NativeImageGeometryAudit &after) {
    const auto out = assess_native_refinement(base, after);
    std::ofstream rows(root / "frozen-validation.csv"), pairs(root / "frozen-pairs.csv");
    rows << std::setprecision(17)
         << "pair,reverse,cell,source,target,sx,sy,frozen_tx,frozen_ty,before_error,after_error\n";
    pairs << std::setprecision(17)
          << "pair,required,assessable,points,before_median,after_median,before_p95,after_p95,regressed\n";
    for (const auto &p : out.points) {
        const auto &o = base.observations[p.observation];
        rows << o.pair << ',' << o.reverse << ',' << o.cell << ',' << o.source << ',' << o.target << ','
             << o.source_point.x << ',' << o.source_point.y << ',' << o.matched.x << ',' << o.matched.y << ','
             << p.error_before << ',' << p.error_after << '\n';
    }
    for (const auto &p : out.pairs) {
        pairs << p.pair << ',' << base.pairs[p.pair].required << ',' << base.pairs[p.pair].assessable << ','
              << p.points << ',' << p.median_before << ',' << p.median_after << ',' << p.p95_before << ','
              << p.p95_after << ',' << p.regressed << '\n';
    }
    finish(rows);
    finish(pairs);
    return out;
}
} // namespace
int main(int argc, char **argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--self-test") {
            self_test();
            return 0;
        }
        require(argc >= 3 && argc <= 7, "Usage: panorama_probe_native_refinement FROZEN_NATIVE_AUDIT "
                                        "NEW_OUTPUT [--reference FRAME] "
                                        "[--matched-footprint|--gradient-field|--native-matches] [--pyramid]");
        SeriesDirectConfig config;
        bool native_matches = false;
        bool pyramid = false;
        std::optional<std::size_t> reference_argument;
        for (int argument = 3; argument < argc; ++argument) {
            const std::string_view option(argv[argument]);
            if (option == "--reference") {
                require(!reference_argument && argument + 1 < argc,
                        "Missing/duplicate native reference argument");
                reference_argument = index(argv[++argument]);
            } else if (option == "--pyramid") {
                require(!pyramid, "Duplicate direct pyramid option");
                pyramid = true;
            } else if (option == "--matched-footprint") {
                require(config.sampling == DirectSampling::point && !native_matches,
                        "Duplicate direct sampling argument");
                config.sampling = DirectSampling::matched_footprint;
            } else if (option == "--gradient-field") {
                require(config.sampling == DirectSampling::point && !native_matches,
                        "Duplicate direct sampling argument");
                config.sampling = DirectSampling::gradient_field;
            } else if (option == "--native-matches") {
                require(config.sampling == DirectSampling::point && !native_matches,
                        "Duplicate native matching argument");
                native_matches = true;
            } else
                require(false, "Unknown native refinement option");
        }
        const auto input = fs::canonical(argv[1]), root = fs::weakly_canonical(argv[2]);
        require(!fs::exists(root), "Native refinement output already exists");
        verification::require_evidence_space(root, 1ULL * 1024 * 1024 * 1024);
        // Only original identities, frozen poses and the PREDECLARED required
        // pair bit are used. Other pair CSV metrics never enter fitting.
        const auto inputs = csv(input / "inputs.csv", 3), models = csv(input / "poses.csv", 10),
                   pair_rows = csv(input / "pairs.csv", 17);
        require(inputs.size() >= 2 && inputs.size() <= 15 && models.size() == inputs.size(),
                "Native refinement source count differs");
        std::vector<RgbImage> images;
        std::vector<Homography> poses;
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            require(index(inputs[i][0]) == i && index(models[i][0]) == i &&
                        verification::file_sha256(inputs[i][1]) == inputs[i][2],
                    "Native refinement original/pose identity changed");
            const fs::path path(inputs[i][1]);
            images.push_back(path.extension() == ".ppm" ? verification::read_ppm(path)
                                                        : read_rgb8(path, 32'000'000));
            Homography h;
            for (std::size_t k = 0; k < 9; ++k)
                h[k] = number(models[i][k + 1]);
            poses.push_back(h);
        }
        std::vector<SeriesEdge> edges;
        std::vector<std::uint8_t> eligible;
        std::vector<NativeGeometryPair> pairs;
        for (const auto &p : pair_rows) {
            const auto first = index(p[1]), second = index(p[2]);
            require(first < second && second < images.size(), "Invalid native refinement protected pair");
            SeriesEdge edge;
            edge.source = first;
            edge.target = second;
            edge.mandatory_pair_gates_passed = index(p[3]);
            edges.push_back(edge);
            eligible.push_back(index(p[3]));
            pairs.push_back({first, second, bool(index(p[3]))});
        }
        config.maximum_image_pixels = 32'000'000;
        config.maximum_total_pixels = 256'000'000;
        // Fitting centres (17x13 cell midpoints) are not the 24x18 native
        // validation grid. Validation coordinates/results NEVER enter fitting.
        std::cout << "native direct fit " << images.size() << " originals / validation measurements not used"
                  << std::endl;
        const auto reference = reference_argument ? *reference_argument : native_reference(poses);
        require(reference < images.size(), "Native reference index outside input frame array");
        SeriesDirectRefinement fitting;
        std::optional<SeriesDirectPyramid> pyramid_fit;
        std::optional<NativeImageGeometryAudit> fitting_audit;
        require(!(pyramid && native_matches), "Direct pyramid cannot use point-matching fitting");
        if (native_matches) {
            NativeImageGeometryConfig matching_config;
            matching_config.columns = 17;
            matching_config.rows = 13;
            fitting_audit = audit_native_image_geometry(images, poses, pairs, matching_config);
            std::vector<SeriesFitMatch> matches;
            std::vector<std::size_t> counts(pairs.size());
            for (const auto &o : fitting_audit->observations)
                if (pairs[o.pair].required && o.match_valid)
                    ++counts[o.pair];
            for (const auto &o : fitting_audit->observations) {
                const bool selected = pairs[o.pair].required && o.match_valid;
                fitting.samples.push_back({o.pair, o.source, o.target, o.source_point, selected,
                                           o.best_distance, -1, o.source_stddev, -1, -1,
                                           selected ? "native_point_fitting" : o.status});
                if (selected)
                    matches.push_back({o.source,
                                       o.target,
                                       {o.source_point, o.matched},
                                       1 / std::sqrt(double(counts[o.pair]))});
            }
            std::vector<SeriesFrame> frames;
            for (const auto &im : images)
                frames.push_back({im.width, im.height});
            SeriesRefinementConfig matching_fit;
            matching_fit.maximum_image_pixels = config.maximum_image_pixels;
            matching_fit.maximum_total_pixels = config.maximum_total_pixels;
            fitting.fit = refine_series_projective(frames, matches, poses, reference, matching_fit);
        } else if (pyramid) {
            pyramid_fit = refine_series_direct_pyramid(images, edges, eligible, poses, reference, config);
            fitting = pyramid_fit->levels.back().refinement;
            fitting.fit.initial = pyramid_fit->initial;
            fitting.fit.proposed = pyramid_fit->proposed;
            fitting.fit.improved_fit = pyramid_fit->improved_fit;
            fitting.fit.status = pyramid_fit->improved_fit ? "coarse_to_fine_direct_proposal" : "no_coarse_to_fine_direct_improvement";
            fs::create_directories(root);
            std::ofstream levels(root / "pyramid-levels.csv");
            levels << std::setprecision(17) << "scale,matches,initial_level_cost,final_level_cost,accepted_steps,status\n";
            for (const auto &level : pyramid_fit->levels) {
                const auto &f = level.refinement.fit;
                levels << level.scale << ',' << f.matches << ',' << f.initial_cost << ',' << f.final_cost << ',' << f.accepted_steps << ',' << f.status << '\n';
                std::cout << "Direct pyramid scale " << level.scale << " frozen patches " << f.matches << " cost " << f.initial_cost << " -> " << f.final_cost << std::endl;
            }
            finish(levels);
        } else
            fitting = refine_series_direct(images, edges, eligible, poses, reference, config);
        std::cout << fitting.fit.status << " / cost " << fitting.fit.initial_cost << " -> "
                  << fitting.fit.final_cost << " / frozen patches " << fitting.fit.matches << std::endl;
        const auto candidate = original_chart(poses, fitting.fit);
        require(candidate.size() == images.size(), "Native refinement dropped an input frame");
        NativeImageGeometryConfig audit_config;
        if (pyramid) {
            audit_config.sampling = NativePatchSampling::common_footprint;
            audit_config.descriptor = NativePatchDescriptor::gaussian_grid;
            audit_config.query_placement = NativeQueryPlacement::source_harris;
        }
        const auto before = audit_native_image_geometry(images, poses, pairs, audit_config);
        const auto after = audit_native_image_geometry(images, candidate, pairs, audit_config, {}, {}, {},
            pyramid ? std::span<const Homography>(before.sampling_reference_poses) : std::span<const Homography>{});
        write_native_image_geometry(root / "before", images, poses, before, audit_config);
        write_native_image_geometry(root / "proposal", images, candidate, after, audit_config);
        if (fitting_audit)
            write_native_image_geometry(root / "fitting", images, poses, *fitting_audit,
                                        fitting_audit->configuration);
        const auto frozen = frozen_check(root, before, after);
        std::ofstream samples(root / "fitting-samples.csv"), steps(root / "fitting-steps.csv"),
            json(root / "result.json");
        samples << std::setprecision(17) << "edge,source,target,x,y,selected,before,after,decision\n";
        for (const auto &s : fitting.samples)
            samples << s.edge << ',' << s.source << ',' << s.target << ',' << s.centre.x << ',' << s.centre.y
                    << ',' << s.selected << ',' << s.distance_before << ',' << s.distance_after << ','
                    << s.decision << '\n';
        steps << std::setprecision(17) << "iteration,trial,damping,cost,increment,accepted\n";
        for (const auto &s : fitting.fit.steps)
            steps << s.iteration << ',' << s.damping_trial << ',' << s.damping << ',' << s.cost << ','
                  << s.increment << ',' << s.accepted << '\n';
        const bool admitted = fitting.fit.improved_fit && after.image_alignment_supported &&
                              frozen.nonregressing && frozen.material_gain;
        json << std::setprecision(17) << "{\"own_cpp_native_fit\":true,\"own_cpp_direct_native_fit\":"
             << (native_matches ? "false" : "true")
             << ",\"pyramid_fit\":" << (pyramid ? "true" : "false")
             << ",\"reported_costs_are_last_level_only\":" << (pyramid ? "true" : "false")
             << ",\"registration_uses_complete_original_images\":true,\"validation_pixels_disjoint\":false"
             << ",\"status\":\"" << fitting.fit.status
             << "\",\"fitting_cost_before\":" << fitting.fit.initial_cost
             << ",\"fitting_cost_after\":" << fitting.fit.final_cost
             << ",\"fitting_patches\":" << fitting.fit.matches
             << ",\"accepted_fit_steps\":" << fitting.fit.accepted_steps << ",\"fitting_sampling_mode\":\""
             << (native_matches                                         ? "native_matches"
                 : config.sampling == DirectSampling::point             ? "point"
                 : config.sampling == DirectSampling::matched_footprint ? "matched_footprint"
                                                                        : "gradient_field")
             << '\"' << ",\"target_support_samples_per_value\":"
             << (config.sampling == DirectSampling::matched_footprint ? 9 : 1)
             << ",\"fitting_gradient_noise\":0.005"
             << ",\"physical_psf_calibrated\":false,\"fit_converged\":"
             << (fitting.fit.converged ? "true" : "false")
             << ",\"rejected_patch_bounds_steps\":" << fitting.rejected_patch_bounds_steps
             << ",\"rejected_low_contrast_steps\":" << fitting.rejected_low_contrast_steps
             << ",\"rejected_footprint_steps\":" << fitting.rejected_footprint_steps
             << ",\"fixed_native_reference_frame\":" << reference
             << ",\"fixed_native_reference_pose_bit_exact\":true,\"original_native_chart_preserved\":true"
             << ",\"fitting_grid_columns\":17,\"fitting_grid_rows\":13,\"fitting_blur_sigma\":"
             << (native_matches ? 0 : 1)
             << ",\"validation_rgb_unblurred\":true,"
                "\"validation_used_for_fitting\":false,\"reference_geometry_loaded\":false,\"baseline_native_"
                "supported\":"
             << (before.image_alignment_supported ? "true" : "false")
             << ",\"proposal_native_supported\":" << (after.image_alignment_supported ? "true" : "false")
             << ",\"frozen_validation_points\":" << frozen.points.size()
             << ",\"lost_eligible_validation_points\":" << frozen.missing_eligible
             << ",\"lost_native_matches\":" << frozen.missing_matches
             << ",\"regressed_frozen_pairs\":" << frozen.regressed_pairs
             << ",\"frozen_guard_nonregressing\":" << (frozen.nonregressing ? "true" : "false")
             << ",\"frozen_guard_material_gain\":" << (frozen.material_gain ? "true" : "false")
             << ",\"geometry_proposal_admitted\":" << (admitted ? "true" : "false")
             << ",\"native_geometry_certified\":false,\"native_quality_certified\":false,\"final_panorama_"
                "written\":false,\"training_run\":false}\n";
        finish(samples);
        finish(steps);
        finish(json);
        for (const auto &directory : {root / "before", root / "proposal"}) {
            std::ofstream copies(directory / "inputs.csv");
            copies << "frame,original_path,sha256\n";
            for (const auto &s : inputs) {
                require(verification::file_sha256(s[1]) == s[2],
                        "Native refinement modified an original file");
                copies << s[0] << ',' << quote(s[1]) << ',' << s[2] << '\n';
            }
            finish(copies);
        }
        std::cout << "native proposal admitted " << admitted << " / lost eligible " << frozen.missing_eligible
                  << " / lost matches " << frozen.missing_matches << " / regressed pairs "
                  << frozen.regressed_pairs << std::endl;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
