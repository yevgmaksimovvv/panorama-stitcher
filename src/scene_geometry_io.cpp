#include "panorama/scene_geometry_io.hpp"
#include "projective_local_decision.hpp"
#include "planar_exposure_review.hpp"
#include "panorama/detail/match_groups.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include "panorama/native_cell_index.hpp"
#include "panorama/mesh_io.hpp"
#include "panorama/native_image_geometry_io.hpp"
#include "panorama/rotation_camera_io.hpp"
#include "panorama/rotation_camera_selection_io.hpp"
#include <algorithm>
#include <fstream>
#include <iomanip>
#include <stdexcept>
namespace panorama {
namespace {
void finish(std::ofstream &s) {
    s.flush();
    if (!s)
        throw std::runtime_error("Cannot save scene geometry evidence");
}
} // namespace
void write_scene_geometry_selection(const std::filesystem::path &output, const SceneGeometrySelection &s) {
    namespace fs = std::filesystem;
    if (fs::exists(output) || !s.completed)
        throw std::invalid_argument("Scene geometry output must be new and complete");
    const auto &base = s.camera_validation;
    const auto replay = select_scene_geometry(base.frames, base.matches, base.reference, base.configuration,
                                              base.camera_configuration, base.bundle_configuration,
                                              s.projective_configuration);
    if (scene_geometry_selection_fingerprint(replay) != scene_geometry_selection_fingerprint(s))
        throw std::invalid_argument("Scene geometry selection changed after validation");
    fs::create_directories(output);
    write_rotation_camera_selection(output / "camera-validation", base);
    std::ofstream meta(output / "metrics.json"), scores(output / "family-scores.csv"),
        folds(output / "folds.csv"), sources(output / "projective-fold-sources.csv"),
        config(output / "projective-configuration.csv");
    meta << std::boolalpha << std::setprecision(17)
         << "{\"schema\":\"scene_geometry_selection_v1\",\"status\":\"" << s.status
         << "\",\"available\":" << s.available << ",\"selected\":";
    if (s.selected)
        meta << '"' << scene_geometry_family_name(*s.selected) << '"';
    else
        meta << "null";
    meta << ",\"context_fingerprint\":\"" << scene_geometry_selection_fingerprint(s)
         << "\",\"common_track_folds\":true,\"training_only_seeds\":true,\"rgb_used_for_selection\":false,"
            "\"planar_map_is_360camera\":false,\"panorama_publication_permitted\":false}\n";
    finish(meta);
    scores << std::setprecision(17) << "family,qualified,parameters,mean_loss,standard_error,selected\n";
    folds << std::setprecision(17)
          << "family,fold,qualified,training,validation,tracks,rank,parameters,selected_start,training_cost,"
             "validation_loss,status\n";
    sources << std::setprecision(17)
            << "family,fold,frame,width,height,beta,h0,h1,h2,h3,h4,h5,h6,h7,h8,injective,numerator_lower,"
               "numerator_upper\n";
    for (const auto &m : s.candidates) {
        const auto name = scene_geometry_family_name(m.family);
        scores << name << ',' << m.qualified << ',' << m.parameters << ',' << m.mean_loss << ','
               << m.standard_error << ',' << (s.selected && *s.selected == m.family) << '\n';
        for (std::size_t j = 0; j < m.folds.size(); ++j) {
            const auto &f = m.folds[j];
            folds << name << ',' << j << ',' << f.qualified << ',' << f.training << ',' << f.validation << ','
                  << f.tracks << ',' << f.rank << ',' << f.parameters << ',' << f.selected_start << ','
                  << f.training_cost << ',' << f.validation_loss << ',' << f.status << '\n';
            for (std::size_t k = 0; k < f.sources.size(); ++k) {
                const auto &p = f.sources[k];
                sources << name << ',' << j << ',' << k << ',' << p.width() << ',' << p.height() << ','
                        << p.division_coefficient();
                for (auto v : p.homography())
                    sources << ',' << v;
                sources << ',' << p.certificate().injective << ',' << p.certificate().numerator_lower << ','
                        << p.certificate().numerator_upper << '\n';
            }
        }
    }
    finish(scores);
    finish(folds);
    finish(sources);
    const auto &c = s.projective_configuration;
    config << std::setprecision(17)
           << "maximum_iterations,maximum_damping_trials,maximum_matches,huber_pixels,initial_damping,"
              "maximum_pose_increment,maximum_division_increment,refine_division_lenses\n"
           << c.maximum_iterations << ',' << c.maximum_damping_trials << ',' << c.maximum_matches << ','
           << c.huber_pixels << ',' << c.initial_damping << ',' << c.maximum_pose_increment << ','
           << c.maximum_division_increment << ',' << c.refine_division_lenses << '\n';
    finish(config);
}
namespace {
void validate_primary_audit(const NativeImageGeometryAudit &audit, std::size_t frames) {
    if (frames < 2 || frames > 15 || audit.pairs.empty())
        throw std::invalid_argument("Incomplete planar image graph");
    detail::DisjointSets sets(frames);
    std::array<std::array<bool, 15>, 15> seen{};
    auto components = frames;
    bool pairs_supported = true;
    for (const auto &pair : audit.pairs) {
        if (pair.first >= pair.second || pair.second >= frames || seen[pair.first][pair.second])
            throw std::invalid_argument("Invalid or duplicate planar image pair");
        seen[pair.first][pair.second] = true;
        if (pair.required && sets.join(pair.first, pair.second))
            --components;
        pairs_supported &= pair.supported || (!pair.required && !pair.assessable);
    }
    const bool connected = components == 1;
    if (audit.required_graph_connected != connected)
        throw std::invalid_argument("Planar image connectivity differs from required pairs");
    if (audit.image_alignment_supported != (connected && pairs_supported))
        throw std::invalid_argument("Primary image support differs from audited pairs");
    if (audit.configuration != rotation_camera_native_config())
        throw std::invalid_argument("Planar image measurement policy changed");
}
bool same_guard(const NativeRefinementGuard &a, const NativeRefinementGuard &b) {
    return a.nonregressing == b.nonregressing && a.material_gain == b.material_gain &&
           a.frozen_targets_nonregressing == b.frozen_targets_nonregressing &&
           a.newly_exceeded_frozen_points == b.newly_exceeded_frozen_points &&
           a.missing_eligible == b.missing_eligible && a.missing_matches == b.missing_matches &&
           a.regressed_pairs == b.regressed_pairs &&
           std::ranges::equal(a.points, b.points, [](const NativeFrozenPoint &x, const NativeFrozenPoint &y) {
               return x.observation == y.observation && x.error_before == y.error_before &&
                      x.error_after == y.error_after;
           }) &&
           std::ranges::equal(a.pairs, b.pairs, [](const NativeFrozenPair &x, const NativeFrozenPair &y) {
               return x.pair == y.pair && x.points == y.points && x.regressed == y.regressed &&
                      x.median_before == y.median_before && x.median_after == y.median_after &&
                      x.p95_before == y.p95_before && x.p95_after == y.p95_after;
           });
}
bool same_pool(std::span<const SeriesFitMatch> a, std::span<const SeriesFitMatch> b) {
    if (a.size() != b.size())
        return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const auto &x = a[i], &y = b[i];
        if (x.source != y.source || x.target != y.target || x.weight != y.weight ||
            x.points.left.x != y.points.left.x || x.points.left.y != y.points.left.y ||
            x.points.right.x != y.points.right.x || x.points.right.y != y.points.right.y)
            return false;
    }
    return true;
}
void write_supplemental(const std::filesystem::path &folder, const NativeImageGeometryAudit &primary,
                        const NativeWindowMeanSupplement &proof) {
    std::filesystem::create_directory(folder);
    std::ofstream attempts(folder / "attempts.csv"), pairs(folder / "combined-pairs.csv"),
        stats(folder / "metrics.json");
    attempts << std::setprecision(17)
             << "primary_row,pair,cell,source,target,sx,sy,px,py,mx,my,rx,ry,eligible,match_valid,"
                "forward_distance,backward_distance,roundtrip,symmetric_drift,primary_status,secondary_status\n";
    std::size_t added = 0, added_over_limit = 0;
    for (const auto &entry : proof.attempts) {
        const auto &o = entry.observation;
        added += o.match_valid;
        added_over_limit += o.match_valid && o.symmetric_drift > primary.configuration.maximum_p95_drift;
        attempts << entry.primary_row << ',' << o.pair << ',' << o.cell << ',' << o.source << ',' << o.target
                 << ',' << o.source_point.x << ',' << o.source_point.y << ',' << o.predicted.x << ','
                 << o.predicted.y << ',' << o.matched.x << ',' << o.matched.y << ',' << o.returned.x
                 << ',' << o.returned.y << ',' << o.eligible << ',' << o.match_valid << ',' << o.best_distance
                 << ',' << o.backward_distance << ',' << o.roundtrip << ',' << o.symmetric_drift << ','
                 << primary.observations.at(entry.primary_row).status << ',' << o.status << '\n';
    }
    pairs << std::setprecision(17)
          << "pair,first,second,required,assessable,primary_supported,combined_supported,eligible,primary_matched,"
             "combined_matched,primary_cluster,combined_cluster,combined_median,combined_p95,combined_drift_exceeded,reasons\n";
    std::size_t required = 0, primary_supported = 0, combined_supported = 0;
    for (std::size_t i = 0; i < proof.combined_pairs.size(); ++i) {
        const auto &p = proof.combined_pairs[i];
        const auto &before = primary.pairs.at(i);
        if (p.required) {
            ++required;
            primary_supported += before.supported;
            combined_supported += p.supported;
        }
        pairs << i << ',' << p.first << ',' << p.second << ',' << p.required << ',' << p.assessable << ','
              << before.supported << ',' << p.supported << ',' << p.eligible << ',' << before.matched << ','
              << p.matched << ',' << before.largest_failure_cluster << ',' << p.largest_failure_cluster
              << ',' << p.median_drift << ',' << p.p95_drift << ',' << p.drift_exceeded << ',';
        for (std::size_t j = 0; j < p.reasons.size(); ++j)
            pairs << (j ? "|" : "") << p.reasons[j];
        pairs << '\n';
    }
    stats << std::boolalpha << "{\"descriptor\":\"colour_window_means_v1\",\"window_radius\":"
          << primary.configuration.colour_window_radius << ",\"primary_queries\":" << primary.observations.size()
          << ",\"rechecked_queries\":" << proof.attempts.size() << ",\"added_matches\":" << added
          << ",\"added_drift_exceeded\":" << added_over_limit << ",\"required_pairs\":" << required
          << ",\"primary_supported_required_pairs\":" << primary_supported
          << ",\"combined_supported_required_pairs\":" << combined_supported
          << ",\"combined_image_alignment_supported\":" << proof.image_alignment_supported
          << ",\"panorama_publication_permitted\":false}\n";
    finish(attempts);
    finish(pairs);
    finish(stats);
}

void planar_preview(const std::filesystem::path &output, std::span<const RgbImage> images,
                    std::span<const ProjectiveLensSource> sources, const NativeImageGeometryAudit &audit,
                    std::optional<std::size_t> exposure_reference = {}, bool supplemental_supported = false) {
    const NativeCellIndex evidence(audit);
    ProjectiveLensBounds bounds{INFINITY, INFINITY, -INFINITY, -INFINITY};
    if(!audit.source_meshes.empty()) {
        if(audit.source_meshes.size()!=sources.size())throw std::invalid_argument("Local preview source count differs");
        for(const auto&m:audit.source_meshes)for(auto p:m.vertices()) {
            bounds.left=std::min(bounds.left,p.x);bounds.top=std::min(bounds.top,p.y);
            bounds.right=std::max(bounds.right,p.x);bounds.bottom=std::max(bounds.bottom,p.y);
        }
    }else for (const auto &s : sources) {
        const auto b = s.reference_bounds();
        bounds.left = std::min(bounds.left, b.left);bounds.top = std::min(bounds.top, b.top);
        bounds.right = std::max(bounds.right, b.right);bounds.bottom = std::max(bounds.bottom, b.bottom);
    }
    const auto w = bounds.right - bounds.left, h = bounds.bottom - bounds.top;
    if (!(w > 0 && h > 0) || !std::isfinite(w) || !std::isfinite(h))
        throw std::runtime_error("Invalid full-source diagnostic bounds");
    const auto scale = std::min({1., 1024. / w, 768. / h});
    const auto nx = std::max<std::size_t>(1, std::size_t(std::ceil(w * scale))),
               ny = std::max<std::size_t>(1, std::size_t(std::ceil(h * scale)));
    RgbImage rgb{nx, ny, std::vector<std::uint8_t>(3 * nx * ny)};
    RgbImage risk = rgb;
    RgbImage ownership = rgb;
    std::array<std::size_t, 5> evidence_counts{};
    const std::array<std::array<std::uint8_t, 3>, 5> palette{
        {{220, 220, 220}, {40, 135, 245}, {25, 205, 75}, {245, 35, 35}, {220, 35, 200}}};
    std::size_t covered = 0, unproved = 0;
    for (std::size_t y = 0; y < ny; ++y)
        for (std::size_t x = 0; x < nx; ++x) {
            const Point2d p{bounds.left + (x + .5) / scale, bounds.top + (y + .5) / scale};
            std::size_t chosen = sources.size();
            Point2d native{};
            double best = INFINITY;
            std::array<std::optional<Point2d>, 15> positions;
            bool unresolved = false;
            for (std::size_t f = 0; f < sources.size(); ++f) {
                std::optional<Point2d> q;
                try {
                    q = audit.source_meshes.empty()?sources[f].reference_to_original(p):
                        source_mesh_original_coordinate(audit.source_meshes[f],p,audit.configuration.maximum_inverse_iterations);
                } catch (const std::runtime_error &) {
                    ++unproved;
                    unresolved = true;
                    continue;
                }
                if (!q)
                    continue;
                positions[f] = q;
                const auto centre = sources[f].centre();
                const auto score = std::pow((q->x - centre.x) / sources[f].width(), 2) +
                                   std::pow((q->y - centre.y) / sources[f].height(), 2);
                if (score < best) {
                    best = score;
                    chosen = f;
                    native = *q;
                }
            }
            if (chosen < images.size()) {
                ++covered;
                const auto &im = images[chosen];
                const auto px = std::size_t(
                               std::clamp(std::llround(native.x), 0LL, static_cast<long long>(im.width - 1))),
                           py = std::size_t(std::clamp(std::llround(native.y), 0LL,
                                                       static_cast<long long>(im.height - 1)));
                for (unsigned c = 0; c < 3; ++c)
                    rgb.pixels[3 * (y * nx + x) + c] = im.pixels[3 * (py * im.width + px) + c];
            } else {
                const auto v = (x / 12 + y / 12) % 2 ? 210 : 235;
                for (unsigned c = 0; c < 3; ++c)
                    rgb.pixels[3 * (y * nx + x) + c] = std::uint8_t(v);
            }
            const auto contributors = chosen < sources.size() ? std::uint16_t(1U << chosen) : std::uint16_t(0);
            // Unresolved numerical inverses are explicit unknowns, never absence.
            const auto kind = unresolved ? NativeCellEvidence::unobserved_or_ambiguous
                                         : evidence.classify(std::span(positions).first(sources.size()), contributors);
            const auto category = std::size_t(kind);
            ++evidence_counts[category];
            for (unsigned c = 0; c < 3; ++c) {
                const auto pixel = 3 * (y * nx + x) + c;
                risk.pixels[pixel] = std::uint8_t((2U * rgb.pixels[pixel] + palette[category][c]) / 3U);
                ownership.pixels[pixel] = chosen < sources.size() ? std::uint8_t(chosen + 1) : 0;
            }
        }
    write_rgb_png(output / "planar-diagnostic.png", rgb);
    write_rgb_png(output / "planar-landmark-evidence.png", risk);
    write_rgb_png(output / "planar-source-index.png", ownership);
    if (exposure_reference)
        detail::write_planar_exposure_review(output, images, audit, *exposure_reference, rgb, ownership);
    detail::raster::Canvas figure(1100, 900);
    figure.text(20, 20,audit.source_meshes.empty()?"EXACT PROJECTIVE LENS MAP / PLANAR DIAGNOSTIC":
        "CERTIFIED LOCAL SOURCE MESH / PLANAR DIAGNOSTIC",2);
    figure.text(20, 60,
                supplemental_supported ? "LANDMARKS SUPPORTED BY BOTH DESCRIPTORS / COLOUR AND SEAMS UNVERIFIED"
                : audit.image_alignment_supported ? "NATIVE LANDMARKS SUPPORTED / COLOUR AND SEAMS UNVERIFIED"
                          : "NATIVE RGB REFUSED / UNVERIFIED GEOMETRIC PROPOSAL",
                1);
    figure.fit(rgb, 20, 95, 1060, 720, true);
    figure.text(20, 840, "NEAREST SOURCE PIXELS / NO COLOUR FIT OR BLENDING / MISSING DATA CHECKERBOARD", 1);
    figure.text(20, 870, "DOWNSCALED PREVIEW ONLY / NOT A 360 CAMERA / NOT A FINAL PANORAMA", 1);
    figure.save(output / "planar-review.png");
    detail::raster::Canvas evidence_figure(1100, 900);
    evidence_figure.text(20, 20, "ORIGINAL-IMAGE LANDMARK EVIDENCE / ACTUAL SOURCE MAPS", 2);
    evidence_figure.text(20, 60, "GREEN PEER WITNESS / RED MEASURED DRIFT / MAGENTA NO RELIABLE WITNESS", 1);
    evidence_figure.fit(risk, 20, 95, 1060, 720, true);
    evidence_figure.text(20, 840, "BLUE SINGLE VIEW / ALL MEASURED CONTRADICTIONS RETAINED / NO THRESHOLD CHANGE", 1);
    evidence_figure.text(20, 870, "SOURCE CELL DIAGNOSTICS ONLY / NOT PIXEL CERTIFICATION OR OCCLUSION LABELS", 1);
    evidence_figure.save(output / "planar-landmark-review.png");
    std::ofstream grid(output / "preview-grid.csv");
    grid << std::setprecision(17) << "width,height,origin_x,origin_y,pixel_step\n" << nx << ',' << ny << ','
         << bounds.left << ',' << bounds.top << ',' << 1 / scale << '\n';
    finish(grid);
    std::ofstream state(output / "preview.json");
    state << std::setprecision(17)
          << "{\"projection\":\"planar\",\"sampling\":\"nearest_original_pixel\",\"origin_x\":" << bounds.left
          << ",\"origin_y\":" << bounds.top << ",\"scale\":" << scale << ",\"width\":" << nx
          << ",\"height\":" << ny << ",\"covered_centres\":" << covered
          << ",\"unproved_inverse_queries\":" << unproved
          << ",\"source_meshes_used\":" << (!audit.source_meshes.empty()?"true":"false")
          << ",\"landmark_cell_diagnostic_pixels\":[" << evidence_counts[0] << ',' << evidence_counts[1]
          << ',' << evidence_counts[2] << ',' << evidence_counts[3] << ',' << evidence_counts[4] << ']'
          << ",\"landmark_cells_are_pixel_certificates\":false,\"occlusion_or_object_labels_inferred\":false"
          << ",\"complete_source_area_certified\":false,\"seams_certified\":false,\"publication_permitted\":"
             "false}\n";
    finish(state);
}
} // namespace
void write_scene_geometry_review(const std::filesystem::path &output, std::span<const RgbImage> images,
                                 const SceneGeometryReview &r) {
    namespace fs = std::filesystem;
    const auto &s = r.selection;
    const auto &base = s.camera_validation;
    if (fs::exists(output) || !r.completed || !s.completed || base.frames.size() != images.size())
        throw std::invalid_argument("Incomplete/existing scene review output");
    for (std::size_t f = 0; f < images.size(); ++f)
        if (base.frames[f].width != images[f].width || base.frames[f].height != images[f].height)
            throw std::invalid_argument("Scene review RGB/frame context differs");
    const bool has_mesh = r.local_refinement && r.local_refinement->mesh_proposal_available;
    if (r.global_native.has_value() != r.local_adopted || (r.local_adopted && !has_mesh) ||
        r.local_native.has_value() != (has_mesh && !r.local_adopted) ||
        r.local_guard.has_value() != has_mesh || (!has_mesh && r.local_supplemental) ||
        r.local_features.has_value() != r.local_refinement.has_value() ||
        (r.local_refinement && !r.projective) ||
        r.local_evidence_fingerprint.has_value() != r.projective.has_value())
        throw std::invalid_argument("Local source evidence is incomplete or duplicated");
    std::optional<NativeWindowMeanSupplement> supplemental, local_supplemental;
    if (r.supplemental && !r.projective)
        throw std::invalid_argument("Supplemental image evidence lacks its projective model");
    if (r.projective) {
        const auto &global_native=r.global_native?*r.global_native:r.native;
        validate_primary_audit(global_native, images.size());
        if (has_mesh)
            validate_primary_audit(r.local_adopted ? r.native : *r.local_native, images.size());
        if (detail::local_evidence_fingerprint(r) != *r.local_evidence_fingerprint)
            throw std::invalid_argument("Planar scene measurements changed after review");
        if (!s.selected || unsigned(*s.selected) < 2 || r.rotation ||
            r.projective->proposed.size() != images.size() || r.projective->initial.size() != images.size() ||
            !same_pool(r.projective->matches, base.matches) || r.projective->reference != base.reference ||
            !global_native.source_cameras.empty() || !global_native.source_camera_fingerprints.empty() ||
            !global_native.source_meshes.empty() || !global_native.source_deformations.empty() ||
            global_native.source_projective_lenses.size() != images.size() ||
            !native_projective_lens_snapshot_matches(global_native) ||
            global_native.original_fingerprints.size() != images.size() ||
            global_native.original_poses.size() != images.size())
            throw std::invalid_argument("Scene planar fit changed selected family or matching pool");
        for (std::size_t f = 0; f < images.size(); ++f)
            if (rgb8_fingerprint(images[f]) != global_native.original_fingerprints[f] ||
                global_native.original_poses[f] != r.projective->proposed[f].homography())
                throw std::invalid_argument("Scene original RGB or measured source pose changed");
        auto expected = s.projective_configuration;
        expected.refine_division_lenses = *s.selected == SceneGeometryFamily::projective_division;
        if (r.projective->configuration != expected)
            throw std::invalid_argument("Scene planar optimizer configuration changed");
        const auto replay =
            refine_projective_lens_sources(r.projective->initial, r.projective->matches,
                                           r.projective->reference, r.projective->configuration);
        if (replay.status != r.projective->status || replay.final_cost != r.projective->final_cost ||
            replay.proposed.size() != r.projective->proposed.size())
            throw std::invalid_argument("Scene planar numeric proposal changed");
        for (std::size_t f = 0; f < replay.proposed.size(); ++f)
            if (projective_lens_fingerprint(replay.proposed[f]) !=
                    projective_lens_fingerprint(r.projective->proposed[f]) ||
                projective_lens_fingerprint(replay.proposed[f]) !=
                    global_native.source_projective_lens_fingerprints.at(f))
                throw std::invalid_argument("Scene planar source map changed after RGB");
        if (!global_native.image_alignment_supported) {
            supplemental = audit_native_window_mean_supplement(images, global_native);
            if (!r.supplemental || r.supplemental->image_alignment_supported != supplemental->image_alignment_supported)
                throw std::invalid_argument("Window mean evidence decision changed");
        } else if (r.supplemental) {
            throw std::invalid_argument("Unexpected window mean recheck after successful primary audit");
        }
        const bool in_budget = detail::local_fitting_in_budget(base.matches.size(), r.motion_proposals);
        const bool global_supported = global_native.image_alignment_supported ||
                                      (supplemental && supplemental->image_alignment_supported);
        if (r.local_refinement.has_value() != (!global_supported && in_budget) ||
            r.status != detail::projective_review_status(r, in_budget))
            throw std::invalid_argument("Scene planar review status or local attempt changed");
    }
    if (!r.motion_proposals.empty() && !r.projective)
        throw std::invalid_argument("Planar motion proposals have no selected projective lens context");
    std::array<bool,225> motion_pairs{};
    for (const auto &pair : r.motion_proposals) {
        if (pair.source >= pair.target || pair.target >= images.size() || motion_pairs[15*pair.source+pair.target])
            throw std::invalid_argument("Scene motion proposal source pair changed");
        motion_pairs[15*pair.source+pair.target] = true;
        PlanarMotionDiscoveryConfig expected;
        expected.source_division_coefficient = r.projective->proposed[pair.source].division_coefficient();
        expected.target_division_coefficient = r.projective->proposed[pair.target].division_coefficient();
        if (pair.discovery.configuration != expected ||
            discover_planar_motions(pair.raw_matches,images[pair.source].width,images[pair.source].height,
                images[pair.target].width,images[pair.target].height,expected) != pair.discovery)
            throw std::invalid_argument("Scene motion discovery changed after its image-derived fit");
    }
    NativeRefinementGuard replayed_guard;
    if(r.local_refinement) {
        if(!same_pool(r.local_features->original_coarse,base.matches))
            throw std::invalid_argument("Local refinement original fitting context changed");
        const auto &global_native=r.global_native?*r.global_native:r.native;
        const auto features=collect_projective_local_features(images,r.projective->proposed,base.matches,
            r.motion_proposals,global_native.sampling_reference_poses);
        if(!same_pool(features.fitting,r.local_features->fitting)||features.attempts.size()!=r.local_features->attempts.size()||
            features.original_fingerprints!=r.local_features->original_fingerprints)
            throw std::invalid_argument("Local original-RGB fitting measurements changed");
        const auto expected=refine_projective_lens_local(r.projective->proposed,features.fitting,{},base.reference);
        const auto &local=*r.local_refinement;
        const ProjectiveLocalConfig policy;
        if(local.configuration.grid_step!=policy.grid_step||local.configuration.maximum_frame_vertices!=policy.maximum_frame_vertices||
            local.configuration.alias_radius!=policy.alias_radius||
            local.configuration.optimizer.regularization!=policy.optimizer.regularization||
            local.configuration.optimizer.new_field_radius!=policy.optimizer.new_field_radius||
            local.configuration.optimizer.huber_native_threshold!=policy.optimizer.huber_native_threshold||
            local.configuration.optimizer.fitting_error!=policy.optimizer.fitting_error||
            local.configuration.optimizer.maximum_iterations!=policy.optimizer.maximum_iterations||
            local.configuration.optimizer.refine_global_poses||!local.configuration.optimizer.refine_local_fields)
            throw std::invalid_argument("Ordinary local refinement numerical policy changed");
        if(expected.status!=local.status||expected.mesh_proposal_available!=local.mesh_proposal_available||
            expected.local.final_objective!=local.local.final_objective||expected.meshes.size()!=local.meshes.size()||
            expected.mesh_steps!=local.mesh_steps||
            !same_pool(expected.fitting,local.fitting)||
            expected.local.maximum_correction_objective_resolution!=local.local.maximum_correction_objective_resolution||
            expected.local.corrected_fitting_points.size()!=local.local.corrected_fitting_points.size())
            throw std::invalid_argument("Local source model changed after image fitting");
        for(std::size_t i=0;i<expected.local.corrected_fitting_points.size();++i) {
            const auto &a=expected.local.corrected_fitting_points[i],&b=local.local.corrected_fitting_points[i];
            if(a.left.x!=b.left.x||a.left.y!=b.left.y||a.right.x!=b.right.x||a.right.y!=b.right.y)
                throw std::invalid_argument("Latent fitting point corrections changed");
        }
        for(std::size_t f=0;f<local.meshes.size();++f)
            if(!same_source_mesh(expected.meshes[f],local.meshes[f]))throw std::invalid_argument("Local source mesh changed");
        const auto *proposal=r.local_adopted?&r.native:r.local_native?&*r.local_native:nullptr;
        if(local.mesh_proposal_available) {
            // The replayed guard also checks the identity and required flag of every pair.
            if (!proposal || proposal->source_meshes.size() != local.meshes.size() ||
                proposal->required_graph_connected != global_native.required_graph_connected)
                throw std::invalid_argument("Local source adoption decision changed");
            if (!proposal->image_alignment_supported) {
                local_supplemental = audit_native_window_mean_supplement(images, *proposal);
                if (!r.local_supplemental || r.local_supplemental->image_alignment_supported != local_supplemental->image_alignment_supported)
                    throw std::invalid_argument("Local window mean evidence decision changed");
            } else if (r.local_supplemental) {
                throw std::invalid_argument("Unexpected local window mean evidence");
            }
            const bool adopt = detail::decide_projective_local_mesh(
                global_native, *proposal, supplemental ? &*supplemental : nullptr,
                local_supplemental ? &*local_supplemental : nullptr, &replayed_guard);
            if (r.local_adopted != adopt)
                throw std::invalid_argument("Local source adoption decision changed");
            if (!same_guard(*r.local_guard, replayed_guard))
                throw std::invalid_argument("Local refinement guard changed after review");
            for(std::size_t f=0;f<local.meshes.size();++f)
                if(!same_source_mesh(proposal->source_meshes[f],local.meshes[f]))
                    throw std::invalid_argument("Local RGB audit belongs to a different source mesh");
        }
    }
    if (r.projective) {
        const auto &selected_proof = r.local_adopted ? local_supplemental : supplemental;
        const bool supported = r.native.image_alignment_supported ||
                               (selected_proof && selected_proof->image_alignment_supported);
        if (r.image_supported != supported || (supported && !r.native.required_graph_connected))
            throw std::invalid_argument("Scene RGB decision changed");
    }
    write_scene_geometry_selection(output / "selection", s);
    if (r.rotation)
        write_rotation_camera_review(output / "rotation", images, *r.rotation);
    if (r.projective) {
        std::vector<Homography> poses;
        for (const auto &p : r.projective->proposed)
            poses.push_back(p.homography());
        write_native_image_geometry(output / "native-audit", images, poses, r.native, r.native.configuration,
                                    false);
        if(r.global_native)write_native_image_geometry(output/"global-native-audit",images,poses,*r.global_native,
            r.global_native->configuration,false);
        if (supplemental)
            write_supplemental(output / "window-mean-supplement", r.global_native ? *r.global_native : r.native, *supplemental);
        const auto &selected_proof = r.local_adopted ? local_supplemental : supplemental;
        planar_preview(output, images, r.projective->proposed, r.native, {},
                       selected_proof && selected_proof->image_alignment_supported);
    }
    if(r.local_refinement) {
        const auto folder=output/"local-refinement";fs::create_directories(folder);
        const auto&local=*r.local_refinement;const auto&features=*r.local_features;
        std::ofstream meta(folder/"metrics.json"),fitting(folder/"fitting.csv"),attempts(folder/"image-fitting-attempts.csv"),
            fields(folder/"fields.csv"),corrected(folder/"corrected-fitting-points.csv");
        meta<<std::boolalpha<<std::setprecision(17)<<"{\"status\":\""<<local.status<<"\",\"mesh_proposal_available\":"<<local.mesh_proposal_available
            <<",\"original_coarse_rows\":"<<features.original_coarse.size()<<",\"fitting_rows\":"<<local.fitting.size()
            <<",\"all_image_fitting_attempts\":"<<features.attempts.size()<<",\"initial_objective\":"<<local.local.initial_objective
            <<",\"final_objective\":"<<local.local.final_objective<<",\"fitting_error\":\"optimal_point_reprojection_v1\""
            <<",\"corrected_fitting_points\":"<<local.local.corrected_fitting_points.size()
            <<",\"maximum_correction_objective_resolution\":"<<local.local.maximum_correction_objective_resolution
            <<",\"adopted\":"<<r.local_adopted<<",\"rgb_thresholds_changed\":false,\"panorama_permitted\":false}\n";
        fitting<<std::setprecision(17)<<"source,target,sx,sy,tx,ty,weight\n";
        for(const auto&m:local.fitting)fitting<<m.source<<','<<m.target<<','<<m.points.left.x<<','<<m.points.left.y<<','<<m.points.right.x<<','<<m.points.right.y<<','<<m.weight<<'\n';
        corrected<<std::setprecision(17)<<"row,latent_sx,latent_sy,latent_tx,latent_ty,measurement_or_audit_target_replaced\n";
        for(std::size_t i=0;i<local.local.corrected_fitting_points.size();++i) {
            const auto &p=local.local.corrected_fitting_points[i];
            corrected<<i<<','<<p.left.x<<','<<p.left.y<<','<<p.right.x<<','<<p.right.y<<",0\n";
        }
        attempts<<std::setprecision(17)<<"coarse,pair,row,source,target,sx,sy,old_tx,old_ty,measured,used,matched_x,matched_y,roundtrip,best_distance,status\n";
        for(const auto&a:features.attempts)attempts<<a.coarse<<','<<a.pair<<','<<a.row<<','<<a.source<<','<<a.target<<','
            <<a.original.left.x<<','<<a.original.left.y<<','<<a.original.right.x<<','<<a.original.right.y<<','<<a.measured<<','<<a.used<<','
            <<a.measurement.matched.x<<','<<a.measurement.matched.y<<','<<a.measurement.roundtrip<<','<<a.measurement.best_distance<<','<<a.status<<'\n';
        fields<<std::setprecision(17)<<"frame,kernel,radius,cx,cy,dx,dy\n";
        for(std::size_t f=0;f<local.local.proposed.size();++f)if(local.local.proposed[f]) {
            const auto&d=*local.local.proposed[f];for(std::size_t k=0;k<d.centres.size();++k)
                fields<<f<<','<<k<<','<<d.radius<<','<<d.centres[k].x<<','<<d.centres[k].y<<','<<d.coefficients[k].x<<','<<d.coefficients[k].y<<'\n';
        }
        finish(meta);finish(fitting);finish(attempts);finish(fields);finish(corrected);
        if(local.mesh_proposal_available) {
            std::ofstream grids(folder / "mesh-grid.csv");
            grids << "frame,step_budget_pixels,columns,rows,vertices\n";
            for (std::size_t f = 0; f < local.meshes.size(); ++f) {
                const auto &mesh = local.meshes[f];
                grids << f << ',' << local.mesh_steps.at(f) << ',' << mesh.domain().columns << ','
                      << mesh.domain().rows << ',' << mesh.vertices().size() << '\n';
            }
            finish(grids);
            write_source_meshes(folder/"meshes",local.meshes);
            const auto &audit=r.local_adopted?r.native:*r.local_native;
            if(r.local_native)write_native_image_geometry(folder/"native-audit",images,audit.original_poses,audit,audit.configuration,false);
            if (local_supplemental)
                write_supplemental(folder/"window-mean-supplement", audit, *local_supplemental);
            planar_preview(folder, images, r.projective->proposed, audit, local.reference,
                           local_supplemental && local_supplemental->image_alignment_supported);
            const auto &guard = replayed_guard;
            std::ofstream decision(folder/"decision.json");decision<<std::boolalpha<<"{\"absolute_native_supported\":"
                <<(audit.image_alignment_supported || (local_supplemental && local_supplemental->image_alignment_supported))
                <<",\"primary_native_supported\":"<<audit.image_alignment_supported
                <<",\"nonregressing\":"<<guard.nonregressing<<",\"frozen_targets_nonregressing\":"<<guard.frozen_targets_nonregressing
                <<",\"material_gain\":"<<guard.material_gain<<",\"missing_eligible\":"<<guard.missing_eligible<<",\"missing_matches\":"<<guard.missing_matches
                <<",\"regressed_pairs\":"<<guard.regressed_pairs<<",\"adopted\":"<<r.local_adopted<<"}\n";finish(decision);
        }
    }
    if (!r.motion_proposals.empty()) {
        fs::create_directories(output/"motion-proposals");
        std::ofstream pairs(output/"motion-proposals/pairs.csv"),points(output/"motion-proposals/points.csv"),
            models(output/"motion-proposals/models.csv"),merges(output/"motion-proposals/merges.csv");
        pairs<<"pair,source,target,raw_points,hypotheses,clusters,all_member_refits,completed,budget_limited\n";
        points<<std::setprecision(17)<<"pair,row,sx,sy,tx,ty,cluster\n";
        models<<std::setprecision(17)<<"pair,cluster,members,max_error,p95_error,all_members_retained,h0,h1,h2,h3,h4,h5,h6,h7,h8\n";
        merges<<"pair,step,first,second,intersection,union_size\n";
        for(std::size_t p=0;p<r.motion_proposals.size();++p) {
            const auto &pair=r.motion_proposals[p];const auto &d=pair.discovery;
            std::size_t refits=0;std::vector<std::size_t> labels(pair.raw_matches.size(),pair.raw_matches.size());
            for(std::size_t c=0;c<d.clusters.size();++c) {
                const auto &cluster=d.clusters[c];refits+=cluster.refit_retains_all_members;
                for(auto row:cluster.members)labels[row]=c;
                models<<p<<','<<c<<','<<cluster.members.size()<<','<<cluster.maximum_error<<','<<cluster.p95_error<<','<<cluster.refit_retains_all_members;
                for(auto value:cluster.least_squares_model.value_or(Homography{}))models<<','<<value;
                models<<'\n';
            }
            for(std::size_t row=0;row<pair.raw_matches.size();++row) {
                const auto &q=pair.raw_matches[row];points<<p<<','<<row<<','<<q.left.x<<','<<q.left.y<<','<<q.right.x<<','<<q.right.y<<','<<labels[row]<<'\n';
            }
            for(std::size_t j=0;j<d.clustering.merges.size();++j) {
                const auto &m=d.clustering.merges[j];merges<<p<<','<<j<<','<<m.first<<','<<m.second<<','<<m.intersection<<','<<m.union_size<<'\n';
            }
            pairs<<p<<','<<pair.source<<','<<pair.target<<','<<pair.raw_matches.size()<<','<<d.hypotheses.size()<<','<<d.clusters.size()<<','<<refits<<','<<d.completed<<','<<d.budget_limited<<'\n';
        }
        finish(pairs);finish(points);finish(models);finish(merges);
    }
    std::ofstream meta(output / "metrics.json");
    meta << std::boolalpha << "{\"completed\":" << r.completed << ",\"status\":\"" << r.status
         << "\",\"native_image_supported\":" << r.image_supported << ",\"selected\":";
    if (s.selected)
        meta << '"' << scene_geometry_family_name(*s.selected) << '"';
    else
        meta << "null";
    meta << ",\"rotation_camera_representation\":" << bool(r.rotation)
         << ",\"planar_representation\":" << bool(r.projective)
         << ",\"motion_proposal_pairs\":" << r.motion_proposals.size()
         << ",\"motion_proposals_are_visibility_or_object_masks\":false"
         << ",\"local_refinement_attempted\":" << bool(r.local_refinement)
         << ",\"local_refinement_adopted\":" << r.local_adopted
         << ",\"selected_source_map\":\"" << (!r.native.source_meshes.empty()?"local_source_mesh":r.projective?"projective_lens":"rotation_camera") << '"'
         << ",\"continuous_spherical_coverage_certified\":false,\"colour_calibrated\":false,\"seams_"
            "certified\":false,\"publication_permitted\":false}\n";
    finish(meta);
}
} // namespace panorama
