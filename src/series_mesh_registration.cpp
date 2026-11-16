#include "panorama/series_mesh_registration.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace panorama {
namespace {
bool complete_global_domains(std::span<const RgbImage> images, std::span<const Homography> poses) {
    for (std::size_t f = 0; f < images.size(); ++f) {
        const auto &h = poses[f];
        double previous = 0;
        for (double y : {-.5, double(images[f].height) - .5})
            for (double x : {-.5, double(images[f].width) - .5}) {
                const auto p = project(h, {x, y});
                const auto z = h[6] * x + h[7] * y + h[8];
                if (!p || !std::isfinite(z) || z == 0 || (previous && previous * z <= 0)) return false;
                const auto xx = (h[0] - p->x * h[6]) / z, xy = (h[1] - p->x * h[7]) / z;
                const auto yx = (h[3] - p->y * h[6]) / z, yy = (h[4] - p->y * h[7]) / z;
                const auto determinant = xx * yy - xy * yx;
                if (!std::isfinite(determinant) || determinant <= 0) return false;
                previous = z;
            }
    }
    return true;
}
} // namespace
void validate_series_mesh_registration_config(const SeriesMeshRegistrationConfig &c) {
    validate_native_mesh_construction_config(c.mesh);
    validate_native_image_geometry_config(c.audit);
    validate_native_feature_config(c.features);
    if (c.audit.sampling != NativePatchSampling::common_footprint)
        throw std::invalid_argument("Series native registration requires a frozen-footprint audit independent of feature queries");
}
SeriesMeshRegistration register_series_source_meshes(
    std::span<const RgbImage> originals, const SeriesPipelineResult &initial,
    const SeriesMeshRegistrationConfig &c, const SeriesPipelineCallback &progress) {
    validate_series_mesh_registration_config(c);
    const auto n = originals.size();
    if (n < 5 || n > 15 || initial.initial.frames.size() != n ||
        initial.initial.edges.size() != n * (n - 1) / 2)
        throw std::invalid_argument("Series mesh registration requires matching 5..15-frame initialization");
    std::size_t total_pixels = 0;
    for (std::size_t f = 0; f < n; ++f) {
        const auto area = checked_area(originals[f].width, originals[f].height);
        if (initial.initial.frames[f].width != originals[f].width ||
            initial.initial.frames[f].height != originals[f].height ||
            originals[f].width < 2 || originals[f].height < 2 || area > 8'000'000 ||
            total_pixels + area > 32'000'000 || originals[f].pixels.size() != 3 * area)
            throw std::invalid_argument("Series mesh initialization differs from original RGB dimensions");
        total_pixels += area;
    }
    SeriesMeshRegistration out;
    if (!initial.initial.graph.accepted || initial.diagnostic_poses.size() != n ||
        initial.protected_edges.size() != initial.initial.edges.size()) {
        out.status = "refused_native_mesh_initial_graph";
        return out;
    }
    std::vector<NativeGeometryPair> pairs;
    std::vector<bool> seen(n * n);
    std::size_t required = 0;
    for (std::size_t e = 0; e < initial.initial.edges.size(); ++e) {
        const auto &edge = initial.initial.edges[e];
        if (edge.source >= n || edge.target >= n || edge.source == edge.target ||
            initial.protected_edges[e] > 1 || seen[edge.source * n + edge.target])
            throw std::invalid_argument("Series native mesh edge policy is malformed");
        seen[edge.source * n + edge.target] = seen[edge.target * n + edge.source] = true;
        pairs.push_back({std::min(edge.source, edge.target), std::max(edge.source, edge.target), initial.protected_edges[e] != 0});
        required += initial.protected_edges[e] != 0;
    }
    if (!required) {
        out.status = "refused_native_mesh_no_required_pairs";
        return out;
    }
    if (initial.initial.graph.reference >= n)
        throw std::invalid_argument("Native registration has an invalid reference slot");
    out.features.reference = initial.initial.graph.reference;
    out.baseline_audit = audit_native_image_geometry(originals, initial.diagnostic_poses, pairs, c.audit,
        [&](std::size_t done, std::size_t total) {
            if (progress) progress({"native_global_audit", "global_homographies", "measured", done, total});
        });
    out.audit = out.baseline_audit;
    out.completed = out.audit.processing_completed;
    out.geometry_supported = initial.geometry_supported && initial.rejection_reasons.empty() &&
        complete_global_domains(originals, initial.diagnostic_poses) &&
        out.audit.image_alignment_supported && out.audit.required_graph_connected;
    out.status = out.geometry_supported ? "supported_native_global_geometry" : "refused_native_global_geometry";
    // Exactly zero measured native drift needs no further fitting. Otherwise
    // refine the shared H bundle before considering any spatial deformation.
    if (out.geometry_supported && std::all_of(out.audit.pairs.begin(), out.audit.pairs.end(),
                                               [](const auto &pair) { return pair.p95_drift == 0; })) {
        return out;
    }
    out.features = collect_native_features(originals, originals, initial.diagnostic_poses,
        initial.initial.graph.reference, c.features, [&](const NativeFeatureProgress &p) {
            if (progress) progress({"native_features", "image_only", "measured", p.completed,
                                     p.total, p.source, p.target});
        });
    if (out.features.observations.size() < 8) {
        if (!out.geometry_supported) out.status = "refused_native_mesh_feature_support";
        return out;
    }
    // Model construction requires an eight-observation-connected graph. Keep a
    // normal lack of image evidence as a refusal, not an exception or fallback.
    std::vector<std::size_t> counts(n * n);
    for (const auto &o : out.features.observations) {
        ++counts[o.source * n + o.target]; ++counts[o.target * n + o.source];
    }
    std::vector<bool> connected(n);
    std::vector<std::size_t> queue{out.features.reference};
    connected[out.features.reference] = true;
    for (std::size_t i = 0; i < queue.size(); ++i)
        for (std::size_t f = 0; f < n; ++f)
            if (!connected[f] && counts[queue[i] * n + f] >= 8) {
                connected[f] = true; queue.push_back(f);
            }
    if (queue.size() != n) {
        if (!out.geometry_supported) out.status = "refused_native_mesh_feature_graph";
        return out;
    }
    std::vector<CoupledDeformationFrame> frames;
    for (std::size_t f = 0; f < n; ++f)
        frames.push_back({originals[f].width, originals[f].height, out.features.native_poses[f], {}});
    const LocalProjectiveModel model(frames, out.features.observations, out.features.reference, c.model);
    std::vector<Homography> global_poses;
    for (const auto &frame : model.frames()) global_poses.push_back(frame.pose);
    out.global_audit = audit_native_image_geometry(originals, global_poses, pairs, c.audit,
        [&](std::size_t done, std::size_t total) {
            if (progress) progress({"native_global_refinement", "robust_shared_projective_bundle", "measured", done, total});
        }, {}, {}, out.baseline_audit.sampling_reference_poses);
    out.global_guard = assess_native_refinement(out.baseline_audit, out.global_audit);
    const bool confirmed_global = initial.geometry_supported && initial.rejection_reasons.empty() &&
        out.global_audit.image_alignment_supported && out.global_audit.required_graph_connected &&
        complete_global_domains(originals, global_poses);
    // Re-observability near the image border can change after a valid pose
    // correction. No old geometric target may disappear from the guard. The
    // alternative path additionally requires EVERY absolute after gate, the
    // complete source domains and the per-target bound using the existing 2px
    // limit. It never certifies an unsupported after audit.
    const bool safe_global = out.global_guard->frozen_targets_nonregressing &&
        (out.global_guard->nonregressing || confirmed_global);
    const bool preserves_absolute_support = !out.audit.image_alignment_supported ||
        out.global_audit.image_alignment_supported;
    if (safe_global && preserves_absolute_support && out.global_guard->material_gain &&
        complete_global_domains(originals, global_poses)) {
        out.global_refinement_adopted = true;
        out.audit = out.global_audit;
        out.geometry_supported = initial.geometry_supported && initial.rejection_reasons.empty() &&
            out.audit.image_alignment_supported && out.audit.required_graph_connected;
        out.status = out.geometry_supported ? "supported_native_global_refinement" : "refused_native_global_refinement";
    }
    if (out.geometry_supported) return out;
    if (!c.propose_local_mesh) return out;
    out.construction = build_native_source_meshes(model, c.mesh, [&](const NativeMeshConstructionProgress &p) {
        if (progress) progress({p.phase, "full_local_projective_model", "measured", p.completed,
                                p.total, p.frame, out.features.reference});
    });
    if (!out.construction.complete) { out.status = out.construction.status; return out; }
    out.proposed_audit = audit_native_image_geometry(originals, global_poses, pairs, c.audit,
        [&](std::size_t done, std::size_t total) {
            if (progress) progress({"native_audit", "frozen_common_footprint", "measured", done, total});
        }, {}, out.construction.meshes, out.baseline_audit.sampling_reference_poses);
    out.mesh_guard_from_baseline = assess_native_refinement(out.baseline_audit, out.proposed_audit);
    out.mesh_guard = assess_native_refinement(out.audit, out.proposed_audit);
    out.uses_source_mesh = out.mesh_guard_from_baseline->nonregressing &&
                          out.mesh_guard_from_baseline->frozen_targets_nonregressing &&
                          out.mesh_guard_from_baseline->material_gain &&
                          out.mesh_guard->nonregressing && out.mesh_guard->frozen_targets_nonregressing &&
                          out.mesh_guard->material_gain;
    if (out.uses_source_mesh) out.audit = out.proposed_audit;
    out.geometry_supported = out.completed && out.audit.image_alignment_supported &&
                             out.audit.required_graph_connected &&
                             (out.uses_source_mesh || (initial.geometry_supported && initial.rejection_reasons.empty()));
    out.status = !out.uses_source_mesh ? "refused_native_mesh_regression_or_no_gain"
               : out.geometry_supported ? "supported_native_mesh_geometry"
                                        : "refused_native_mesh_image_agreement";
    return out;
}
} // namespace panorama
