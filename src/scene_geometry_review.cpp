#include "panorama/scene_geometry_review.hpp"
#include "projective_local_decision.hpp"
#include <bit>
#include <cmath>
#include <concepts>
#include <stdexcept>
namespace panorama {
namespace {
// The refinement guard deliberately measures the original targets. It cannot
// bind the new matches, diagnostic colours or rejected queries to the review.
// Fingerprint values, never object padding, string addresses or container storage.
class LocalEvidence {
  public:
    void record(const auto &...values) { (add(values), ...); }
    std::uint64_t value() const { return hash_; }

  private:
    std::uint64_t hash_ = 14695981039346656037ULL;
    void byte(unsigned char c) {
        hash_ ^= c;
        hash_ *= 1099511628211ULL;
    }
    void add(std::integral auto value) {
        const auto n = std::uint64_t(value);
        for (unsigned i = 0; i < 8; ++i)
            byte(static_cast<unsigned char>(n >> (8 * i)));
    }
    void add(double v) { add(std::bit_cast<std::uint64_t>(v)); }
    void add(std::string_view text) {
        add(text.size());
        for (unsigned char c : text)
            byte(c);
    }
    void add(Point2d p) { record(p.x, p.y); }
    template<class T, std::size_t N> void add(const std::array<T, N> &values) {
        for (const auto &v : values)
            add(v);
    }
    template<class T> void add(const std::vector<T> &values) {
        add(values.size());
        for (const auto &v : values)
            add(v);
    }
    template<class T> void add(const std::optional<T> &v) {
        add(v.has_value());
        if (v)
            add(*v);
    }
    void add(const NativeTranslationDomain &d) {
        record(d.left, d.right, d.top, d.bottom, d.acquisition_sides);
    }
    void add(const NativeGeometryObservation &o) {
        record(o.pair, o.cell, o.source, o.target, o.reverse, o.eligible, o.match_valid,
               o.source_point, o.predicted, o.matched, o.returned, o.source_stddev, o.corner_fraction,
               o.predicted_distance, o.best_distance, o.second_distance, o.backward_distance, o.roundtrip,
               o.forward_drift, o.backward_drift, o.symmetric_drift, o.status,
               o.forward_search_domain, o.backward_search_domain);
    }
    void add(const NativeGeometryPairAudit &p) {
        record(p.assessable, p.supported, p.required, p.first, p.second, p.planned, p.eligible, p.matched,
               p.drift_exceeded, p.eligible_direction, p.matched_direction, p.largest_failure_cluster,
               p.unproved_mappings, p.unproved_sampling, p.match_fraction, p.median_drift, p.p95_drift,
               p.hull_fraction, p.reasons);
    }
    void add(const NativeImageGeometryAudit &a) {
        // Source models are separately compared with the replayed lenses and meshes.
        record(a.processing_completed, a.image_alignment_supported, a.required_graph_connected,
               a.columns, a.rows, a.original_pixels, a.original_sizes, a.original_fingerprints,
               a.original_poses, a.sampling_reference_poses, a.pairs, a.observations, a.reasons);
    }
    void add(const NativeWindowMeanMeasurement &m) { record(m.primary_row, m.observation); }
    void add(const NativeWindowMeanSupplement &s) {
        record(s.image_alignment_supported, s.attempts, s.combined_pairs);
    }
    void add(const ProjectiveLocalFeatureAttempt &a) {
        record(a.coarse, a.measured, a.used, a.pair, a.row, a.source, a.target, a.original.left,
               a.original.right, a.measurement, a.status);
    }
    void add(const LocalDeformation &d) { record(d.radius, d.centres, d.coefficients); }
};
} // namespace

std::uint64_t detail::local_evidence_fingerprint(const SceneGeometryReview &r) {
    LocalEvidence evidence;
    evidence.record(r.status, r.image_supported, r.local_adopted, r.native, r.global_native, r.local_native,
                    r.supplemental, r.local_supplemental);
    if (r.local_refinement) {
        const auto &local = *r.local_refinement;
        evidence.record(r.local_features.value().attempts, local.reference,
                        local.local.initial_objective, local.local.proposed);
    }
    return evidence.value();
}

bool detail::local_fitting_in_budget(std::size_t coarse, std::span<const PlanarMotionPairDiscovery> motions) {
    for (const auto &pair : motions)
        coarse += pair.raw_matches.size();
    return coarse <= 4096;
}

std::string_view detail::projective_review_status(const SceneGeometryReview &review, bool in_budget) {
    if (review.local_adopted)
        return "supported_local_native_landmarks_not_spherical";
    if (review.image_supported)
        return review.native.image_alignment_supported ? "supported_planar_native_landmarks_not_spherical"
                                                       : "supported_planar_supplemental_landmarks_not_spherical";
    return in_budget ? "refused_planar_and_local_native_rgb" : "refused_planar_native_rgb_local_cohort_budget";
}

SceneGeometryReview review_scene_geometry(std::span<const RgbImage> images,
                                          std::span<const std::vector<Homography>> seeds,
                                          std::span<const Homography> sampling,
                                          std::span<const NativeGeometryPair> pairs,
                                          std::span<const SeriesFitMatch> matches, std::size_t reference,
                                          const std::function<void(std::size_t, std::size_t)> &progress,
                                          std::span<const SeriesEdge> raw_matching_edges) {
    if (images.size() < 2 || images.size() > 15 || reference >= images.size() ||
        sampling.size() != images.size() || seeds.empty() || seeds.size() > 32 || pairs.empty() ||
        raw_matching_edges.size() > images.size() * (images.size() - 1) / 2)
        throw std::invalid_argument("Invalid scene review context");
    std::vector<SeriesFrame> frames;
    for (const auto &image : images) {
        if (image.pixels.size() != 3 * checked_area(image.width, image.height))
            throw std::invalid_argument("Scene original RGB dimensions differ");
        frames.push_back({image.width, image.height});
    }
    for (const auto &seed : seeds)
        if (seed.size() != images.size())
            throw std::invalid_argument("Scene seed lost an original frame");
    std::array<bool,225> raw_seen{};
    for (const auto &edge : raw_matching_edges) {
        if (edge.source >= edge.target || edge.target >= images.size() ||
            raw_seen[edge.source*15+edge.target] || edge.claims.size()>1000)
            throw std::invalid_argument("Scene motion raw pair identity/budget differs");
        raw_seen[edge.source*15+edge.target]=true;
        for (const auto &claim : edge.claims)
            for (const auto &[p,f] : {std::pair{claim.points.left,edge.source},std::pair{claim.points.right,edge.target}})
                if (!std::isfinite(p.x)||!std::isfinite(p.y)||p.x<0||p.y<0||
                    p.x>images[f].width-1||p.y>images[f].height-1)
                    throw std::invalid_argument("Scene raw fitting observation lies outside its original source");
    }
    SceneGeometryReview out;
    out.selection = select_scene_geometry(frames, matches, reference);
    if (!out.selection.available) {
        out.completed = true;
        out.status = out.selection.status;
        return out;
    }
    const auto family = *out.selection.selected;
    if (family == SceneGeometryFamily::rotation_pinhole || family == SceneGeometryFamily::rotation_division) {
        auto config = out.selection.camera_validation.bundle_configuration;
        config.refine_division_lenses = family == SceneGeometryFamily::rotation_division;
        out.rotation = review_rotation_camera_hypotheses(images, seeds, sampling, pairs, matches, reference,
                                                         progress, config);
        out.completed = out.rotation->completed;
        out.image_supported = out.rotation->image_supported;
        out.status = out.rotation->status;
        return out;
    }
    auto config = out.selection.projective_configuration;
    config.refine_division_lenses = family == SceneGeometryFamily::projective_division;
    for (const auto &seed : seeds) {
        std::vector<ProjectiveLensSource> sources;
        try {
            for (std::size_t f = 0; f < frames.size(); ++f)
                sources.emplace_back(frames[f], seed[f]);
        } catch (const std::invalid_argument &) {
            continue;
        }
        auto fit = refine_projective_lens_sources(sources, matches, reference, config);
        if (!fit.converged || fit.source_domain_limited || fit.numerically_stalled ||
            fit.numerical_rank != fit.parameters)
            continue;
        if (!out.projective || fit.final_cost < out.projective->final_cost)
            out.projective = std::move(fit);
    }
    if (!out.projective) {
        out.completed = true;
        out.status = "refused_final_projective_numeric_or_source_domain";
        return out;
    }
    std::vector<Homography> poses;
    for (const auto &s : out.projective->proposed)
        poses.push_back(s.homography());
    // Discover secondary motions BEFORE looking at the frozen native RGB
    // audit. The full pre-RANSAC matching pools are used; no audit point or
    // failed validation region can become a fitting mask/secondary-plane label.
    for (const auto &edge : raw_matching_edges) {
        PlanarMotionPairDiscovery proposal;
        proposal.source = edge.source;
        proposal.target = edge.target;
        for (const auto &claim : edge.claims)
            proposal.raw_matches.push_back(claim.points);
        PlanarMotionDiscoveryConfig policy;
        policy.source_division_coefficient = out.projective->proposed[edge.source].division_coefficient();
        policy.target_division_coefficient = out.projective->proposed[edge.target].division_coefficient();
        proposal.discovery = discover_planar_motions(proposal.raw_matches,images[edge.source].width,
            images[edge.source].height,images[edge.target].width,images[edge.target].height,policy);
        out.motion_proposals.push_back(std::move(proposal));
    }
    out.native = audit_native_image_geometry(images, poses, pairs, rotation_camera_native_config(), progress,
                                             {}, {}, sampling, {}, out.projective->proposed);
    out.completed = out.native.processing_completed;
    out.image_supported = out.native.image_alignment_supported && out.native.required_graph_connected;
    if (!out.image_supported) {
        out.supplemental = audit_native_window_mean_supplement(images, out.native);
        out.image_supported = out.supplemental->image_alignment_supported;
    }
    const bool in_budget = detail::local_fitting_in_budget(matches.size(), out.motion_proposals);
    if (!out.image_supported && in_budget) {
        out.local_features=collect_projective_local_features(images,out.projective->proposed,matches,
            out.motion_proposals,sampling);
        out.local_refinement=refine_projective_lens_local(out.projective->proposed,
            out.local_features->fitting,{},reference);
        if(out.local_refinement->mesh_proposal_available) {
            out.local_native=audit_native_image_geometry(images,poses,pairs,rotation_camera_native_config(),
                progress,{},out.local_refinement->meshes,sampling);
            if (!out.local_native->image_alignment_supported)
                out.local_supplemental = audit_native_window_mean_supplement(images, *out.local_native);
            const auto *global_proof = out.supplemental ? &*out.supplemental : nullptr;
            const auto *local_proof = out.local_supplemental ? &*out.local_supplemental : nullptr;
            if (detail::decide_projective_local_mesh(out.native, *out.local_native, global_proof, local_proof,
                                                     &out.local_guard.emplace())) {
                out.global_native=std::move(out.native);
                out.native=std::move(*out.local_native);
                out.local_native.reset();
                out.local_adopted=true;out.image_supported=true;
            }
        }
    }
    out.status = detail::projective_review_status(out, in_budget);
    out.local_evidence_fingerprint = detail::local_evidence_fingerprint(out);
    return out;
}
} // namespace panorama
