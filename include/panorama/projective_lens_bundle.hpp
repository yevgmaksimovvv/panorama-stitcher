#pragma once
#include "panorama/projective_lens.hpp"
#include "panorama/series_refinement.hpp"
namespace panorama {
struct ProjectiveLensResidual {
    bool valid = false;
    std::array<double, 4> residual{};
    // source8,target8 left SL(3) increments in normalized REFERENCE chart;
    // source/target normalized division parameters in columns16/17.
    std::array<std::array<double, 18>, 4> jacobian{};
};
struct ProjectiveLensChart {
    SeriesFrame frame;
    Homography reference_pose = identity_homography;
};
ProjectiveLensResidual projective_lens_residual(const ProjectiveLensSource &source,
                                                const ProjectiveLensSource &target, const PointPair &points,
                                                const ProjectiveLensChart &reference);
ProjectiveLensSource increment_projective_lens_source(const ProjectiveLensSource &source,
                                                      const ProjectiveLensChart &reference,
                                                      const std::array<double, 8> &pose_increment,
                                                      double division_increment = 0);
struct ProjectiveLensBundleConfig {
    std::size_t maximum_iterations = 100, maximum_damping_trials = 8, maximum_matches = 100000;
    double huber_pixels = 1.5, initial_damping = 1e-3, maximum_pose_increment = .1,
           maximum_division_increment = .05;
    bool refine_division_lenses = true;
    bool operator==(const ProjectiveLensBundleConfig &) const = default;
};
struct ProjectiveLensBundleStep {
    std::size_t iteration = 0, trial = 0;
    double cost = -1, increment = 0, damping = 0;
    bool accepted = false;
    std::string_view status = "not_processed";
};
struct ProjectiveLensBundle {
    bool converged = false, improved_fit = false, numerically_stalled = false, source_domain_limited = false;
    std::string_view status = "not_processed";
    std::size_t reference = 0, parameters = 0, numerical_rank = 0, accepted_steps = 0,
                source_domain_rejections = 0;
    double initial_cost = -1, final_cost = -1, minimum_scaled_pivot = -1;
    ProjectiveLensBundleConfig configuration;
    std::vector<ProjectiveLensSource> initial, proposed;
    std::vector<SeriesFitMatch> matches;
    std::vector<ProjectiveLensBundleStep> steps;
};
void validate_projective_lens_bundle_config(const ProjectiveLensBundleConfig &config);
// One common projective plane with optional per-source radial lens terms.
// Reference H is fixed, including its lens as a FREE data-estimated parameter.
// Every step retains all fitting observations, full-source no-pole certificates
// and an undamped rank check. A fitted plane is never a360camera certificate.
ProjectiveLensBundle refine_projective_lens_sources(std::span<const ProjectiveLensSource> initial,
                                                    std::span<const SeriesFitMatch> matches,
                                                    std::size_t reference,
                                                    const ProjectiveLensBundleConfig &config = {});
} // namespace panorama
