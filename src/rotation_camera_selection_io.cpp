#include "panorama/rotation_camera_selection_io.hpp"
#include <fstream>
#include <iomanip>
#include <stdexcept>
namespace panorama {
namespace {
void finish(std::ofstream &out) {
    out.flush();
    if (!out)
        throw std::runtime_error("Cannot write camera-model selection evidence");
}
} // namespace
void write_rotation_camera_selection(const std::filesystem::path &output, const RotationCameraSelection &s) {
    namespace fs = std::filesystem;
    if (fs::exists(output) || !s.completed)
        throw std::invalid_argument("Camera-model selection output must be new and complete");
    const auto replay = select_rotation_camera_family(s.frames, s.matches, s.reference, s.configuration,
                                                      s.camera_configuration, s.bundle_configuration);
    if (rotation_camera_selection_fingerprint(replay) != rotation_camera_selection_fingerprint(s))
        throw std::invalid_argument("Camera-model selection changed after its numeric validation");
    fs::create_directories(output);
    std::ofstream state(output / "metrics.json"), config(output / "configuration.csv"),
        frames(output / "frames.csv"), matches(output / "fitting-matches.csv"), groups(output / "groups.csv"),
        roles(output / "observation-roles.csv"), folds(output / "folds.csv"),
        seeds(output / "training-seeds.csv"), cameras(output / "training-cameras.csv");
    state << std::boolalpha << std::setprecision(17)
          << "{\"schema\":\"rotation_camera_selection_v1\",\"completed\":" << s.completed
          << ",\"available\":" << s.available << ",\"status\":\"" << s.status
          << "\",\"reference\":" << s.reference << ",\"selected\":";
    if (s.selected)
        state << '"' << rotation_camera_family_name(*s.selected) << '"';
    else
        state << "null";
    state << ",\"context_fingerprint\":\"" << rotation_camera_selection_fingerprint(s)
          << "\",\"group_distance_checks\":" << s.group_distance_checks << ",\"tracks\":" << s.tracks.size()
          << ",\"observations\":" << s.matches.size()
          << ",\"one_standard_error_rule\":true,\"training_only_seeds\":true,\"all_data_seeds_used_for_"
             "validation\":false,\"rgb_used_for_model_choice\":false,"
             "\"matching_pool_preselected\":true,\"independent_scene_validation\":false,\"panorama_"
             "publication_permitted\":false,\"candidates\":[";
    for (unsigned i = 0; i < 2; ++i) {
        const auto &m = s.candidates[i];
        if (i)
            state << ',';
        state << "{\"family\":\"" << rotation_camera_family_name(m.family)
              << "\",\"qualified\":" << m.qualified << ",\"mean_track_balanced_huber_loss\":" << m.mean_loss
              << ",\"fold_standard_error\":" << m.standard_error << '}';
    }
    state << "]}\n";
    finish(state);
    std::ofstream scores(output / "family-scores.csv");
    scores << std::setprecision(17) << "family,qualified,mean_loss,standard_error,selected\n";
    for (const auto &m : s.candidates)
        scores << rotation_camera_family_name(m.family) << ',' << m.qualified << ',' << m.mean_loss << ','
               << m.standard_error << ',' << (s.selected && *s.selected == m.family) << '\n';
    finish(scores);
    const auto &c = s.configuration;
    config << std::setprecision(17)
           << "folds,columns,rows,grouping_radius,minimum_validation_tracks_per_frame,minimum_validation_"
              "hull_fraction,maximum_group_distance_checks\n"
           << c.folds << ',' << c.columns << ',' << c.rows << ',' << c.grouping_radius << ','
           << c.minimum_validation_tracks_per_frame << ',' << c.minimum_validation_hull_fraction << ','
           << c.maximum_group_distance_checks << '\n';
    finish(config);
    frames << "frame,width,height\n";
    for (std::size_t f = 0; f < s.frames.size(); ++f)
        frames << f << ',' << s.frames[f].width << ',' << s.frames[f].height << '\n';
    finish(frames);
    matches << std::setprecision(17) << "source,target,sx,sy,tx,ty,weight\n";
    for (const auto &m : s.matches)
        matches << m.source << ',' << m.target << ',' << m.points.left.x << ',' << m.points.left.y << ','
                << m.points.right.x << ',' << m.points.right.y << ',' << m.weight << '\n';
    finish(matches);
    groups << std::setprecision(17)
           << "group,fold,points,observations,anchor_x_normalized,anchor_y_normalized\n";
    for (std::size_t i = 0; i < s.tracks.size(); ++i) {
        const auto &g = s.tracks[i];
        groups << i << ',' << g.fold << ',' << g.points << ',' << g.observations << ','
               << g.anchor_normalized.x << ',' << g.anchor_normalized.y << '\n';
    }
    finish(groups);
    roles << "observation,group,validation_fold\n";
    for (std::size_t i = 0; i < s.observation_tracks.size(); ++i)
        roles << i << ',' << s.observation_tracks[i] << ',' << s.observation_folds[i] << '\n';
    finish(roles);
    folds << std::setprecision(17)
          << "family,fold,qualified,training_observations,validation_observations,validation_tracks,starts,"
             "selected_start,rank,parameters,training_cost,validation_loss,status\n";
    seeds << std::setprecision(17) << "family,fold,kind,frame,h0,h1,h2,h3,h4,h5,h6,h7,h8\n";
    cameras << std::setprecision(17)
            << "family,fold,frame,width,height,fx,fy,cx,cy,division_coefficient,division_radius_squared,r0,"
               "r1,r2,r3,r4,r5,r6,r7,r8\n";
    for (const auto &m : s.candidates)
        for (std::size_t j = 0; j < m.folds.size(); ++j) {
            const auto &f = m.folds[j];
            const auto family = rotation_camera_family_name(m.family);
            folds << family << ',' << j << ',' << f.qualified << ',' << f.training_observations << ','
                  << f.validation_observations << ',' << f.validation_tracks << ',' << f.starts << ','
                  << f.selected_start << ',' << f.numerical_rank << ',' << f.parameters << ','
                  << f.training_cost << ',' << f.validation_loss << ',' << f.status << '\n';
            for (unsigned kind = 0; kind < 2; ++kind) {
                const auto &poses = kind ? f.training_seed : f.training_tree;
                for (std::size_t i = 0; i < poses.size(); ++i) {
                    seeds << family << ',' << j << ',' << (kind ? "relaxed" : "tree") << ',' << i;
                    for (auto x : poses[i])
                        seeds << ',' << x;
                    seeds << '\n';
                }
            }
            for (std::size_t i = 0; i < f.cameras.size(); ++i) {
                const auto &camera = f.cameras[i];
                const auto &k = camera.intrinsics();
                cameras << family << ',' << j << ',' << i << ',' << k.width << ',' << k.height << ',' << k.fx
                        << ',' << k.fy << ',' << k.cx << ',' << k.cy << ',' << camera.division_coefficient()
                        << ',' << camera.aperture_radius_squared();
                for (auto v : camera.camera_to_world())
                    cameras << ',' << v;
                cameras << '\n';
            }
        }
    finish(folds);
    finish(seeds);
    finish(cameras);
    std::ofstream bundle(output / "bundle-configuration.csv"), optics(output / "camera-configuration.csv");
    const auto &b = s.bundle_configuration;
    bundle << std::setprecision(17)
           << "maximum_iterations,maximum_damping_trials,maximum_matches,huber_pixels,initial_damping,"
              "maximum_rotation_increment,maximum_log_focal_increment,minimum_focal_ratio,maximum_focal_"
              "ratio,shared_normalized_focal,refine_division_lenses,maximum_division_increment\n"
           << b.maximum_iterations << ',' << b.maximum_damping_trials << ',' << b.maximum_matches << ','
           << b.huber_pixels << ',' << b.initial_damping << ',' << b.maximum_rotation_increment << ','
           << b.maximum_log_focal_increment << ',' << b.minimum_focal_ratio << ',' << b.maximum_focal_ratio
           << ',' << b.shared_normalized_focal << ',' << b.refine_division_lenses << ','
           << b.maximum_division_increment << '\n';
    finish(bundle);
    if (b.shared_division_coefficient) {
        std::ofstream sharing(output / "lens-sharing.csv");
        sharing << "shared_division_coefficient\n1\n";
        finish(sharing);
    }
    const auto &k = s.camera_configuration;
    const auto &o = k.focal;
    optics << std::setprecision(17)
           << "intrinsics,maximum_polar_iterations,minimum_ratio,maximum_ratio,minimum_profile_curvature,"
              "maximum_orthogonality_error,grid_samples,refinement_steps\n"
           << unsigned(k.intrinsics) << ',' << k.maximum_polar_iterations << ',' << o.minimum_ratio << ','
           << o.maximum_ratio << ',' << o.minimum_profile_curvature << ',' << o.maximum_orthogonality_error
           << ',' << o.grid_samples << ',' << o.refinement_steps << '\n';
    finish(optics);
}
} // namespace panorama
