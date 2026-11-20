#include "native_probe_io.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include "panorama/rotation_camera_validation.hpp"
#include "panorama/rotation_translation.hpp"
#include "panorama/scene_bundle.hpp"
#include "panorama/scene_bundle_validation.hpp"
#include "panorama/scene_position_seed.hpp"
#include "panorama/scene_track_extension.hpp"
#include "panorama/scene_tracks.hpp"

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <map>

namespace {
using namespace panorama;
using namespace verification::native_io;

void write_position_seed(const fs::path &output, const ScenePositionSeed &seed) {
    std::ofstream metrics(output/"position-seed.json");
    metrics << std::setprecision(17) << "{\"status\":\"" << seed.status
            << "\",\"fixed_rotations\":true,\"panorama_permitted\":false"
            << ",\"finite_tracks\":" << seed.finite_tracks << ",\"parallel_tracks\":" << seed.parallel_tracks
            << ",\"structural_rank_bound\":" << seed.structural_rank_bound << ",\"required_rank\":" << seed.required_rank
            << ",\"numerical_rank\":" << seed.numerical_rank
            << ",\"minimum_eigenvalue\":" << seed.minimum_eigenvalue << ",\"next_eigenvalue\":" << seed.next_eigenvalue
            << ",\"maximum_eigenvalue\":" << seed.maximum_eigenvalue
            << ",\"positive_tracks\":" << seed.positive_tracks << ",\"fully_projected_tracks\":" << seed.fully_projected_tracks
            << ",\"projected_observations\":" << seed.projected_observations
            << ",\"projected_median_px\":" << seed.projected_median_px << ",\"projected_p95_px\":" << seed.projected_p95_px
            << "}\n";
    finish(metrics);
    if (!seed.centres.empty()) {
        std::ofstream positions(output/"centre-proposals.csv");
        positions << std::setprecision(17) << "frame,x,y,z\n";
        for (std::size_t i = 0; i < seed.centres.size(); ++i) {
            const auto &p = seed.centres[i];
            positions << i << ',' << p.x << ',' << p.y << ',' << p.z << '\n';
        }
        finish(positions);
    }
}

void write_acquisition_triplets(const fs::path &output, std::span<const RotationCamera> cameras) {
    const auto coverage = sample_spherical_ray_coverage(cameras,512,256);
    std::ofstream triplets(output/"acquisition-triplets.csv");
    triplets << "previous,middle,next,common_sampled_directions,total_sampled_directions\n";
    for (std::size_t middle = 0; middle < cameras.size(); ++middle) {
        const auto previous = (middle+cameras.size()-1)%cameras.size();
        const auto next = (middle+1)%cameras.size();
        const auto mask = (1u<<previous) | (1u<<middle) | (1u<<next);
        const auto common = std::ranges::count_if(coverage.source_mask,
            [mask](auto sources) { return (sources&mask) == mask; });
        triplets << previous << ',' << middle << ',' << next << ',' << common << ','
                 << coverage.source_mask.size() << '\n';
    }
    finish(triplets);
}

ScenePositionSeed write_tracks(const fs::path &output, const SceneTrackAssembly &assembly,
                               std::span<const RotationCamera> cameras, std::size_t match_count) {
    require(assembly.completed, "Scene-track alias/conflict work exceeded its budget");
    require(assembly.match_tracks.size() == match_count, "A fitting correspondence was dropped from the ledger");
    fs::create_directories(output);
    std::ofstream summaries(output/"tracks.csv"), observations(output/"observations.csv"), assignments(output/"rows.csv");
    summaries << "track,status,views,source_rows\n";
    observations << std::setprecision(17) << "track,frame,x,y,weight\n";
    assignments << "fitting_row,track\n";
    std::size_t two = 0, multi = 0, conflicts = 0;
    const auto frames = cameras.size();
    std::vector<std::size_t> observed(frames);
    std::map<std::pair<std::size_t,std::size_t>,std::size_t> two_view_edges;
    std::size_t rank_upper_bound = 0;
    for (std::size_t i = 0; i < assembly.tracks.size(); ++i) {
        const auto &track = assembly.tracks[i];
        const auto n = track.observations.size();
        const auto conflict = track.status == SceneTrackStatus::conflicting_observations;
        conflicts += conflict;
        two += n == 2;
        multi += n >= 3;
        if (n == 2)
            ++two_view_edges[{track.observations.front().frame,track.observations.back().frame}];
        if (n >= 3)
            rank_upper_bound += 2*n-3;
        summaries << i << ',' << (conflict ? "conflicting_same_frame" : "usable") << ',' << n
                  << ',' << track.source_matches << '\n';
        for (const auto &p : track.observations) {
            observations << i << ',' << p.frame << ',' << p.pixel.x << ',' << p.pixel.y << ',' << p.weight << '\n';
            observed[p.frame] += n >= 3;
        }
    }
    for (std::size_t i = 0; i < match_count; ++i)
        assignments << i << ',' << assembly.match_tracks[i] << '\n';
    finish(summaries);
    finish(observations);
    finish(assignments);
    std::ofstream metrics(output/"metrics.json");
    for (const auto &[edge, count] : two_view_edges)
        rank_upper_bound += std::min(count,std::size_t{2});
    // With fixed rotations, origin and arbitrary common scale, there are
    // 3N-4 centre degrees of freedom. Two-view tracks can constrain at most
    // the direction of their common baseline, only two degrees per edge.
    metrics << "{\"fitting_rows\":" << match_count << ",\"two_view_tracks\":" << two
            << ",\"multiview_tracks\":" << multi << ",\"conflicts\":" << conflicts
            << ",\"alias_checks\":" << assembly.alias_checks << ",\"conflict_checks\":" << assembly.conflict_checks
            << ",\"fixed_rotation_translation_rank_upper_bound\":" << std::min(rank_upper_bound,3*frames-4)
            << ",\"fixed_rotation_translation_rank_required\":" << 3*frames-4
            << ",\"multiview_per_frame\":[";
    for (std::size_t i = 0; i < frames; ++i)
        metrics << (i ? "," : "") << observed[i];
    metrics << "]}\n";
    finish(metrics);
    auto seed = seed_scene_positions(cameras,assembly.tracks);
    write_position_seed(output,seed);
    std::cout << multi << " multi-view tracks, " << two << " two-view tracks, " << conflicts << " conflicting components\n";
    return seed;
}

double p95(std::vector<double> &values) {
    if (values.empty())
        return -1.;
    std::ranges::sort(values);
    return values[(values.size()-1)*95/100];
}

std::pair<double,std::size_t> replay_joint_loss(const SceneBundle &joint, std::span<const SceneTrack> fitting,
                                              double huber) {
    if (!joint.improved)
        return {-1,0};
    // The normal equations have their own projection/Jacobian. Independently
    // replay the frozen observations through the owned camera projection.
    double loss = 0;
    std::size_t observations = 0;
    for (std::size_t i = 0; i < joint.points.size(); ++i) {
        if (!joint.points[i])
            continue;
        const auto &p = *joint.points[i];
        for (const auto &o : fitting[i].observations) {
            const auto &c = joint.centres[o.frame];
            const auto pixel = joint.cameras[o.frame].original_coordinate({p.x-c.x,p.y-c.y,p.z-c.z});
            require(pixel.has_value(),"Joint fit lost a previously acquired observation during replay");
            const auto e = std::hypot(pixel->x-o.pixel.x,pixel->y-o.pixel.y);
            loss += o.weight*(e <= huber ? .5*e*e : huber*(e-.5*huber));
            ++observations;
        }
    }
    require(observations == joint.active_observations &&
                std::abs(joint.final_loss-loss) <= 1e-9*std::max(1.,joint.final_loss),
            "Independent replay differs from the accepted joint loss");
    return {loss,observations};
}

struct JointSample {
    std::size_t track;
    double before, after;
};
void write_joint_map(const fs::path &output, std::span<const RgbImage> images, std::span<const SceneTrack> all,
                     std::span<const JointSample> samples, std::pair<std::size_t,std::size_t> pair) {
    using namespace panorama::detail::raster;
    const std::array frames{pair.first,pair.second};
    Canvas view(1420,655);
    view.text(20,18,"HELD OUT RGB POINTS / JOINT CAMERA AND LANDMARK FIT",3);
    view.text(20,62,"PAIR F"+std::to_string(pair.first)+" TO F"+std::to_string(pair.second)+
        " / MOST HELD OUT TRACKS IN THE SERIES",2);
    for (std::size_t side = 0; side < 2; ++side)
        view.fit(images[frames[side]],16+704*side,96,684,480);
    for (const auto &sample : samples) {
        const auto &track = all[sample.track];
        if (track.observations[0].frame != pair.first || track.observations[1].frame != pair.second)
            continue;
        Colour colour{183,191,202};
        if (sample.after >= 0) {
            if (sample.before < 0 || sample.after < sample.before)
                colour = {69,241,143};
            else
                colour = {255,107,66};
        }
        for (std::size_t side = 0; side < 2; ++side) {
            const auto &im = images[frames[side]];
            const auto p = track.observations[side].pixel;
            const auto ratio = std::min(684./im.width,480./im.height);
            const auto w = std::size_t(im.width*ratio), h = std::size_t(im.height*ratio);
            const auto x = 16+704*side+(684-w)/2+std::lround((p.x+.5)*w/im.width-.5);
            const auto y = 96+(480-h)/2+std::lround((p.y+.5)*h/im.height-.5);
            view.rectangle(x-4,y-4,9,9,ink);
            view.rectangle(x-3,y-3,7,7,colour);
        }
    }
    view.text(20,603,"GREEN - LOWER ERROR OR NEW PROJECTION    RED - NO IMPROVEMENT    GRAY - NO JOINT PROJECTION",2);
    view.save(output/"heldout-review.png");
}

void write_joint_rig(const fs::path &path, const SceneBundle &joint) {
    std::ofstream rig(path);
    rig << std::setprecision(17) << "frame,cx,cy,cz,r0,r1,r2,r3,r4,r5,r6,r7,r8\n";
    for (std::size_t f = 0; f < joint.cameras.size(); ++f) {
        const auto &c = joint.centres[f];
        rig << f << ',' << c.x << ',' << c.y << ',' << c.z;
        for (const auto value : joint.cameras[f].camera_to_world())
            rig << ',' << value;
        rig << '\n';
    }
    finish(rig);
}

void write_joint_holdout(const fs::path &output, std::span<const RotationCamera> cameras,
                         std::span<const RgbImage> images, std::span<const SceneTrack> all,
                         std::span<const SceneTrack> fitting, const ScenePositionSeed &seed) {
    const SceneBundleConfig config;
    const auto joint = refine_scene_bundle(cameras,fitting,seed,0,config);
    const auto [replay_loss,replay_observations] = replay_joint_loss(joint,fitting,config.huber_pixels);
    fs::create_directories(output);
    std::ofstream summary(output/"metrics.json"), points(output/"two-view-holdout.csv");
    summary << std::boolalpha << std::setprecision(17)
            << "{\"status\":\"" << joint.status << "\",\"initialized_tracks\":" << joint.active_tracks
            << ",\"multiview_input_tracks\":" << joint.input_tracks << ",\"initialized_observations\":" << joint.active_observations
            << ",\"camera_parameters\":" << joint.camera_parameters << ",\"numerical_rank\":" << joint.numerical_rank
            << ",\"minimum_scaled_pivot\":" << joint.minimum_scaled_pivot
            << ",\"gauge_frame\":" << joint.gauge_frame << ",\"gauge_coordinate\":" << joint.gauge_axis
            << ",\"accepted_steps\":" << joint.accepted_steps << ",\"training_improved\":" << joint.improved
            << ",\"rank_rejected_trials\":" << joint.rank_rejected_trials
            << ",\"initial_huber_loss\":" << joint.initial_loss << ",\"final_huber_loss\":" << joint.final_loss
            << ",\"independently_replayed_observations\":" << replay_observations
            << ",\"independent_replay_huber_loss\":" << replay_loss
            << ",\"panorama_permitted\":false";
    points << std::setprecision(17) << "track,first_frame,second_frame,rigid_px,fixed_rotations_px,"
                 "joint_px,fixed_rotations_status,joint_status\n";
    std::vector<JointSample> samples;
    std::map<std::pair<std::size_t,std::size_t>,std::size_t> coverage;
    std::vector<double> common_rigid,common_before,common_after;
    std::size_t previous_projections = 0, new_projections = 0, lost = 0;
    const bool candidate = joint.improved;
    for (std::size_t i = 0; i < all.size(); ++i) {
        const auto &track = all[i];
        if (track.status != SceneTrackStatus::usable || track.observations.size() != 2)
            continue;
        const auto before = measure_scene_pair(cameras,seed.centres,track);
        const auto after = candidate ? measure_scene_pair(joint.cameras,joint.centres,track)
                                     : RotationTranslationMeasurement{};
        const auto a = track.observations[0].frame, b = track.observations[1].frame;
        ++coverage[{a,b}];
        samples.push_back({i,before.translation_correction_px,after.translation_correction_px});
        previous_projections += before.translation_correction_px >= 0;
        new_projections += after.translation_correction_px >= 0;
        lost += candidate && before.translation_correction_px >= 0 && after.translation_correction_px < 0;
        if (before.rotation_correction_px >= 0 && before.translation_correction_px >= 0 &&
            after.translation_correction_px >= 0) {
            common_rigid.push_back(before.rotation_correction_px);
            common_before.push_back(before.translation_correction_px);
            common_after.push_back(after.translation_correction_px);
        }
        points << i << ',' << a << ',' << b << ',' << before.rotation_correction_px << ','
               << before.translation_correction_px << ',' << after.translation_correction_px << ','
               << before.status << ',' << (candidate ? after.status : "no_joint_proposal") << '\n';
    }
    summary << ",\"heldout_tracks\":" << samples.size()
            << ",\"fixed_rotations_projection_count\":" << previous_projections
            << ",\"joint_projection_count\":" << new_projections
            << ",\"previous_projections_lost\":" << lost
            << ",\"common_projection_count\":" << common_rigid.size()
            << ",\"common_rigid_p95_px\":" << p95(common_rigid)
            << ",\"common_fixed_rotations_p95_px\":" << p95(common_before)
            << ",\"common_joint_p95_px\":" << p95(common_after);
    if (candidate && !coverage.empty()) {
        // Highest held-out sample count selects the pair before inspecting its
        // errors. Show every marked measurement for that pair.
        const auto pair = std::ranges::max_element(coverage,{},[](const auto &e) { return e.second; })->first;
        summary << ",\"shown_pair\":[" << pair.first << ',' << pair.second << ']';
        write_joint_map(output,images,all,samples,pair);
        write_joint_rig(output/"proposed-rig.csv",joint);
    }
    summary << "}\n";
    finish(summary);
    finish(points);
}

void write_joint_crossfit(const fs::path &output, std::span<const RotationCamera> cameras,
                          std::span<const RgbImage> images, std::span<const SceneTrack> all) {
    const auto validation = validate_scene_bundle_with_two_view_holdout(cameras,all);
    fs::create_directories(output);
    std::ofstream folds(output/"folds.csv"), fit_ids(output/"fitting-track-ids.csv"),
                  heldout(output/"two-view-holdout.csv"), summary(output/"metrics.json");
    folds << std::setprecision(17)
          << "fold,multiview_fitting,two_view_fitting,two_view_heldout,initialized_tracks,initialized_observations,"
             "position_status,bundle_status,rank,parameters,accepted_steps,rank_rejected_trials,loss_before,loss_after,replayed_loss,"
             "replayed_observations\n";
    fit_ids << "fold,track,initialized\n";
    std::size_t computed = 0;
    for (std::size_t i = 0; i < validation.folds.size(); ++i) {
        const auto &f = validation.folds[i];
        const auto &b = f.bundle;
        std::vector<SceneTrack> fitting;
        for (std::size_t j = 0; j < f.fitting_track_ids.size(); ++j) {
            const auto id = f.fitting_track_ids[j];
            fitting.push_back(all[id]);
            fit_ids << i << ',' << id << ',' << (!b.points.empty() && b.points[j].has_value()) << '\n';
        }
        const auto [loss,count] = replay_joint_loss(b,fitting,SceneBundleConfig{}.huber_pixels);
        folds << i << ',' << f.fitting_multiview << ',' << f.fitting_two_view << ',' << f.heldout_two_view << ','
              << b.active_tracks << ',' << b.active_observations << ',' << f.seed.status << ',' << b.status << ','
              << b.numerical_rank << ',' << b.camera_parameters << ',' << b.accepted_steps << ',' << b.rank_rejected_trials << ','
              << b.initial_loss << ',' << b.final_loss << ',' << loss << ',' << count << '\n';
        if ((b.improved || b.status == "stationary") && b.numerical_rank == b.camera_parameters) {
            ++computed;
            write_joint_rig(output/("fold-"+std::to_string(i)+"-rig.csv"),b);
        }
    }
    heldout << std::setprecision(17)
            << "fold,track,first_frame,second_frame,rigid_px,fixed_rotations_px,joint_px,fixed_rotations_status,joint_status\n";
    std::map<std::pair<std::size_t,std::size_t>,std::size_t> coverage;
    std::vector<JointSample> samples;
    std::vector<double> common_rigid,common_fixed,common_joint;
    std::size_t before_count = 0, after_count = 0, lost = 0, gained = 0;
    for (const auto &r : validation.observations) {
        const auto &track = all[r.track];
        const auto a = track.observations[0].frame, b = track.observations[1].frame;
        const auto rigid = r.fixed_rotations.rotation_correction_px;
        const auto before = r.fixed_rotations.translation_correction_px, after = r.joint.translation_correction_px;
        const auto &estimated = validation.folds[r.fold].bundle;
        const bool candidate = (estimated.improved || estimated.status == "stationary") &&
                               estimated.numerical_rank == estimated.camera_parameters;
        ++coverage[{a,b}];
        samples.push_back({r.track,before,after});
        before_count += before >= 0;
        after_count += after >= 0;
        lost += candidate && before >= 0 && after < 0;
        gained += before < 0 && after >= 0;
        if (rigid >= 0 && before >= 0 && after >= 0) {
            common_rigid.push_back(rigid);
            common_fixed.push_back(before);
            common_joint.push_back(after);
        }
        heldout << r.fold << ',' << r.track << ',' << a << ',' << b << ',' << rigid << ',' << before << ','
                << after << ',' << r.fixed_rotations.status << ','
                << (candidate ? r.joint.status : "no_joint_proposal") << '\n';
    }
    summary << std::setprecision(17) << "{\"folds\":" << validation.folds.size() << ",\"folds_with_joint_proposal\":" << computed
            << ",\"heldout_tracks\":" << samples.size() << ",\"fixed_rotations_projection_count\":" << before_count
            << ",\"joint_projection_count\":" << after_count << ",\"previous_projections_lost\":" << lost
            << ",\"new_projections_gained\":" << gained << ",\"common_projection_count\":" << common_joint.size()
            << ",\"common_rigid_p95_px\":" << p95(common_rigid) << ",\"common_fixed_rotations_p95_px\":" << p95(common_fixed)
            << ",\"common_joint_p95_px\":" << p95(common_joint);
    if (computed && !coverage.empty()) {
        const auto pair = std::ranges::max_element(coverage,{},[](const auto &e) { return e.second; })->first;
        summary << ",\"shown_pair\":[" << pair.first << ',' << pair.second << ']';
        write_joint_map(output,images,all,samples,pair);
    }
    summary << ",\"panorama_permitted\":false}\n";
    finish(folds);
    finish(fit_ids);
    finish(heldout);
    finish(summary);
}

void write_two_view_holdout(const fs::path &output, std::span<const RotationCamera> cameras,
                            std::span<const SceneTrack> all, const ScenePositionSeed &all_seed,
                            std::span<const RgbImage> bundle_images = {}) {
    std::vector<SceneTrack> fitting;
    for (const auto &track : all)
        if (track.status == SceneTrackStatus::usable && track.observations.size() >= 3)
            fitting.push_back(track);
    const auto independent = seed_scene_positions(cameras,fitting);
    fs::create_directories(output);
    write_position_seed(output,independent);
    std::ofstream evidence(output/"two-view-holdout.csv"), metrics(output/"two-view-holdout.json");
    evidence << std::setprecision(17)
             << "track,first_frame,second_frame,rigid_px,all_tracks_px,multiview_only_px,all_status,multiview_status\n";
    std::size_t holdout = 0, all_projected = 0, independent_projected = 0;
    std::vector<double> common_rigid, common_all, common_independent;
    for (std::size_t i = 0; i < all.size(); ++i) {
        const auto &track = all[i];
        if (track.status != SceneTrackStatus::usable || track.observations.size() != 2)
            continue;
        ++holdout;
        const auto base = measure_scene_pair(cameras,all_seed.centres,track);
        const auto out_of_fit = measure_scene_pair(cameras,independent.centres,track);
        all_projected += base.translation_correction_px >= 0;
        independent_projected += out_of_fit.translation_correction_px >= 0;
        if (base.rotation_correction_px >= 0 && base.translation_correction_px >= 0 &&
            out_of_fit.translation_correction_px >= 0) {
            common_rigid.push_back(base.rotation_correction_px);
            common_all.push_back(base.translation_correction_px);
            common_independent.push_back(out_of_fit.translation_correction_px);
        }
        evidence << i << ',' << track.observations[0].frame << ',' << track.observations[1].frame << ','
                 << base.rotation_correction_px << ',' << base.translation_correction_px << ','
                 << out_of_fit.translation_correction_px << ',' << base.status << ',' << out_of_fit.status << '\n';
    }
    metrics << std::setprecision(17) << "{\"multiview_fitting_tracks\":" << fitting.size()
            << ",\"heldout_two_view_tracks\":" << holdout
            << ",\"projected_from_all_tracks_fit\":" << all_projected
            << ",\"projected_from_multiview_only_fit\":" << independent_projected
            << ",\"common_projected\":" << common_rigid.size()
            << ",\"common_rigid_p95_px\":" << p95(common_rigid)
            << ",\"common_all_tracks_p95_px\":" << p95(common_all)
            << ",\"common_multiview_only_p95_px\":" << p95(common_independent) << "}\n";
    finish(evidence);
    finish(metrics);
    if (!bundle_images.empty()) {
        write_joint_holdout(output.parent_path()/"joint-bundle",cameras,bundle_images,all,fitting,independent);
        write_joint_crossfit(output.parent_path()/"joint-crossfit",cameras,bundle_images,all);
    }
}

void write_example(const fs::path &output, std::span<const RgbImage> images,
                   std::array<std::size_t,3> frames, std::array<Point2d,3> points,
                   std::string_view check_label) {
    using namespace panorama::detail::raster;
    Canvas canvas(1160,467);
    canvas.text(18,16,"SAME DETAIL SEEN IN THREE FRAMES",3);
    canvas.text(18,56,check_label,2);
    for (std::size_t i = 0; i < frames.size(); ++i) {
        const auto &im = images[frames[i]];
        const auto p = points[i];
        constexpr std::size_t size = 80;
        require(im.width >= size && im.height >= size,"Track preview source too small");
        const auto x0 = std::size_t(std::clamp(std::lround(p.x)-long(size/2),0L,long(im.width-size)));
        const auto y0 = std::size_t(std::clamp(std::lround(p.y)-long(size/2),0L,long(im.height-size)));
        RgbImage crop{size,size,std::vector<std::uint8_t>(3*size*size)};
        for (std::size_t y = 0; y < size; ++y)
            std::copy_n(im.pixels.data()+3*((y0+y)*im.width+x0),3*size,crop.pixels.data()+3*y*size);
        const auto x = 18+380*i;
        canvas.text(x,92,"FRAME F" + std::to_string(frames[i]),2);
        canvas.fit(crop,x,120,320,320,true);
        const auto mx = x+std::lround(4*(p.x-x0)+2);
        const auto my = 120+std::lround(4*(p.y-y0)+2);
        canvas.rectangle(mx-7,my-1,15,3,{64,250,130});
        canvas.rectangle(mx-1,my-7,3,15,{64,250,130});
    }
    canvas.save(output);
}

void write_triplet_discovery(const fs::path &output, std::span<const RgbImage> images,
                             const SceneTripletDiscovery &discovery) {
    fs::create_directories(output);
    std::ofstream rows(output/"attempts.csv"), added(output/"added.csv"), counts(output/"metrics.json");
    rows << std::setprecision(17)
         << "previous,middle,next,mx,my,ax,ay,cx,cy,cross_x,cross_y,middle_to_previous,middle_to_next,"
            "previous_to_next,closure_error_px,status\n";
    std::size_t confirmed = 0;
    const SceneTripletAttempt *example = nullptr;
    for (const auto &row : discovery.attempts) {
        const auto &a = row.to_previous, &c = row.to_next;
        const auto cross = row.cross_check ? row.cross_check->matched : Point2d{-1,-1};
        rows << row.previous << ',' << row.middle << ',' << row.next << ','
             << a.source_point.x << ',' << a.source_point.y << ',' << a.matched.x << ',' << a.matched.y << ','
             << c.matched.x << ',' << c.matched.y << ',' << cross.x << ',' << cross.y << ','
             << a.status << ',' << c.status << ',' << (row.cross_check ? row.cross_check->status : "not_run")
             << ',' << row.closure_error_px << ',' << row.status << '\n';
        if (row.status == "rgb_triangle_confirmed") {
            ++confirmed;
            if (!example)
                example = &row;
        }
    }
    added << std::setprecision(17) << "source,target,sx,sy,tx,ty,weight\n";
    for (const auto &m : discovery.added)
        added << m.source << ',' << m.target << ',' << m.points.left.x << ',' << m.points.left.y << ','
              << m.points.right.x << ',' << m.points.right.y << ',' << m.weight << '\n';
    require(discovery.added.size() == 3*confirmed,"Confirmed triplet did not contribute exactly three pair rows");
    counts << std::setprecision(17) << "{\"attempted\":" << discovery.attempts.size()
           << ",\"confirmed\":" << confirmed << ",\"new_pair_rows\":" << discovery.added.size()
           << ",\"reserved_centre_radius_px\":" << discovery.reservation_radius_px
           << ",\"maximum_closure_error_px\":" << discovery.maximum_closure_error_px << "}\n";
    finish(rows);
    finish(added);
    finish(counts);
    if (example)
        write_example(output/"triplet-example.png",images,{example->previous,example->middle,example->next},
            {example->to_previous.matched,example->to_previous.source_point,example->to_next.matched},
            "ALL THREE ORIGINAL RGB MATCHES CLOSE THE CYCLE");
    std::cout << "Confirmed " << confirmed << '/' << discovery.attempts.size()
              << " direct triplets with a third RGB match\n";
}
} // namespace

int main(int argc, char **argv) try {
    require(argc >= 3, "Supply CAMERA_REVIEW NEW_OUTPUT [--triplets|--bundle] [ORIGINALS IN CAMERA ORDER]");
    const fs::path root(argv[1]), output(argv[2]);
    const bool joint = argc > 3 && std::string_view(argv[3]) == "--bundle";
    const bool search_triplets = joint || (argc > 3 && std::string_view(argv[3]) == "--triplets");
    const int originals_start = search_triplets ? 4 : 3;
    require(!fs::exists(output), "Scene-track output must be new");
    const auto camera_rows = camera_csv(root/"cameras.csv",17);
    require(camera_rows.rows == camera_csv(root/"native-audit/source-cameras.csv",17).rows,
            "Camera review does not bind the audit");
    std::vector<SeriesFrame> frames;
    std::vector<RotationCamera> cameras;
    for (const auto &row : camera_rows.rows) {
        require(index(row[0]) == frames.size(), "Native camera order changed");
        frames.push_back({index(row[2]),index(row[3])});
        Homography rotation{};
        for (std::size_t i = 0; i < 9; ++i)
            rotation[i] = number(row[8+i]);
        cameras.emplace_back(PinholeIntrinsics{frames.back().width,frames.back().height,number(row[4]),number(row[5]),
                                               number(row[6]),number(row[7])},
                             rotation,camera_rows.division ? number(row[17]) : 0);
    }
    std::vector<SeriesFitMatch> matches;
    for (const auto &r : csv(root/"bundle/fitting-matches.csv",7,4'000'000))
        matches.push_back({index(r[0]),index(r[1]),{{number(r[2]),number(r[3])},{number(r[4]),number(r[5])}},
                           number(r[6])});
    const auto assembly = assemble_scene_tracks(frames,matches);
    if (argc == 3) {
        write_tracks(output,assembly,cameras,matches.size());
        return 0;
    }
    require(std::size_t(argc-originals_start) == frames.size() && assembly.completed,
            "Wrong original count or incomplete track assembly");
    const auto config = rotation_camera_native_config();
    const auto ledger = csv(root/"native-audit/config.csv",15);
    const std::array<double,15> expected{double(config.columns),double(config.rows),double(config.patch_radius),
        double(config.search_radius),double(config.minimum_matches),double(config.maximum_failure_cluster),
        config.minimum_stddev,config.minimum_corner_fraction,config.maximum_patch_distance,config.uniqueness_ratio,
        config.maximum_roundtrip,config.maximum_median_drift,config.maximum_p95_drift,config.minimum_match_fraction,
        config.minimum_hull_fraction};
    require(ledger.size() == 1 && std::ranges::equal(ledger[0],expected,{},
                [](const auto &s) { return number(s); }), "Track extension requires the unchanged ordered RGB audit gates");
    const auto query = csv(root/"native-audit/query-policy.csv",10);
    require(query.size() == 1 && query[0][0] == "source_harris_positive","Native reservation policy changed");
    std::vector<RgbImage> images;
    std::size_t original_pixels = 0;
    for (std::size_t i = 0; i < frames.size(); ++i) {
        original_pixels += checked_area(frames[i].width,frames[i].height);
        require(original_pixels <= 96'000'000, "Original RGB total exceeds the loop budget");
        auto im = read_rgb8(argv[originals_start+i],16'000'000);
        require(im.width == frames[i].width && im.height == frames[i].height &&
                    rgb8_fingerprint(im) == std::stoull(camera_rows.rows[i][1]), "Original RGB binding changed");
        images.push_back(std::move(im));
    }
    const auto extension = extend_ordered_scene_tracks(images,cameras,assembly.tracks,config,
        [](auto done, auto total) { std::cout << "third_view_batch " << done << '/' << total << std::endl; });
    write_tracks(output/"baseline",assembly,cameras,matches.size());
    matches.insert(matches.end(),extension.added.begin(),extension.added.end());
    write_tracks(output/"extended",assemble_scene_tracks(frames,matches),cameras,matches.size());
    std::ofstream attempts(output/"attempts.csv"), edges(output/"added.csv");
    attempts << std::setprecision(17)
             << "parent_track,frame_a,frame_b,third_frame,ax,ay,bx,by,target_ax,target_ay,target_bx,target_by,"
                "match_a,match_b,agreement_px,status\n";
    for (const auto &row : extension.attempts) {
        const auto &a = row.measurements[0], &b = row.measurements[1];
        attempts << row.track << ',' << a.source << ',' << b.source << ',' << row.third_frame << ','
                 << a.source_point.x << ',' << a.source_point.y << ',' << b.source_point.x << ',' << b.source_point.y << ','
                 << a.matched.x << ',' << a.matched.y << ',' << b.matched.x << ',' << b.matched.y << ','
                 << a.status << ',' << b.status << ',' << row.agreement_px << ',' << row.status << '\n';
    }
    edges << std::setprecision(17) << "source,target,sx,sy,tx,ty,weight\n";
    for (const auto &m : extension.added)
        edges << m.source << ',' << m.target << ',' << m.points.left.x << ',' << m.points.left.y << ','
              << m.points.right.x << ',' << m.points.right.y << ',' << m.weight << '\n';
    finish(attempts);
    finish(edges);
    write_acquisition_triplets(output,cameras);
    const auto example = std::ranges::find_if(extension.attempts,
        [](const auto &a) { return a.status == "third_view_confirmed"; });
    if (example != extension.attempts.end()) {
        const auto &a = example->measurements[0], &b = example->measurements[1];
        write_example(output/"track-example.png",images,{a.source,b.source,example->third_frame},
            {a.source_point,b.source_point,a.best_distance <= b.best_distance ? a.matched : b.matched},
            "TWO SEPARATE RGB PATCH CHECKS ON THE THIRD FRAME");
    }
    std::cout << "Confirmed " << extension.added.size()/2 << '/' << extension.attempts.size()
              << " third-view attempts with original RGB\n";
    if (search_triplets) {
        const auto triplets = discover_ordered_scene_triplets(images,cameras,config,
            [](auto done, auto total) { std::cout << "direct_triplet_batch " << done << '/' << total << std::endl; });
        write_triplet_discovery(output/"direct-triplets",images,triplets);
        matches.insert(matches.end(),triplets.added.begin(),triplets.added.end());
        const auto combined = assemble_scene_tracks(frames,matches);
        const auto all_seed = write_tracks(output/"combined",combined,cameras,matches.size());
        write_two_view_holdout(output/"multiview-only",cameras,combined.tracks,all_seed,
                              joint ? std::span<const RgbImage>(images) : std::span<const RgbImage>{});
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
