#include "native_probe_io.hpp"
#include "panorama/coupled_deformation.hpp"
#include "panorama/native_image_geometry_io.hpp"
#include "panorama/rotation_camera_io.hpp"
#include "panorama/rotation_loop.hpp"
#include "panorama/rotation_sensor_map.hpp"
#include "panorama/detail/native_harris_queries.hpp"
#include "reference_camera_projection.hpp"
#include "sha256.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <numbers>
using namespace panorama;
using namespace verification::native_io;
namespace {
struct Fixture {
    std::vector<RgbImage> images;
    std::vector<RotationCamera> cameras;
    std::vector<Homography> poses;
    std::vector<NativeGeometryPair> pairs;
};
Fixture fixture() {
    Fixture out;
    const std::size_t width = 241, height = 161;
    const double focal = 140;
    for (unsigned i = 0; i < 8; ++i) {
        const double yaw = i * std::numbers::pi / 4, c = std::cos(yaw), s = std::sin(yaw);
        out.cameras.emplace_back(PinholeIntrinsics{width, height, focal, focal, 120, 80},
                                 Homography{c, 0, s, 0, 1, 0, -s, 0, c});
        RgbImage image{width, height, std::vector<std::uint8_t>(3 * width * height)};
        for (std::size_t y = 0; y < height; ++y)
            for (std::size_t x = 0; x < width; ++x) {
                const double u = (double(x) - 120) / focal, v = (double(y) - 80) / focal,
                             n = std::sqrt(u * u + v * v + 1);
                // Independent analytic world radiance, not production camera projection.
                const auto xx = (c * u + s) / n, yy = v / n, zz = (-s * u + c) / n;
                for (unsigned channel = 0; channel < 3; ++channel) {
                    const auto phase = .7 * channel;
                    const auto linear = .5 + .14 * std::sin(24 * xx + 17 * yy + 31 * zz + phase) +
                                        .13 * std::cos(37 * xx - 29 * yy + 11 * zz - phase) +
                                        .12 * std::sin(15 * xx + 41 * yy - 13 * zz + 2 * phase);
                    const auto encoded =
                        linear <= .0031308 ? 12.92 * linear : 1.055 * std::pow(linear, 1 / 2.4) - .055;
                    image.pixels[3 * (y * width + x) + channel] = std::uint8_t(std::lround(255 * encoded));
                }
            }
        out.images.push_back(std::move(image));
    }
    out.poses = rotation_camera_pose_matrices(out.cameras, 0);
    for (unsigned a = 0; a < 8; ++a)
        for (unsigned b = a + 1; b < 8; ++b)
            out.pairs.push_back({a, b, b == a + 1 || (a == 0 && b == 7)});
    return out;
}
void query_completion() {
    RgbImage image{240, 192, std::vector<std::uint8_t>(240 * 192 * 3)};
    for (std::size_t y = 0; y < image.height; ++y)
        for (std::size_t x = 0; x < image.width; ++x) {
            const double contrast = x < 120 ? .35 : .04;
            const double v = .5 + contrast * ((x / 12 + y / 12) % 2 ? 1 : -1) *
                                      (.75 + .25 * std::cos(.08 * x) * std::sin(.03 * y));
            const double encoded = v <= .0031308 ? 12.92 * v : 1.055 * std::pow(v, 1 / 2.4) - .055;
            for (unsigned c = 0; c < 3; ++c)
                image.pixels[3 * (y * image.width + x) + c] = std::uint8_t(std::lround(255 * encoded));
        }
    const std::vector<RgbImage> images{image, image};
    const std::vector<Homography> poses(2, identity_homography);
    const std::vector<NativeGeometryPair> pairs{{0, 1, true}};
    const std::vector<RotationCamera> cameras(
        2, RotationCamera({240, 192, 200, 200, 119.5, 95.5}, identity_homography));
    auto old_config = rotation_camera_native_config();
    old_config.query_placement = NativeQueryPlacement::source_harris;
    const auto old =
        audit_native_image_geometry(images, poses, pairs, old_config, {}, {}, {}, poses, cameras);
    auto new_config = old_config;
    new_config.query_placement = NativeQueryPlacement::source_harris_positive;
    const auto completed =
        audit_native_image_geometry(images, poses, pairs, new_config, {}, {}, {}, poses, cameras);
    require(old.observations.size() == completed.observations.size(),
            "Source query completion changed the fixed cell ledger");
    std::size_t kept = 0, added = 0;
    for (std::size_t i = 0; i < old.observations.size(); ++i) {
        const auto &a = old.observations[i], &b = completed.observations[i];
        if (a.status == "source_no_harris_corner") {
            added += b.status != "source_no_harris_corner";
            continue;
        }
        require(a.source_point.x == b.source_point.x && a.source_point.y == b.source_point.y &&
                    a.source_stddev == b.source_stddev && a.corner_fraction == b.corner_fraction &&
                    a.eligible == b.eligible && a.match_valid == b.match_valid &&
                    a.best_distance == b.best_distance && a.predicted.x == b.predicted.x &&
                    a.predicted.y == b.predicted.y && a.matched.x == b.matched.x &&
                    a.matched.y == b.matched.y && a.status == b.status,
                "New query policy moved or withdrew an existing source query/measurement");
        ++kept;
    }
    require(kept > 0 && added > 0,
            "Monotonic source-query control did not retain and extend the original pool");
    auto changed = images;
    for (auto &v : changed[1].pixels)
        v = std::uint8_t(255 - v);
    const auto negative =
        audit_native_image_geometry(changed, poses, pairs, new_config, {}, {}, {}, poses, cameras);
    require(!negative.image_alignment_supported,
            "Query completion accepted a contradicted target photograph");
    for (std::size_t i = 0; i < completed.observations.size(); ++i)
        if (completed.observations[i].source == 0)
            require(completed.observations[i].source_point.x == negative.observations[i].source_point.x &&
                        completed.observations[i].source_point.y == negative.observations[i].source_point.y,
                    "Target RGB or match outcome selected the source audit query");
    std::cout << "Existing queries unchanged " << kept << " / previously empty cells filled " << added
              << '\n';
}
void ring(const fs::path &output = {}) {
    const auto f = fixture();
    const auto result = review_rotation_camera_images(
        f.images, f.poses, f.pairs, 0, {}, rotation_camera_native_config(),
        [](auto done, auto total) { std::cout << "ring_native " << done << '/' << total << std::endl; });
    std::size_t supported = 0, required = 0, opposite_eligible = 0;
    for (const auto &p : result.native.pairs) {
        supported += p.supported;
        required += p.required;
        if (p.second - p.first == 4)
            opposite_eligible += p.eligible;
    }
    std::cout << result.status << " / required " << required << " / supported " << supported
              << " / opposite eligible " << opposite_eligible << " / eligible behind "
              << result.eligible_behind_camera << std::endl;
    if (!output.empty()) {
        write_rotation_camera_review(output, f.images, result);
        std::ofstream provenance(output / "control-provenance.json");
        provenance << "{\"analytic_world_radiance_control\":true,\"independently_captured_photographs\":"
                      "false,\"known_control_poses_supplied\":true,\"tests_camera_domain_and_rgb_matching_"
                      "not_pose_recovery\":true,\"camera_views\":8,\"unordered_pairs\":28,\"required_"
                      "neighbour_pairs\":8,\"quality_thresholds_changed\":false}\n";
        finish(provenance);
    }
    require(result.completed && result.image_supported && result.native.required_graph_connected,
            "Physically consistent RGB ring was refused; optional nonoverlap cannot be treated as a failed "
            "image match");
    require(opposite_eligible == 0 && result.eligible_behind_camera == 0,
            "Antipodal camera patches entered image matching");
    require(result.native.observations.size() == 28 * 2 * 24 * 18, "Circle audit dropped planned queries");
    const auto evidence = assess_rotation_loop(result);
    require(evidence.supported && evidence.winding == 1 && evidence.supported_neighbours == 7 &&
                evidence.closing_pair_supported && evidence.horizon_covered == evidence.horizon_samples,
            "Ordered full turn was not recovered from known camera orientations");
    auto missing = result;
    for (auto &pair : missing.native.pairs)
        if (pair.first == 0 && pair.second == 7)
            pair.supported = false;
    require(!assess_rotation_loop(missing).supported,
            "Open capture was accepted without a measured closing pair");

    auto backwards = result;
    std::reverse(backwards.model.cameras.begin(), backwards.model.cameras.end());
    backwards.native.source_cameras = backwards.model.cameras;
    const auto reverse_evidence = assess_rotation_loop(backwards);
    require(reverse_evidence.supported && reverse_evidence.winding == -1,
            "A reversed ordered capture changed the one-turn support");
}
void closure_holdout() {
    SeriesAlignment initial;
    initial.frames.resize(5, {320, 240});
    for (const auto &[a,b] : std::array<std::pair<std::size_t,std::size_t>,5>{
             {{0,1},{1,2},{2,3},{3,4},{0,4}}}) {
        SeriesEdge edge;
        edge.source = a;
        edge.target = b;
        initial.edges.push_back(edge);
        AdaptiveAlignmentAttempt attempt;
        AlignmentStage stage;
        auto &geometry = stage.geometry;
        geometry.candidate = identity_homography;
        geometry.inlier_count = 8;
        geometry.inlier_ratio = 1;
        geometry.hull_fraction_left = geometry.hull_fraction_right = .2;
        geometry.accepted = (a != 2);
        geometry.inliers.resize(8,1);
        for (std::size_t i = 0; i < 8; ++i) {
            const Point2d p{20. + 50 * (i % 4), 35. + 100 * (i / 4)};
            stage.matches.push_back({i,i,{p,p}});
        }
        attempt.alignment.stages.push_back(stage);
        AdaptivePairAlignment pair;
        pair.attempts.push_back(attempt);
        initial.pairs.push_back(pair);
    }
    const auto training = prepare_rotation_loop(initial);
    initial.pairs.back().attempts.clear(); // No measurable first/last match.
    const auto missing_closure = prepare_rotation_loop(initial);
    require(training.open_chain == missing_closure.open_chain && training.open_chain.size() == 5 &&
                training.pairs == missing_closure.pairs && training.matches.size() == 32 &&
                training.matches.size() == missing_closure.matches.size() &&
                training.pairs.front() == NativeGeometryPair{0,4,true} &&
                !training.adjacent_pair_geometry_accepted[2],
            "Closing pair influenced training or was dropped from native obligations");
    for (std::size_t i = 0; i < missing_closure.matches.size(); ++i) {
        const auto &a = training.matches[i], &b = missing_closure.matches[i];
        require(a.source == b.source && a.target == b.target && a.target == a.source + 1 && a.weight == b.weight &&
                    a.points.left.x == b.points.left.x && a.points.right.y == b.points.right.y,
                "Closing pair entered camera training");
    }
    initial.pairs[2].attempts.clear();
    const auto broken = prepare_rotation_loop(initial);
    require(broken.open_chain.empty(), "Missing training link produced a full open camera seed");
    const Homography first_to_last{1, 0, 12, 0, 1, 0, 0, 0, 1};
    const auto bridged = seed_rotation_loop_with_closure(broken, first_to_last);
    require(bridged.size() == 5 &&
                broken.pairs[3] == NativeGeometryPair{2, 3, true},
            "Closing-edge seed silently discarded the missing adjacent audit obligation");
    for (std::size_t i = 0; i < bridged.size(); ++i) {
        const auto p = project(bridged[i], {100, 100});
        require(p && std::abs(p->x - (i <= 2 ? 100 : 88)) < 1e-10 && std::abs(p->y - 100) < 1e-10,
                "Closing-edge seed propagated the component in the wrong direction");
    }
    initial.pairs[1].attempts.clear();
    require(seed_rotation_loop_with_closure(prepare_rotation_loop(initial), first_to_last).empty(),
            "One closing edge fabricated two missing connections");
}
void closure_camera() {
    const auto f = fixture();
    SeriesAlignment initial;
    for (const auto &image : f.images)
        initial.frames.push_back({image.width,image.height});
    for (std::size_t a = 0; a + 1 < f.images.size(); ++a) {
        SeriesEdge edge;
        edge.source = a;
        edge.target = a + 1;
        initial.edges.push_back(edge);
        AdaptiveAlignmentAttempt attempt;
        AlignmentStage stage;
        std::vector<PointPair> points;
        constexpr double focal = 140, rotation = std::numbers::pi / 4;
        // An independent pinhole calculation for the next sensor. The
        // fixture's world rotations and any closing-edge points are unused.
        for (std::size_t y = 8; y < 153; y += 11)
            for (std::size_t x = 9; x < 234; x += 7) {
                const double u = (double(x) - 120) / focal, v = (double(y) - 80) / focal;
                const auto x1 = std::cos(rotation)*u - std::sin(rotation);
                const auto depth = std::sin(rotation)*u + std::cos(rotation);
                const Point2d q{120 + focal*x1/depth, 80 + focal*v/depth};
                if (depth > 0 && q.x >= 6 && q.x <= 234 && q.y >= 6 && q.y <= 154) {
                    const PointPair p{{double(x),double(y)},q};
                    stage.matches.push_back({points.size(),points.size(),p});
                    points.push_back(p);
                }
            }
        stage.geometry = estimate_pair_geometry(points,241,161,241,161);
        require(stage.geometry.accepted, "Analytic adjacent-camera matches failed numeric geometry");
        attempt.alignment.stages.push_back(std::move(stage));
        AdaptivePairAlignment pair;
        pair.attempts.push_back(std::move(attempt));
        initial.pairs.push_back(std::move(pair));
    }
    auto training = prepare_rotation_loop(initial);
    require(training.open_chain.size()==f.images.size(), "Analytic open camera chain lost a pose");
    const auto initial_size = training.matches.size();
    add_rotation_loop_patches(training, f.images);
    require(training.matches.size() > initial_size &&
                training.patch_attempts.size() == 7 * 2 * 24 * 18,
            "Native training patch measurement discarded its planned cohort or added no evidence");
    for (const auto &attempt : training.patch_attempts) {
        const auto &o = attempt.observation;
        require(std::max(o.source,o.target) - std::min(o.source,o.target) == 1 &&
                    (!attempt.used || o.match_valid), "Closing pair entered patch training or a failed match was fitted");
    }
    const std::array seeds{training.open_chain};
    RotationCameraBundleConfig optics;
    optics.shared_normalized_focal = true;
    const auto review = review_rotation_camera_hypotheses(f.images,seeds,training.open_chain,training.pairs,
                                                          training.matches,0,{}, optics,true);
    const auto evidence = assess_rotation_loop(review);
    std::cout << review.status << " / closing pair " << evidence.closing_pair_supported
              << " / sampled horizon " << evidence.horizon_covered << '/' << evidence.horizon_samples << '\n';
    require(evidence.supported && evidence.winding==1 && review.bundle && review.bundle->converged &&
                review.bundle->parameters == 3 * (f.images.size() - 1) + 1,
            "Fitting from the open chain did not predict the withheld closing pair on original RGB");
}
void closure_reservation() {
    constexpr std::size_t width = 768, height = 576;
    RgbImage image{width, height, std::vector<std::uint8_t>(3 * width * height)};
    std::uint32_t state = 72917;
    for (auto &channel : image.pixels) {
        state = 1664525U * state + 1013904223U;
        channel = std::uint8_t(state >> 24U);
    }
    std::vector<RgbImage> originals(5, image);
    const NativePixelGrid identity{{width, height}, {width, height}};
    const auto audit = rotation_camera_native_config();
    const auto reserved = detail::native_harris_queries(image, audit);
    const auto first = std::ranges::find_if(reserved, [](const auto &p) { return p.has_value(); });
    require(first != reserved.end(), "Reservation fixture has no audit centres");
    std::vector<PointPair> candidates;
    for (std::size_t y = 16; y < height - 16; y += 16)
        for (std::size_t x = 16; x < width - 16; x += 16) {
            const Point2d point{double(x), double(y)};
            candidates.push_back({point, point});
        }
    candidates.push_back({**first, **first});
    const auto fit = prepare_rotation_closure(originals, {identity, identity}, candidates);
    require(fit.seed_inliers >= 8 && fit.reserved_matches &&
                fit.reserved_first_centres == fit.reserved_last_centres &&
                fit.descriptor_matches == candidates.size(),
            "Closure experiment failed to reserve points and recover the independent identity seed");

    const auto forbidden = [&](Point2d p) {
        return std::ranges::any_of(reserved, [&](const auto &q) {
            return q && std::abs(p.x - q->x) <= fit.reserved_radius && std::abs(p.y - q->y) <= fit.reserved_radius;
        });
    };
    for (const auto &m : fit.matches)
        require(m.source == 0 && m.target == 4 && !forbidden(m.points.left) && !forbidden(m.points.right) &&
                    std::hypot(m.points.left.x - m.points.right.x, m.points.left.y - m.points.right.y) < 1e-5,
                "Reserved native centre leaked through the closing fit");
    for (const auto &a : fit.patch_attempts)
        require(!forbidden(a.observation.source_point) && (!a.used || !forbidden(a.observation.matched)),
                "Planned photographic audit centre was reused by closure patch fitting");

    candidates.back().right = {double(width - 20), double(height - 20)};
    const auto changed = prepare_rotation_closure(originals, {identity, identity}, candidates);
    require(changed.matches.size() == fit.matches.size() && changed.seed_inliers == fit.seed_inliers,
            "An excluded observation changed the closure fit");
    for (std::size_t i = 0; i < fit.matches.size(); ++i) {
        const auto &a = fit.matches[i].points;
        const auto &b = changed.matches[i].points;
        require(a.left.x == b.left.x && a.left.y == b.left.y && a.right.x == b.right.x && a.right.y == b.right.y,
                "Changing an audit-reserved point affected a fitted observation");
    }
}

void native_anchors() {
    constexpr std::size_t width=768,height=576;
    RgbImage image{width,height,std::vector<std::uint8_t>(3*width*height)};
    std::uint32_t state=12371;
    for (auto &channel : image.pixels) {
        state=1664525U*state+1013904223U;
        channel=std::uint8_t(state>>24U);
    }
    const std::vector<RgbImage> originals(5,image);
    RotationLoopTraining training;
    training.adjacent_inliers.resize(4);
    const auto config=rotation_camera_native_config();
    const auto centres=detail::native_harris_queries(image,config);
    const auto reserved=std::ranges::find_if(centres,[](const auto &p){return p.has_value();});
    require(reserved!=centres.end(),"Native fitting fixture lacks audit points");
    // The last row is not a descriptor anchor at all. This test exercises
    // the same preexisting audit reservations and source bookkeeping as the CLI.
    training.matches.push_back({0,1,{**reserved,**reserved},.5});
    for (std::size_t y=32;y<height-32;y+=31)
        for (std::size_t x=32;x<width-32;x+=37)
            training.matches.push_back({0,1,{{double(x),double(y)},{x+1.25,y-.75}},.5});
    training.adjacent_inliers[0]=training.matches.size();
    training.matches.push_back({0,1,{{433,287},{434.5,287}},.5});
    const auto original=training.matches;
    const std::vector<Homography> seed(5,identity_homography);
    refine_rotation_loop_anchors(training,originals,seed);
    require(training.anchor_updates.size()==original.size()-1 && training.matches.size()==original.size() &&
                training.anchor_updates.front().status=="audit_neighbourhood_reserved",
            "Original anchor refinement consumed a reserved query or changed the fitting cohort");
    std::size_t used=0;
    for (std::size_t i=0;i<original.size();++i) {
        const auto &before=original[i],&after=training.matches[i];
        require(before.source==after.source && before.target==after.target && before.weight==after.weight &&
                    before.points.left.x==after.points.left.x && before.points.left.y==after.points.left.y,
                "Anchor refinement changed a source position, pair or weight");
        if (i<training.anchor_updates.size() && training.anchor_updates[i].used) {
            ++used;
            require(i!=0 && std::hypot(after.points.right.x-before.points.left.x,
                                       after.points.right.y-before.points.left.y)<1e-6,
                    "Native update missed the independent exact correspondence");
        } else {
            require(before.points.right.x==after.points.right.x && before.points.right.y==after.points.right.y,
                    "Refused or unrelated fitting row was changed");
        }
    }
    require(used>10,"Native fixture could not correct working-grid bias");
    training.matches.push_back({0,4,{{400,300},{401,300}},.5});
    training.matches.push_back({0,4,{{410,300},{410,300}},.5});
    const NativePixelGrid half{{width,height},{width/2,height/2}};
    const std::vector<NativePixelGrid> grids(5,half);
    const auto scaled=weight_working_rotation_anchors(training,grids,2,1);
    require(scaled.size()==training.adjacent_inliers[0]-used+1,
            "Wrong number of coarse anchors received grid-dependent uncertainty");
    for (const auto &row : scaled) {
        require(row.multiplier==.25 && training.matches[row.row].weight==.125 &&
                    (row.row==training.matches.size()-2 ||
                     (row.row<training.anchor_updates.size() && !training.anchor_updates[row.row].used)),
                "A native observation was downweighted or a half-resolution variance was incorrect");
    }
    require(training.matches.back().weight==.5 && training.matches[original.size()-1].weight==.5,
            "A native fitting row lost its original precision");
    std::cout<<"corrected "<<used<<" biased descriptor anchors on exact source pixels\n";
}
NativeImageGeometryAudit audited(const Fixture &f, std::span<const RotationCamera> cameras,
                                 std::span<const Homography> poses, std::span<const NativeGeometryPair> pairs,
                                 const std::function<void(std::size_t, std::size_t)> &progress = {}) {
    return audit_native_image_geometry(f.images, poses, pairs, rotation_camera_native_config(), progress, {},
                                       {}, f.poses, cameras);
}
template <class F> void rejects(F call) {
    bool failed = false;
    try {
        call();
    } catch (const std::exception &) {
        failed = true;
    }
    require(failed, "Invalid/stale camera-domain context was accepted");
}
void required() {
    auto f = fixture();
    for (auto &p : f.pairs)
        if (p.first == 0 && p.second == 4)
            p.required = true;
    const auto a = audited(f, f.cameras, f.poses, f.pairs);
    require(a.processing_completed && !a.image_alignment_supported && a.required_graph_connected,
            "An impossible mandatory camera link was waived, or genuine ring connectivity was lost");
    const auto p = std::find_if(a.pairs.begin(), a.pairs.end(),
                                [](const auto &p) { return p.first == 0 && p.second == 4; });
    require(p != a.pairs.end() && p->required && !p->supported && p->eligible == 0 && p->matched == 0,
            "Required antipodal link gained a fabricated image comparison");
}
void binding() {
    const auto f = fixture();
    auto cameras = f.cameras;
    cameras[1] = increment_rotation_camera(cameras[1], {.01, 0, 0}, 0);
    rejects([&] { (void)audited(f, cameras, f.poses, f.pairs); });
    auto poses = f.poses;
    poses[1][2] += .125;
    rejects([&] { (void)audited(f, f.cameras, poses, f.pairs); });
    cameras = f.cameras;
    rejects([&] {
        (void)audited(f, cameras, f.poses, f.pairs, [&](auto done, auto) {
            if (done == 1)
                cameras[1] = increment_rotation_camera(cameras[1], {.01, 0, 0}, 0);
        });
    });
    const Homography chart{1, .02, 50, .01, 1, -37, .0003, -.0002, 1};
    poses.clear();
    for (std::size_t i = 0; i < f.poses.size(); ++i) {
        auto h = *multiply_homographies(chart, f.poses[i]);
        for (auto &v : h)
            v *= i % 2 ? -1e50 : 1e-50;
        poses.push_back(h);
    }
    require(rotation_camera_pose_context_matches(f.cameras, poses),
            "Valid common chart and homogeneous gauges changed camera binding");
    const auto a = audited(f, f.cameras, poses, f.pairs);
    require(a.source_cameras == f.cameras, "Native audit did not own the actual source camera snapshots");
}
void statistics() {
    const auto f = fixture();
    const auto physical = audited(f, f.cameras, f.poses, f.pairs), plane = audited(f, {}, f.poses, f.pairs);
    require(physical.observations.size() == plane.observations.size(),
            "Physical domain erased planned source queries");
    std::size_t old_behind = 0;
    for (std::size_t i = 0; i < physical.observations.size(); ++i) {
        const auto &a = physical.observations[i], &b = plane.observations[i];
        require(a.source_point.x == b.source_point.x && a.source_point.y == b.source_point.y &&
                    a.source_stddev == b.source_stddev && a.corner_fraction == b.corner_fraction,
                "Camera visibility changed source-only query selection or frozen statistics");
        const auto visible = [&](const auto &o) {
            const auto ray = f.cameras[o.source].original_direction(o.source_point);
            return ray && f.cameras[o.target].original_coordinate(*ray).has_value();
        };
        if (a.eligible)
            require(visible(a), "An acquired camera patch centre is physically invisible");
        old_behind += b.eligible && !visible(b);
    }
    require(old_behind > 0, "Control did not expose the old homography-only visibility error");
    std::cout << "All source statistics unchanged; image-plane-only impossible eligible queries "
              << old_behind << '\n';
}
void guard() {
    const auto f = fixture();
    const auto before = audited(f, f.cameras, f.poses, f.pairs);
    std::vector<Homography> poses;
    const Homography chart{1, .02, 50, .01, 1, -37, .0003, -.0002, 1};
    for (const auto &h : f.poses)
        poses.push_back(*multiply_homographies(chart, h));
    auto after = audited(f, f.cameras, poses, f.pairs);
    const auto result = assess_native_refinement(before, after);
    require(result.nonregressing && result.frozen_targets_nonregressing && !result.material_gain &&
                !result.points.empty(),
            "The frozen guard mistook a chart representation change for a physical camera update");
    for (const auto &p : result.points)
        require(p.error_before == p.error_after,
                "Frozen guard evaluated H proxies instead of the actual camera maps");
    after.source_cameras[1] = increment_rotation_camera(after.source_cameras[1], {.01, 0, 0}, 0);
    rejects([&] { (void)assess_native_refinement(before, after); });
}
void sensor_refinement() {
    const auto f = fixture();
    auto cameras = f.cameras;
    for (const auto i : {4u, 5u})
        cameras[i] = RotationCamera(cameras[i].intrinsics(), cameras[i].camera_to_world(), i == 4 ? -.05 : .1);
    std::vector<CoupledDeformationFrame> frames;
    for (std::size_t i = 0; i < cameras.size(); ++i)
        frames.push_back({241, 161, f.poses[i], {}, i != 5, cameras[i].division_coefficient()});

    const Point2d centre{7.5 / 32, 12.5 / 24};
    const Point2d coefficient{.014, -.012};
    constexpr double radius = .125;
    const auto reference_warp = [&](Point2d p) {
        const long double u = (p.x + .5L) / 241, v = (p.y + .5L) / 161;
        const auto r = std::hypot(u - centre.x, v - centre.y) / radius;
        const auto remaining = std::max(0.L, 1 - r);
        const auto kernel = std::pow(remaining, 4) * (4 * r + 1);
        return Point2d{double(p.x + 241 * coefficient.x * kernel), double(p.y + 161 * coefficient.y * kernel)};
    };
    const auto reference_pair = [&](Point2d p) {
        return verification::reference_camera_projection(cameras[5], cameras[4], reference_warp(p));
    };
    std::vector<CoupledDeformationObservation> fitting;
    for (int y = 55; y <= 111; y += 4)
        for (int x = 33; x <= 81; x += 4) {
            const Point2d p{double(x), double(y)};
            fitting.push_back({5, 4, p, reference_pair(p)});
        }
    CoupledDeformationConfig config;
    config.new_field_radius = radius;
    const auto fit = refine_coupled_deformations(frames, fitting, 0, config, {}, cameras);
    require(fit.available && fit.fitting_residuals.size() == fitting.size() && fit.proposed_poses == f.poses &&
                fit.proposed[5] && certify_rotation_sensor_field(*fit.proposed[5]),
            "Physical local fitting failed to recover a certified field behind the global reference camera");
    const auto &field = *fit.proposed[5];
    double old_squared = 0, new_squared = 0;
    std::size_t held_out = 0;
    for (double y = 57.3; y < 111; y += 5)
        for (double x = 35.7; x < 80; x += 5) {
            const Point2d p{x, y};
            const auto q = reference_pair(p);
            const auto rigid = map_rotation_sensor_pair(cameras[5], cameras[4], nullptr, nullptr, p, 64);
            const auto proposed = map_rotation_sensor_pair(cameras[5], cameras[4], &field, nullptr, p, 64);
            require(rigid && proposed, "Held-out physical observation became unobservable");
            const auto inverse = map_rotation_sensor_pair(cameras[4], cameras[5], nullptr, &field, *proposed, 64);
            require(inverse && std::hypot(inverse->x - x, inverse->y - y) < 1e-7,
                    "Deformed camera ray did not invert back to the same acquired pixel");
            old_squared += std::pow(rigid->x - q.x, 2) + std::pow(rigid->y - q.y, 2);
            new_squared += std::pow(proposed->x - q.x, 2) + std::pow(proposed->y - q.y, 2);
            ++held_out;
        }
    require(std::sqrt(new_squared / held_out) < .06 && new_squared < old_squared / 100,
            "Recovered field did not improve independent subpixel sensor correspondences");
    for (const Point2d p : {Point2d{-.5, 82}, Point2d{240.5, 82}, Point2d{56, -.5}, Point2d{56, 160.5}}) {
        const auto q = deform_image_coordinate(&field, 241, 161, p);
        require(q.x == p.x && q.y == p.y, "Physical sensor field moved an acquired aperture border");
    }
    const Point2d p{centre.x * 241 - .5, centre.y * 161 - .5};
    bool unproved = false;
    require(!map_rotation_sensor_pair(cameras[5], cameras[0], &field, nullptr, p, 64, &unproved) && !unproved,
            "The field classified an invisible ray as a numerical inverse failure");
    require(!map_rotation_sensor_pair(cameras[4], cameras[5], nullptr, &field, reference_pair(p), 1, &unproved) &&
                unproved, "An exhausted sensor inverse was classified as missing acquisition");

    // These original frames contain no sensor warp. The same audit and
    // frozen target guard must see a field that worsens their geometry.
    const std::vector<NativeGeometryPair> pairs{{4, 5, true}};
    const auto native_config = rotation_camera_native_config();
    const auto base = audited(f, f.cameras, f.poses, pairs);
    std::vector<std::optional<LocalDeformation>> fields(cameras.size());
    fields[5] = field;
    const auto changed = audit_native_image_geometry(f.images, f.poses, pairs, native_config, {},
                                                    fields, {}, f.poses, f.cameras);
    const auto frozen = assess_native_refinement(base, changed);
    require(!frozen.nonregressing && !frozen.points.empty() && frozen.newly_exceeded_frozen_points > 0,
            "Frozen audit did not detect an unjustified field on the rigid analytic image fixture");
    const auto root = fs::temp_directory_path() /
                      ("panorama-sensor-map-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    write_native_image_geometry(root, f.images, f.poses, changed, native_config, true);
    require(fs::exists(root / "source-cameras.csv") && fs::exists(root / "deformation-coefficients.csv"),
            "Sensor review omitted a source-map snapshot");
    auto crossing = field;
    crossing.centres[0].x = .02;
    require(certify_local_deformation(crossing) && !certify_rotation_sensor_field(crossing),
            "Global injectivity alone unexpectedly proved aperture-boundary identity");
    fields[5] = std::move(crossing);
    rejects([&] {
        (void)audit_native_image_geometry(f.images, f.poses, pairs, native_config, {}, fields, {}, f.poses, f.cameras);
    });
    fs::remove_all(root);
    std::cout << "Held-out RMS " << std::sqrt(old_squared / held_out) << " -> "
              << std::sqrt(new_squared / held_out) << " px, " << held_out << " points\n";
}
void point_reference(const fs::path &output) {
    require(!output.empty() && !fs::exists(output), "Point-camera oracle needs a new explicit output");
    const auto f = fixture();
    NativeImageGeometryConfig config;
    const auto audit =
        audit_native_image_geometry(f.images, f.poses, f.pairs, config, {}, {}, {}, {}, f.cameras);
    write_native_image_geometry(output, f.images, f.poses, audit, config, false);
    fs::create_directories(output / "input");
    std::ofstream inputs(output / "inputs.csv");
    inputs << "frame,original_path,sha256\n";
    for (std::size_t i = 0; i < f.images.size(); ++i) {
        const auto path = fs::absolute(output / "input" / ("F" + std::to_string(i) + ".png"));
        write_rgb_png(path, f.images[i]);
        inputs << i << ',' << quote(path.string()) << ',' << verification::file_sha256(path) << '\n';
    }
    finish(inputs);
    std::ofstream provenance(output / "control-provenance.json");
    provenance
        << "{\"analytic_world_radiance_control\":true,\"independently_captured_photographs\":false,\"known_"
           "control_poses_supplied\":true,\"sampling\":\"point\",\"query_placement\":\"grid_centres\","
           "\"independent_oracle_scope\":\"raw_rgb_patch_distances_projections_and_aggregate_gates\"}\n";
    finish(provenance);
    std::cout << "Point-camera audit for independent raw-RGB oracle " << output << std::endl;
}
void writer() {
    const auto f = fixture();
    const auto audit = audited(f, f.cameras, f.poses, f.pairs);
    const auto root = fs::temp_directory_path() /
                      ("panorama-camera-snapshot-" +
                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    write_native_image_geometry(root, f.images, f.poses, audit, rotation_camera_native_config(), false);
    const auto rows = csv(root / "source-cameras.csv", 17);
    require(rows.size() == 8, "Native writer omitted camera source snapshots");
    for (std::size_t i = 0; i < rows.size(); ++i) {
        require(index(rows[i][0]) == i && rows[i][1] == std::to_string(audit.original_fingerprints[i]),
                "Serialized camera source identity differs");
        for (unsigned j = 0; j < 9; ++j)
            require(number(rows[i][j + 8]) == f.cameras[i].camera_to_world()[j],
                    "Native writer changed actual camera orientation");
    }
    auto changed = audit;
    changed.source_cameras[0] = increment_rotation_camera(changed.source_cameras[0], {.01, 0, 0}, 0);
    rejects([&] {
        write_native_image_geometry(root / "stale-must-not-exist", f.images, f.poses, changed,
                                    rotation_camera_native_config(), false);
    });
    require(!fs::exists(root / "stale-must-not-exist"), "Rejected camera snapshot created an output");
    changed = audit;
    const auto &first = changed.source_cameras[0];
    changed.source_cameras[0] = RotationCamera(first.intrinsics(), first.camera_to_world(), .1);
    require(rotation_camera_pose_context_matches(changed.source_cameras, f.poses),
            "Lens-only stale control accidentally changed the ideal projective chart");
    rejects([&] {
        write_native_image_geometry(root / "stale-lens-must-not-exist", f.images, f.poses, changed,
                                    rotation_camera_native_config(), false);
    });
    rejects([&] { (void)assess_native_refinement(audit, changed); });
    require(!fs::exists(root / "stale-lens-must-not-exist"), "Stale lens snapshot created an output");
    fs::remove_all(root);
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 2 || argc == 4, "Supply camera-domain test and optional --output NEW_DIRECTORY");
        const std::string_view name(argv[1]);
        const auto output = argc == 4 ? fs::weakly_canonical(argv[3]) : fs::path{};
        if (argc == 4)
            require(std::string_view(argv[2]) == "--output" && !fs::exists(output),
                    "Circle output must be new");
        if (name == "ring")
            ring(output);
        else if (name == "required")
            required();
        else if (name == "binding")
            binding();
        else if (name == "statistics")
            statistics();
        else if (name == "guard")
            guard();
        else if (name == "sensor_refinement")
            sensor_refinement();
        else if (name == "writer")
            writer();
        else if (name == "query_completion")
            query_completion();
        else if (name == "closure_holdout")
            closure_holdout();
        else if (name == "closure_camera")
            closure_camera();
        else if (name == "closure_reservation")
            closure_reservation();
        else if (name == "native_anchors")
            native_anchors();
        else if (name == "point_reference")
            point_reference(output);
        else
            throw std::invalid_argument("Unknown camera-domain test");
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
