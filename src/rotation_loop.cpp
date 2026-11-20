#include "panorama/rotation_loop.hpp"
#include "panorama/spherical_coverage.hpp"
#include "panorama/detail/native_descriptor_filter.hpp"
#include "panorama/detail/native_harris_queries.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace panorama {
namespace {
double reserved_audit_radius(const NativeImageGeometryConfig &config) {
    return config.patch_radius + detail::native_descriptor_filter_radius + config.search_radius;
}

bool near_audit_centre(Point2d p, std::span<const std::optional<Point2d>> centres, double radius) {
    return std::ranges::any_of(centres, [&](const auto &q) {
        return q && std::max(std::abs(p.x-q->x), std::abs(p.y-q->y)) <= radius;
    });
}

std::vector<Point2d> loop_patch_grid(const RgbImage &image, const NativeImageGeometryConfig &config) {
    std::vector<Point2d> points;
    points.reserve(config.columns * config.rows);
    for (std::size_t y = 0; y < config.rows; ++y)
        for (std::size_t x = 0; x < config.columns; ++x)
            points.push_back({double(x + 1) * (image.width - 1) / (config.columns + 1),
                              double(y + 1) * (image.height - 1) / (config.rows + 1)});
    return points;
}
} // namespace
RotationLoopTraining prepare_rotation_loop(const SeriesAlignment &initial) {
    const auto count = initial.frames.size();
    if (count < 5 || count > 15 || initial.edges.size() != initial.pairs.size())
        throw std::invalid_argument("Invalid ordered rotation loop input");
    RotationLoopTraining out;
    out.open_chain.push_back(identity_homography);
    out.pairs.push_back({0, count - 1, true});
    bool connected = true;
    for (std::size_t frame = 0; frame + 1 < count; ++frame) {
        out.pairs.push_back({frame, frame + 1, true});
        const auto edge = std::find_if(initial.edges.begin(), initial.edges.end(), [&](const SeriesEdge &e) {
            return e.source == frame && e.target == frame + 1;
        });
        if (edge == initial.edges.end())
            throw std::invalid_argument("Missing successive source pair");
        const auto &attempts = initial.pairs[edge - initial.edges.begin()].attempts;
        const AlignmentStage *candidate = nullptr;
        for (const auto &attempt : attempts) {
            const auto &stage = attempt.alignment.stages.at(attempt.alignment.final_stage);
            const auto &geometry = stage.geometry;
            const auto &policy = attempt.config.geometry;
            const bool has_support = geometry.inlier_count >= policy.minimum_inliers &&
                geometry.inlier_ratio >= policy.minimum_inlier_ratio &&
                std::min(geometry.hull_fraction_left, geometry.hull_fraction_right) >= policy.minimum_hull_fraction;
            // Competing motion and off-image extrapolation still forbid
            // accepting the pair homography. Supported correspondences can
            // generate a camera hypothesis for a separate original RGB audit.
            if (has_support && geometry.candidate &&
                (!candidate || (geometry.accepted && !candidate->geometry.accepted) ||
                 (geometry.accepted == candidate->geometry.accepted &&
                  (geometry.inlier_count > candidate->geometry.inlier_count ||
                   (geometry.inlier_count == candidate->geometry.inlier_count &&
                    geometry.p95_error < candidate->geometry.p95_error)))))
                candidate = &stage;
        }
        out.adjacent_inliers.push_back(candidate ? candidate->geometry.inlier_count : 0);
        out.adjacent_pair_geometry_accepted.push_back(candidate && candidate->geometry.accepted);
        out.adjacent_first_to_second.push_back(candidate ? candidate->geometry.candidate : std::nullopt);
        if (!candidate) {
            connected = false;
            continue;
        }
        const auto &geometry = candidate->geometry;
        if (geometry.inliers.size() != candidate->matches.size() || !geometry.inlier_count)
            throw std::invalid_argument("Invalid ordered loop correspondence pool");
        const auto weight = 1 / std::sqrt(double(geometry.inlier_count));
        for (std::size_t j = 0; j < candidate->matches.size(); ++j)
            if (geometry.inliers[j])
                out.matches.push_back({frame, frame + 1, candidate->matches[j].points, weight});
        if (connected) {
            const auto inverse = invert_homography(*geometry.candidate);
            const auto pose = inverse ? multiply_homographies(out.open_chain.back(), *inverse) : std::nullopt;
            if (pose)
                out.open_chain.push_back(*pose);
            else
                connected = false;
        }
    }
    if (!connected)
        out.open_chain.clear();
    return out;
}

RotationLoopTraining match_rotation_loop(
    std::span<const RgbImage> working, const AdaptiveAlignmentConfig &config,
    const std::function<void(std::size_t, std::size_t)> &progress) {
    if (working.size() < 5 || working.size() > 15)
        throw std::invalid_argument("Ordered rotation loop requires 5..15 working frames");
    SeriesAlignment initial;
    for (const auto &image : working)
        initial.frames.push_back({image.width, image.height});
    for (std::size_t i = 0; i + 1 < working.size(); ++i) {
        SeriesEdge edge;
        edge.source = i;
        edge.target = i + 1;
        initial.edges.push_back(std::move(edge));
        initial.pairs.push_back(align_pair_adaptive(working[i], working[i + 1], config));
        if (progress)
            progress(i + 1, working.size() - 1);
    }
    return prepare_rotation_loop(initial);
}

void add_rotation_loop_patches(RotationLoopTraining &training, std::span<const RgbImage> originals,
                               const std::function<void(std::size_t, std::size_t)> &progress,
                               std::span<const Homography> seed) {
    if (seed.empty())
        seed = training.open_chain;
    const auto count = originals.size();
    if (count < 5 || count > 15 || seed.size() != count ||
        training.adjacent_inliers.size() != count - 1 || !training.patch_attempts.empty() ||
        std::any_of(training.matches.begin(), training.matches.end(), [&](const SeriesFitMatch &match) {
            return match.source >= count - 1 || match.target != match.source + 1;
        }))
        throw std::invalid_argument("Invalid open-chain patch training context");

    auto config = rotation_camera_native_config();
    config.query_placement = NativeQueryPlacement::grid_centres;
    const auto alias_radius = RotationCameraSelectionConfig{}.grouping_radius;
    for (std::size_t first = 0; first + 1 < count; ++first) {
        const auto second = first + 1;
        if (!training.adjacent_inliers[first]) {
            // There is no independently supported seed for this pair. It
            // stays mandatory in the later native audit.
            if (progress)
                progress(second, count - 1);
            continue;
        }
        const auto inverse = invert_homography(seed[second]);
        const auto forward = inverse ? multiply_homographies(*inverse, seed[first]) : std::nullopt;
        const auto backward = forward ? invert_homography(*forward) : std::nullopt;
        if (!backward)
            throw std::invalid_argument("Adjacent patch seed is singular");
        const auto weight = 1 / std::sqrt(double(training.adjacent_inliers[first]));
        const auto near = [alias_radius](Point2d a, Point2d b) {
            return std::hypot(a.x - b.x, a.y - b.y) <= alias_radius;
        };
        for (bool reverse : {false, true}) {
            const auto from = reverse ? second : first;
            const auto to = reverse ? first : second;
            const auto &image = originals[from];
            const auto points = loop_patch_grid(image, config);
            auto observed = measure_native_pair_points(image, originals[to], reverse ? *backward : *forward,
                                                       points, config);
            for (auto &o : observed) {
                o.pair = first;
                o.source = from;
                o.target = to;
                o.reverse = reverse;
                const PointPair m = reverse ? PointPair{o.matched, o.source_point} : PointPair{o.source_point, o.matched};
                const bool used = o.match_valid && std::none_of(training.matches.begin(), training.matches.end(),
                    [&](const SeriesFitMatch &candidate) {
                        return candidate.source == first && candidate.target == second &&
                               (near(candidate.points.left, m.left) || near(candidate.points.right, m.right));
                    });
                if (used)
                    training.matches.push_back({first, second, m, weight});
                training.patch_attempts.push_back({std::move(o), used});
            }
        }
        if (progress)
            progress(second, count - 1);
    }
}

void refine_rotation_loop_anchors(RotationLoopTraining &training, std::span<const RgbImage> originals,
                                  std::span<const Homography> seed) {
    const auto count = originals.size();
    if (count<5 || count>15 || seed.size()!=count || training.adjacent_inliers.size()!=count-1 ||
        !training.anchor_updates.empty())
        throw std::invalid_argument("Invalid rotation loop anchor refinement context");
    auto config = rotation_camera_native_config();
    std::vector<std::vector<std::optional<Point2d>>> reservations;
    for (const auto &image : originals)
        reservations.push_back(detail::native_harris_queries(image, config));
    const auto radius = reserved_audit_radius(config);
    config.query_placement = NativeQueryPlacement::grid_centres;
    const auto reserved = [&](std::size_t frame, Point2d p) {
        return near_audit_centre(p, reservations[frame], radius);
    };

    std::size_t start = 0;
    for (std::size_t a=0;a+1<count;++a) {
        const auto n = training.adjacent_inliers[a];
        const auto b = a+1;
        if (n>4096 || n>training.matches.size()-start)
            throw std::invalid_argument("Missing original descriptor anchors");
        std::vector<Point2d> queries;
        std::vector<std::size_t> selected;
        for (std::size_t i=0;i<n;++i) {
            const auto row = start+i;
            const auto &m = training.matches[row];
            if (m.source!=a || m.target!=b)
                throw std::invalid_argument("Descriptor anchor row lost its original pair");
            const bool holdout = reserved(a,m.points.left) || reserved(b,m.points.right);
            if (!holdout) {
                queries.push_back(m.points.left);
                selected.push_back(training.anchor_updates.size());
            }
            training.anchor_updates.push_back({row,m.points.right,m.points.right,-1,-1,
                                                holdout?"audit_neighbourhood_reserved":"not_measured",false});
        }
        start+=n;
        if (queries.empty())
            continue;
        const auto inverse = invert_homography(seed[b]);
        const auto relative = inverse ? multiply_homographies(*inverse,seed[a]) : std::nullopt;
        if (!relative)
            throw std::invalid_argument("Descriptor anchor has a singular seed");
        const auto measured = measure_native_pair_points(originals[a],originals[b],*relative,queries,config);
        if (measured.size()!=selected.size())
            throw std::logic_error("Original RGB measurement lost anchor queries");
        for (std::size_t i=0;i<selected.size();++i) {
            auto &decision = training.anchor_updates[selected[i]];
            const auto &obs = measured[i];
            decision.patch_distance=obs.best_distance;
            decision.roundtrip=obs.roundtrip;
            if (!obs.match_valid) {
                decision.status=obs.status;
                continue;
            }
            decision.measured_target=obs.matched;
            if (reserved(b,obs.matched)) {
                decision.status="measured_target_in_audit_neighbourhood";
                continue;
            }
            if (std::max(std::abs(obs.matched.x-decision.old_target.x),
                         std::abs(obs.matched.y-decision.old_target.y))>config.search_radius) {
                decision.status="measured_target_outside_anchor_search";
                continue;
            }
            decision.status="fitting_target_refined_from_original_rgb";
            decision.used=true;
            training.matches[decision.row].points.right=obs.matched;
        }
    }
}

std::vector<RotationAnchorWeight> weight_working_rotation_anchors(RotationLoopTraining &training,
    std::span<const NativePixelGrid> grids, std::size_t closure_rows, std::size_t closure_descriptor_rows) {
    if (grids.size()<5 || grids.size()>15 || training.adjacent_inliers.size()+1!=grids.size() ||
        closure_rows>training.matches.size() || closure_descriptor_rows>closure_rows)
        throw std::invalid_argument("Invalid working-pixel uncertainty context");
    std::size_t adjacent=0;
    for (auto n : training.adjacent_inliers) {
        if (n>training.matches.size()-closure_rows-adjacent)
            throw std::invalid_argument("Working descriptor cohort exceeds stored rows");
        adjacent+=n;
    }
    if (!training.anchor_updates.empty() && training.anchor_updates.size()!=adjacent)
        throw std::invalid_argument("Native anchor replacement ledger is incomplete");
    std::vector<double> variance;
    for (const auto &g : grids) {
        const auto transform=working_to_native_grid(g);
        variance.push_back(transform[0]*transform[0]+transform[4]*transform[4]);
    }
    std::vector<RotationAnchorWeight> scaled;
    const auto apply = [&](std::size_t row) {
        auto &m=training.matches[row];
        // The common 1/12 from uniform rounding error cancels in the ratio.
        // Two native pixels each contribute one variance term per axis.
        const double multiplier=4/(variance.at(m.source)+variance.at(m.target));
        if (multiplier<1) {
            m.weight*=multiplier;
            scaled.push_back({row,multiplier});
        }
    };
    for (std::size_t i=0;i<adjacent;++i) {
        if (!training.anchor_updates.empty() && training.anchor_updates[i].row!=i)
            throw std::invalid_argument("Native anchor replacement ledger lost its row identity");
        if (training.anchor_updates.empty() || !training.anchor_updates[i].used)
            apply(i);
    }
    const auto closing=training.matches.size()-closure_rows;
    for (std::size_t i=0;i<closure_descriptor_rows;++i)
        apply(closing+i);
    return scaled;
}

std::vector<PointPair> match_rotation_closure(const RgbImage &first, const RgbImage &last,
                                              const AlignmentConfig &config) {
    const auto a = extract_oriented_features(to_grayscale(first), config.features);
    const auto b = extract_oriented_features(to_grayscale(last), config.features);
    const auto matches = match_oriented_features(a, b, config.descriptors);
    std::vector<PointPair> points;
    points.reserve(matches.matches.size());
    for (const auto &match : matches.matches) {
        const auto &p = a.descriptors[match.left_descriptor];
        const auto &q = b.descriptors[match.right_descriptor];
        points.push_back({{p.x, p.y}, {q.x, q.y}});
    }
    return points;
}

RotationClosureTraining prepare_rotation_closure(
    std::span<const RgbImage> originals, const std::array<NativePixelGrid, 2> &grids,
    std::span<const PointPair> working_matches, const GeometryConfig &geometry) {
    if (originals.size() < 5 || originals.size() > 15 || working_matches.size() > 4096)
        throw std::invalid_argument("Invalid closed-loop fitting context");
    const auto last = originals.size() - 1;
    const auto &first_image = originals.front();
    const auto &last_image = originals.back();
    RotationClosureTraining out;
    out.descriptor_matches = working_matches.size();
    if (first_image.width != grids[0].original.width || first_image.height != grids[0].original.height ||
        last_image.width != grids[1].original.width || last_image.height != grids[1].original.height)
        throw std::invalid_argument("Closing pair original and working grids differ");
    if (working_matches.size() < geometry.minimum_inliers)
        return out;

    auto config = rotation_camera_native_config();
    const auto reserved_first = detail::native_harris_queries(first_image, config);
    const auto reserved_last = detail::native_harris_queries(last_image, config);
    const auto has_point = [](const auto &value) { return value.has_value(); };
    out.reserved_first_centres = std::ranges::count_if(reserved_first, has_point);
    out.reserved_last_centres = std::ranges::count_if(reserved_last, has_point);
    // Fixed exclusion around planned centres. This is a centre-separation
    // rule, not a claim that every warped filter footprint is disjoint.
    out.reserved_radius = reserved_audit_radius(config);
    const auto reserved = [&](Point2d point, bool far_endpoint) {
        const auto &centres = far_endpoint ? reserved_last : reserved_first;
        return near_audit_centre(point, centres, out.reserved_radius);
    };
    const auto lift_first = working_to_native_grid(grids[0]);
    const auto lift_last = working_to_native_grid(grids[1]);
    std::vector<PointPair> working, lifted;
    for (const auto &match : working_matches) {
        const auto a = project(lift_first, match.left), b = project(lift_last, match.right);
        if (!a || !b)
            throw std::invalid_argument("Cannot lift closing correspondence");
        if (reserved(*a, false) || reserved(*b, true)) {
            ++out.reserved_matches;
            continue;
        }
        working.push_back(match);
        lifted.push_back({*a, *b});
    }
    if (working.size() < geometry.minimum_inliers)
        return out;
    const auto seed = estimate_pair_geometry(working, grids[0].working.width, grids[0].working.height,
                                             grids[1].working.width, grids[1].working.height, geometry);
    if (!seed.accepted || !seed.candidate)
        return out;
    out.seed_inliers = seed.inlier_count;
    out.first_to_last_working = seed.candidate;
    const auto working_target = multiply_homographies(*seed.candidate, native_to_working_grid(grids[0]));
    const auto forward = working_target ? multiply_homographies(lift_last, *working_target) : std::nullopt;
    const auto backward = forward ? invert_homography(*forward) : std::nullopt;
    if (!backward)
        throw std::logic_error("Closing pair seed lift is singular");
    const auto weight = 1 / std::sqrt(double(seed.inlier_count));
    for (std::size_t i = 0; i < lifted.size(); ++i)
        if (seed.inliers[i])
            out.matches.push_back({0, last, lifted[i], weight});

    config.query_placement = NativeQueryPlacement::grid_centres;
    const auto alias = RotationCameraSelectionConfig{}.grouping_radius;
    const auto near = [alias](Point2d a, Point2d b) { return std::hypot(a.x - b.x, a.y - b.y) <= alias; };
    for (bool reverse : {false, true}) {
        const auto &source = reverse ? last_image : first_image;
        const auto &target = reverse ? first_image : last_image;
        auto points = loop_patch_grid(source, config);
        std::erase_if(points, [&](auto p) { return reserved(p, reverse); });
        if (points.empty())
            continue;
        auto measured = measure_native_pair_points(source, target, reverse ? *backward : *forward, points, config);
        for (auto &o : measured) {
            o.source = reverse ? last : 0;
            o.target = reverse ? 0 : last;
            o.reverse = reverse;
            const PointPair p = reverse ? PointPair{o.matched, o.source_point} : PointPair{o.source_point, o.matched};
            const bool used = o.match_valid && !reserved(o.matched, !reverse) &&
                std::ranges::none_of(out.matches, [&](const SeriesFitMatch &m) {
                    return near(m.points.left, p.left) || near(m.points.right, p.right);
                });
            if (used)
                out.matches.push_back({0, last, p, weight});
            out.patch_attempts.push_back({std::move(o), used});
        }
    }
    return out;
}

std::vector<Homography> seed_rotation_loop_with_closure(const RotationLoopTraining &training,
                                                        const Homography &first_to_last) {
    const auto &maps = training.adjacent_first_to_second;
    if (maps.size() < 4 || maps.size() >= 15 || training.pairs.size() != maps.size() + 1)
        throw std::invalid_argument("Invalid ordered loop seed graph");
    const auto missing = [](const auto &edge) { return !edge.has_value(); };
    if (std::ranges::count_if(maps, missing) != 1)
        return {};
    const auto gap = std::ranges::find_if(maps, missing) - maps.begin();
    const auto last = invert_homography(first_to_last);
    if (!last)
        return {};

    // The two components are reconnected in the first camera's chart.
    std::vector<Homography> poses(maps.size() + 1);
    poses.front() = identity_homography;
    poses.back() = *last;
    for (std::size_t i = 0; i < std::size_t(gap); ++i) {
        const auto back = invert_homography(*maps[i]);
        const auto pose = back ? multiply_homographies(poses[i], *back) : std::nullopt;
        if (!pose)
            return {};
        poses[i + 1] = *pose;
    }
    for (std::size_t i = maps.size(); i > std::size_t(gap) + 1; --i) {
        const auto pose = multiply_homographies(poses[i], *maps[i - 1]);
        if (!pose)
            return {};
        poses[i - 1] = *pose;
    }
    return poses;
}

RotationLoopEvidence assess_rotation_loop(const RotationCameraImageReview &review) {
    RotationLoopEvidence out;
    const auto cameras = selected_rotation_cameras(review);
    const auto &audit = review.native;
    if (!review.completed || !audit.processing_completed || cameras.size() < 5 ||
        review.model.reference >= cameras.size())
        return out;
    if (!std::ranges::equal(audit.source_cameras, cameras))
        throw std::invalid_argument("Rotation loop audit is bound to different cameras");

    std::vector<bool> supported_next(cameras.size() - 1);
    for (const auto &pair : audit.pairs) {
        if (pair.first >= pair.second || pair.second >= cameras.size())
            throw std::invalid_argument("Invalid native loop pair");
        if (!pair.required || !pair.supported)
            continue;
        if (pair.first == 0 && pair.second + 1 == cameras.size())
            out.closing_pair_supported = true;
        else if (pair.second == pair.first + 1)
            supported_next[pair.first] = true;
    }
    out.supported_neighbours = std::ranges::count(supported_next, true);

    const auto &basis = cameras[review.model.reference].camera_to_world();
    const Direction3d right{basis[0], basis[3], basis[6]}, forward{basis[2], basis[5], basis[8]};
    const auto dot = [](Direction3d a, Direction3d b) { return a.x*b.x + a.y*b.y + a.z*b.z; };
    std::vector<double> headings;
    constexpr double tau = 2 * std::numbers::pi;
    constexpr double epsilon = 128 * std::numeric_limits<double>::epsilon();
    for (const auto &camera : cameras) {
        const auto axis = camera.optical_axis();
        const auto x = dot(axis, right), z = dot(axis, forward);
        if (std::hypot(x, z) <= epsilon)
            return out;
        headings.push_back(std::atan2(x, z));
    }
    double turns = 0;
    int direction = 0;
    bool ordered = true;
    for (std::size_t i = 0; i < headings.size(); ++i) {
        const auto step = std::remainder(headings[(i + 1) % headings.size()] - headings[i], tau);
        if (std::abs(step) <= epsilon || std::abs(step) >= std::numbers::pi - epsilon)
            ordered = false;
        const int sign = step > 0 ? 1 : -1;
        if (direction && direction != sign)
            ordered = false;
        direction = sign;
        turns += step / tau;
    }
    if (ordered)
        out.winding = int(std::lround(turns));

    out.horizon_samples = 4096;
    for (std::size_t x = 0; x < out.horizon_samples; ++x) {
        const double angle = tau * x / out.horizon_samples;
        const auto s = std::sin(angle), c = std::cos(angle);
        const Direction3d ray{s*right.x + c*forward.x, s*right.y + c*forward.y, s*right.z + c*forward.z};
        if (std::any_of(cameras.begin(), cameras.end(), [&](const RotationCamera &camera) {
                return camera.original_coordinate(ray).has_value();
            }))
            ++out.horizon_covered;
    }
    const auto continuous=certify_rotation_horizon(cameras,review.model.reference);
    out.horizon_continuously_covered=continuous.full();
    out.horizon_empty_segments=continuous.empty;
    out.horizon_unproved_segments=continuous.unproved;
    out.supported = review.image_supported && out.closing_pair_supported &&
                    out.supported_neighbours == cameras.size() - 1 && std::abs(out.winding) == 1 &&
                    out.horizon_covered == out.horizon_samples && out.horizon_continuously_covered;
    return out;
}
} // namespace panorama
