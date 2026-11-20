#include "panorama/scene_track_extension.hpp"
#include "panorama/detail/native_descriptor_filter.hpp"
#include "panorama/detail/native_harris_queries.hpp"
#include "panorama/rotation_sensor_map.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

namespace panorama {
namespace {
class TrackMeasurements {
  public:
    TrackMeasurements(std::span<const RgbImage> images, std::span<const RotationCamera> cameras,
                      const NativeImageGeometryConfig &audit)
        : reservation_radius(audit.patch_radius + audit.search_radius + detail::native_descriptor_filter_radius),
          images_(images), cameras_(cameras), config_(audit) {
        if (images.size() < 3 || images.size() > 15 || images.size() != cameras.size() ||
            audit.sampling != NativePatchSampling::common_footprint ||
            audit.descriptor != NativePatchDescriptor::gaussian_grid ||
            !uses_source_harris_queries(audit.query_placement))
            throw std::invalid_argument("Invalid ordered original-RGB track context");
        validate_native_image_geometry_config(audit);
        config_.query_placement = NativeQueryPlacement::grid_centres;
        reserved_.reserve(images.size());
        for (std::size_t i = 0; i < images.size(); ++i) {
            const auto &k = cameras[i].intrinsics();
            if (k.width != images[i].width || k.height != images[i].height)
                throw std::invalid_argument("Track camera aperture differs from original RGB");
            reserved_.push_back(detail::native_harris_queries(images[i],audit));
        }
    }
    bool reserved(std::size_t frame, Point2d p) const {
        return std::ranges::any_of(reserved_[frame],[&](const auto &q) {
            return q && std::max(std::abs(p.x-q->x),std::abs(p.y-q->y)) <= reservation_radius;
        });
    }
    std::optional<Point2d> project(std::size_t from, std::size_t to, Point2d p) const {
        const auto ray = cameras_[from].original_direction(p);
        return ray ? cameras_[to].original_coordinate(*ray) : std::nullopt;
    }
    std::vector<NativeGeometryObservation> measure(std::size_t from, std::size_t to,
                                                   std::span<const Point2d> points) const {
        if (points.empty())
            return {};
        // Sampling uses a fixed ideal relative chart. Every acquired sample
        // uses the physical positive-depth camera and its owned lens.
        const auto ref = rotation_sensor_relative_homography(cameras_[from],cameras_[to]);
        auto rows = measure_native_mapped_points(images_[from],images_[to],points,
            [&](Point2d p) { return project(from,to,p); }, [&](Point2d p) { return project(to,from,p); },
            config_,config_.channel,ref);
        for (auto &row : rows) {
            row.source = from;
            row.target = to;
        }
        return rows;
    }
    const double reservation_radius;
  private:
    std::span<const RgbImage> images_;
    std::span<const RotationCamera> cameras_;
    NativeImageGeometryConfig config_;
    std::vector<std::vector<std::optional<Point2d>>> reserved_;
};
SeriesFitMatch ordered_match(std::size_t a, Point2d p, std::size_t b, Point2d q, double weight) {
    if (a < b)
        return {a,b,{p,q},weight};
    return {b,a,{q,p},weight};
}
} // namespace

SceneTrackExtension extend_ordered_scene_tracks(
    std::span<const RgbImage> images, std::span<const RotationCamera> cameras,
    std::span<const SceneTrack> tracks, const NativeImageGeometryConfig &audit_config,
    const std::function<void(std::size_t,std::size_t)> &progress) {
    if (tracks.size() > 4096)
        throw std::invalid_argument("Invalid ordered track extension work budget");
    const TrackMeasurements matcher(images,cameras,audit_config);
    const auto count = images.size();
    SceneTrackExtension result;
    result.reservation_radius_px = matcher.reservation_radius;
    result.maximum_target_agreement_px = audit_config.maximum_median_drift;
    const auto adjacent = [count](std::size_t a, std::size_t b) {
        return (a+1)%count == b || (b+1)%count == a;
    };
    struct Request { std::size_t attempt, side; Point2d query; };
    std::map<std::pair<std::size_t,std::size_t>,std::vector<Request>> batches;
    for (std::size_t i = 0; i < tracks.size(); ++i) {
        const auto &track = tracks[i];
        if (track.status != SceneTrackStatus::usable || track.observations.size() != 2)
            continue;
        const auto &a = track.observations[0], &b = track.observations[1];
        if (a.frame >= b.frame || b.frame >= count)
            throw std::invalid_argument("Unordered source slots in scene track");
        for (std::size_t c = 0; c < count; ++c) {
            if (a.frame == c || b.frame == c || (!adjacent(a.frame,c) && !adjacent(b.frame,c)))
                continue;
            const auto id = result.attempts.size();
            auto &attempt = result.attempts.emplace_back();
            attempt.track = i;
            attempt.third_frame = c;
            for (std::size_t side = 0; side < 2; ++side) {
                auto &m = attempt.measurements[side];
                const auto &observation = track.observations[side];
                m.source = observation.frame;
                m.target = c;
                m.source_point = observation.pixel;
            }
            if (matcher.reserved(a.frame,a.pixel) || matcher.reserved(b.frame,b.pixel)) {
                attempt.status = "reserved_source_centre";
                continue;
            }
            if (!matcher.project(a.frame,c,a.pixel) || !matcher.project(b.frame,c,b.pixel)) {
                attempt.status = "third_view_outside_acquisition";
                continue;
            }
            batches[{a.frame,c}].push_back({id,0,a.pixel});
            batches[{b.frame,c}].push_back({id,1,b.pixel});
        }
    }
    std::size_t done = 0;
    for (const auto &[pair,queries] : batches) {
        const auto [a,b] = pair;
        std::vector<Point2d> points;
        points.reserve(queries.size());
        for (const auto &q : queries)
            points.push_back(q.query);
        auto measured = matcher.measure(a,b,points);
        for (std::size_t i = 0; i < queries.size(); ++i)
            result.attempts[queries[i].attempt].measurements[queries[i].side] = std::move(measured[i]);
        if (progress)
            progress(++done,batches.size());
    }
    for (auto &row : result.attempts) {
        if (row.status != "not_processed")
            continue;
        const auto &a = row.measurements[0], &b = row.measurements[1];
        if (!a.match_valid || !b.match_valid) {
            row.status = "two_rgb_measurements_required";
            continue;
        }
        row.agreement_px = std::hypot(a.matched.x-b.matched.x,a.matched.y-b.matched.y);
        if (row.agreement_px > result.maximum_target_agreement_px) {
            row.status = "third_view_disagreement";
            continue;
        }
        if (matcher.reserved(row.third_frame,a.matched) || matcher.reserved(row.third_frame,b.matched)) {
            row.status = "reserved_target_centre";
            continue;
        }
        const auto p = a.best_distance <= b.best_distance ? a.matched : b.matched;
        const auto &observations = tracks[row.track].observations;
        const auto weight = std::min(observations[0].weight,observations[1].weight);
        for (const auto &m : row.measurements)
            result.added.push_back(ordered_match(m.source,m.source_point,row.third_frame,p,weight));
        row.status = "third_view_confirmed";
    }
    return result;
}

SceneTripletDiscovery discover_ordered_scene_triplets(
    std::span<const RgbImage> images, std::span<const RotationCamera> cameras,
    const NativeImageGeometryConfig &audit_config,
    const std::function<void(std::size_t,std::size_t)> &progress) {
    const TrackMeasurements matcher(images,cameras,audit_config);
    const auto count = images.size();
    SceneTripletDiscovery result;
    result.reservation_radius_px = matcher.reservation_radius;
    result.maximum_closure_error_px = audit_config.maximum_median_drift;
    for (std::size_t middle = 0; middle < count; ++middle) {
        const auto previous = (middle+count-1)%count, next = (middle+1)%count;
        // Eligibility is evaluated before choosing the strongest corner in
        // each cell. A corner outside the triple cannot occupy its slot.
        const auto selected = detail::native_harris_queries(images[middle],audit_config,[&](Point2d p) {
            return !matcher.reserved(middle,p) &&
                   matcher.project(middle,previous,p).has_value() && matcher.project(middle,next,p).has_value();
        });
        std::vector<Point2d> source;
        for (const auto &p : selected)
            if (p)
                source.push_back(*p);
        auto first = matcher.measure(middle,previous,source);
        auto second = matcher.measure(middle,next,source);
        const auto start = result.attempts.size();
        std::vector<Point2d> cross_queries;
        std::vector<std::size_t> cross_ids;
        for (std::size_t i = 0; i < source.size(); ++i) {
            result.attempts.push_back({previous,middle,next,std::move(first[i]),std::move(second[i]),{},-1,
                                      "not_processed"});
            auto &row = result.attempts.back();
            if (!row.to_previous.match_valid || !row.to_next.match_valid) {
                row.status = "middle_rgb_measurements_required";
                continue;
            }
            if (matcher.reserved(previous,row.to_previous.matched) || matcher.reserved(next,row.to_next.matched)) {
                row.status = "reserved_rgb_endpoint";
                continue;
            }
            cross_ids.push_back(start+i);
            cross_queries.push_back(row.to_previous.matched);
        }
        auto closure = matcher.measure(previous,next,cross_queries);
        std::vector<std::size_t> accepted;
        for (std::size_t i = 0; i < closure.size(); ++i) {
            auto &row = result.attempts[cross_ids[i]];
            row.cross_check = std::move(closure[i]);
            const auto &cross = *row.cross_check;
            if (!cross.match_valid) {
                row.status = "cross_rgb_measurement_required";
                continue;
            }
            row.closure_error_px = std::hypot(cross.matched.x-row.to_next.matched.x,
                                               cross.matched.y-row.to_next.matched.y);
            if (row.closure_error_px > result.maximum_closure_error_px) {
                row.status = "rgb_triangle_does_not_close";
                continue;
            }
            if (matcher.reserved(next,cross.matched)) {
                row.status = "reserved_cross_endpoint";
                continue;
            }
            row.status = "rgb_triangle_confirmed";
            accepted.push_back(cross_ids[i]);
        }
        if (!accepted.empty()) {
            const double weight = 1/std::sqrt(double(accepted.size()));
            for (const auto i : accepted) {
                const auto &row = result.attempts[i];
                const auto a = row.to_previous.matched, b = row.to_previous.source_point, c = row.to_next.matched;
                result.added.push_back(ordered_match(middle,b,previous,a,weight));
                result.added.push_back(ordered_match(middle,b,next,c,weight));
                result.added.push_back(ordered_match(previous,a,next,c,weight));
            }
        }
        if (progress)
            progress(middle+1,count);
    }
    return result;
}
} // namespace panorama
