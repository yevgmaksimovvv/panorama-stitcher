#include "panorama/native_features.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <tuple>

namespace panorama {
void validate_native_feature_config(const NativeFeatureConfig &config) {
    if (config.maximum_observations < 8 || config.maximum_observations > 4096 ||
        config.maximum_pair_observations < 8 || config.maximum_pair_observations > 1000 ||
        config.wider_search_radius < config.matching.search_radius || config.wider_search_radius > 24)
        throw std::invalid_argument("Invalid native-feature collection configuration/budget");
    validate_harris_config(config.harris);
    validate_nms_config(config.nms);
    validate_native_image_geometry_config(config.matching);
    if (config.matching.query_placement != NativeQueryPlacement::grid_centres)
        throw std::invalid_argument("Native feature queries are owned by the source-only corner collector");
    if (config.matching.sampling == NativePatchSampling::common_footprint &&
        config.wider_search_radius != config.matching.search_radius)
        throw std::invalid_argument("Common-footprint features require one explicit supported search radius; partial-border rescue is point-only");
}
NativeFeatureCollection
collect_native_features(std::span<const RgbImage> originals, std::span<const RgbImage> working,
                        std::span<const Homography> working_poses, std::size_t reference,
                        const NativeFeatureConfig &config,
                        const std::function<void(const NativeFeatureProgress &)> &progress) {
    if (originals.size() < 2 || originals.size() > 15 || working.size() != originals.size() ||
        working_poses.size() != originals.size() || reference >= originals.size())
        throw std::invalid_argument("Invalid native-feature collection configuration/budget");
    validate_native_feature_config(config);
    std::vector<NativePixelGrid> grids;
    for (std::size_t f = 0; f < originals.size(); ++f) {
        for (const auto *image : {&originals[f], &working[f]})
            if (image->width < 2 || image->height < 2 ||
                image->pixels.size() != 3 * checked_area(image->width, image->height))
                throw std::invalid_argument("Invalid native-feature RGB image");
        grids.push_back({{originals[f].width, originals[f].height}, {working[f].width, working[f].height}});
    }
    const auto native = lift_native_coordinates(grids, working_poses, {}, reference);
    NativeFeatureCollection out;
    out.reference = reference;
    out.native_poses = native.poses;
    const auto ordered_pairs = originals.size() * (originals.size() - 1);
    const auto per_direction =
        std::min(config.maximum_observations / ordered_pairs, config.maximum_pair_observations / 2);
    if (!per_direction)
        throw std::length_error("Native feature grid has no query budget");
    std::vector<std::vector<Point2d>> locations(originals.size());
    std::vector<std::vector<std::size_t>> cells(originals.size());
    for (std::size_t f = 0; f < originals.size(); ++f) {
        const auto w = working[f].width, h = working[f].height;
        const auto columns =
            std::min(w, std::max<std::size_t>(1, std::size_t(std::sqrt(double(per_direction) * w / h))));
        const auto rows = std::min(h, std::max<std::size_t>(1, per_direction / columns));
        out.source_grids.push_back({columns, rows});
        auto nms_config = config.nms;
        nms_config.border = std::max(nms_config.border, harris_support_border(config.harris));
        const auto maps = harris_response(to_grayscale(working[f]), config.harris);
        const auto maxima = suppress_nonmaxima(maps.response, nms_config);
        std::vector<std::optional<Keypoint>> best(columns * rows);
        for (std::size_t y = 0; y < h; ++y)
            for (std::size_t x = 0; x < w; ++x) {
                if (!(maxima.local_maxima.pixels()[y * w + x] > 0))
                    continue;
                const auto r = maps.response.pixels()[y * w + x];
                const auto cell =
                    std::min(rows - 1, y * rows / h) * columns + std::min(columns - 1, x * columns / w);
                const Keypoint candidate{x, y, r};
                if (!best[cell] || r > best[cell]->response ||
                    (r == best[cell]->response && std::tie(y, x) < std::tie(best[cell]->y, best[cell]->x)))
                    best[cell] = candidate;
            }
        const auto lift = working_to_native_grid(grids[f]);
        for (std::size_t cell = 0; cell < best.size(); ++cell)
            if (best[cell]) {
                const auto &p = *best[cell];
                const auto q = project(lift, {double(p.x), double(p.y)});
                if (!q)
                    throw std::overflow_error("Native source corner has no finite coordinate lift");
                locations[f].push_back(*q);
                cells[f].push_back(cell);
            }
    }
    std::size_t completed = 0;
    for (std::size_t s = 0; s < originals.size(); ++s)
        for (std::size_t t = 0; t < originals.size(); ++t)
            if (s != t) {
                const auto inverse = invert_homography(out.native_poses[t]);
                const auto relative =
                    inverse ? multiply_homographies(*inverse, out.native_poses[s]) : std::nullopt;
                if (!relative)
                    throw std::invalid_argument(
                        "Native feature pair has a singular image-derived initialization");
                out.planned_queries += locations[s].size();
                if (!locations[s].empty()) {
                    const auto measured = measure_native_pair_points(originals[s], originals[t], *relative,
                                                                     locations[s], config.matching);
                    std::vector<Point2d> rescue;
                    std::vector<std::size_t> rescue_indices;
                    for (std::size_t i = 0; i < measured.size(); ++i) {
                        out.attempts.push_back(
                            {s, t, cells[s][i], config.matching.search_radius, measured[i]});
                        if (measured[i].match_valid)
                            out.observations.push_back({s, t, locations[s][i], measured[i].matched});
                        else if (config.wider_search_radius > config.matching.search_radius) {
                            rescue.push_back(locations[s][i]);
                            rescue_indices.push_back(i);
                        }
                    }
                    if (!rescue.empty()) {
                        const auto wider = measure_native_border_points(
                            originals[s], originals[t], *relative, rescue, config.matching,
                            config.matching.patch_radius, {config.wider_search_radius, false});
                        for (std::size_t j = 0; j < wider.size(); ++j) {
                            const auto &o = wider[j].point;
                            out.attempts.push_back(
                                {s, t, cells[s][rescue_indices[j]], config.wider_search_radius, o});
                            if (o.match_valid)
                                out.observations.push_back({s, t, rescue[j], o.matched});
                        }
                    }
                }
                ++completed;
                if (progress)
                    progress({s, t, completed, ordered_pairs, out.observations.size()});
            }
    if (out.planned_queries > config.maximum_observations ||
        out.observations.size() > config.maximum_observations)
        throw std::logic_error("Spatial native-feature allocation exceeded its pre-matching budget");
    return out;
}
} // namespace panorama
