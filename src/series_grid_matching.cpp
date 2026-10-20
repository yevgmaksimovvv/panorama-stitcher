#include "panorama/series_grid_matching.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace panorama {
namespace {
double tensor_ratio(const CanonicalPatch &patch) {
    double xx = 0, xy = 0, yy = 0;
    for (std::size_t y = 1; y < 8; ++y)
        for (std::size_t x = 1; x < 8; ++x) {
            const double gx = double(patch.values[9 * y + x + 1]) - patch.values[9 * y + x - 1];
            const double gy = double(patch.values[9 * (y + 1) + x]) - patch.values[9 * (y - 1) + x];
            xx += gx * gx;
            xy += gx * gy;
            yy += gy * gy;
        }
    const double spread = std::hypot(xx - yy, 2 * xy), maximum = xx + yy + spread;
    return maximum > 1e-15 ? std::max(0., (xx + yy - spread) / maximum) : 0;
}
} // namespace
SeriesGridMatches match_series_grid(std::span<const RgbImage> images, std::span<const Homography> to_reference,
                                    std::span<const SeriesEdge> edges, std::span<const std::uint8_t> eligible,
                                    const SeriesGridConfig &c) {
    validate_guided_config(c.patches);
    validate_geometry_config(c.geometry);
    if (images.size() < 2 || images.size() > 15 || to_reference.size() != images.size() ||
        edges.size() > images.size() * (images.size() - 1) / 2 || eligible.size() != edges.size() || c.columns < 2 ||
        c.columns > 24 || c.rows < 2 || c.rows > 24 || !std::isfinite(c.maximum_displacement) ||
        c.maximum_displacement < 0 || c.maximum_displacement > 4 || !std::isfinite(c.maximum_distance) ||
        c.maximum_distance <= 0 || c.maximum_distance > 1 || !std::isfinite(c.maximum_roundtrip) ||
        c.maximum_roundtrip < 0 || c.maximum_roundtrip > 2 || !std::isfinite(c.minimum_tensor_ratio) ||
        c.minimum_tensor_ratio < 0 || c.minimum_tensor_ratio > 1 || 2 * c.columns * c.rows * edges.size() > 100000)
        throw std::invalid_argument("Invalid series grid fitting budget/configuration");
    std::vector<FloatImage> gray;
    std::size_t total = 0;
    for (const auto &image : images) {
        const auto area = checked_area(image.width, image.height);
        if (area > 8'000'000 || image.pixels.size() != 3 * area || total + area > 32'000'000)
            throw std::invalid_argument("Series grid image budget exceeded");
        total += area;
        gray.push_back(gaussian_blur(to_grayscale(image), 1));
    }
    for (const auto &pose : to_reference)
        if (!invert_homography(pose))
            throw std::invalid_argument("Invalid series grid pose");
    std::vector<std::pair<std::size_t, std::size_t>> pairs;
    SeriesGridMatches out;
    std::vector<SeriesFitMatch> seeds;
    std::vector<std::size_t> slots;
    for (std::size_t edge = 0; edge < edges.size(); ++edge) {
        const auto &e = edges[edge];
        if (e.source >= images.size() || e.target >= images.size() || e.source == e.target || eligible[edge] > 1)
            throw std::invalid_argument("Invalid series grid edge");
        const std::pair<std::size_t, std::size_t> pair = std::minmax(e.source, e.target);
        if (std::find(pairs.begin(), pairs.end(), pair) != pairs.end())
            throw std::invalid_argument("Duplicate series grid edge");
        pairs.push_back(pair);
        if (!eligible[edge])
            continue;
        if (!e.mandatory_pair_gates_passed)
            throw std::invalid_argument("Grid cannot promote an edge refused by mandatory pair gates");
        for (bool reverse : {false, true}) {
            const auto from = reverse ? e.target : e.source, to = reverse ? e.source : e.target;
            const auto mapping = multiply_homographies(*invert_homography(to_reference[to]), to_reference[from]);
            for (std::size_t y = 0; y < c.rows; ++y)
                for (std::size_t x = 0; x < c.columns; ++x) {
                    SeriesGridObservation o;
                    o.edge = edge;
                    o.source = from;
                    o.target = to;
                    o.location = y * c.columns + x;
                    // Cell centres, distinct from the 12x9 validation grid.
                    o.original = {(x + .5) * (images[from].width - 1) / c.columns,
                                  (y + .5) * (images[from].height - 1) / c.rows};
                    const auto patch = sample_canonical_patch(gray[from], o.original.x, o.original.y, 0,
                                                              c.patches.patch_radius, c.patches.minimum_stddev);
                    const auto predicted = mapping ? project(*mapping, o.original) : std::nullopt;
                    if (predicted)
                        o.predicted = o.matched = *predicted;
                    o.decision = "source_patch_unavailable";
                    if (patch) {
                        o.tensor_ratio = tensor_ratio(*patch);
                        o.decision = "aperture_ambiguous_source";
                        if (o.tensor_ratio >= c.minimum_tensor_ratio) {
                            o.decision = "prediction_outside_image";
                            if (predicted && predicted->x >= 0 && predicted->y >= 0 &&
                                predicted->x <= images[to].width - 1 && predicted->y <= images[to].height - 1) {
                                slots.push_back(out.observations.size());
                                seeds.push_back({from, to, {o.original, *predicted}, 1});
                                o.decision = "target_patch_unavailable";
                            }
                        }
                    }
                    out.observations.push_back(o);
                }
        }
    }
    const auto forward = refine_series_match_centres(images, to_reference, seeds, c.maximum_displacement, c.patches);
    std::vector<SeriesFitMatch> backward_seeds;
    std::vector<std::size_t> backward_slots;
    for (std::size_t i = 0; i < seeds.size(); ++i) {
        auto &o = out.observations[slots[i]];
        o.distance = forward.distance_after[i];
        o.displacement = forward.displacement[i];
        o.matched = forward.proposed[i].points.right;
        if (o.distance < 0)
            continue;
        o.decision = "forward_patch_disagreement";
        if (o.distance > c.maximum_distance)
            continue;
        const auto patch = sample_canonical_patch(gray[o.target], o.matched.x, o.matched.y, 0, c.patches.patch_radius,
                                                  c.patches.minimum_stddev);
        o.decision = "aperture_ambiguous_target";
        if (!patch || tensor_ratio(*patch) < c.minimum_tensor_ratio)
            continue;
        backward_slots.push_back(slots[i]);
        backward_seeds.push_back({o.target, o.source, {o.matched, o.original}, 1});
        o.decision = "backward_patch_unavailable";
    }
    const auto backward =
        refine_series_match_centres(images, to_reference, backward_seeds, c.maximum_displacement, c.patches);
    std::vector<std::size_t> accepted_per_edge(edges.size());
    for (std::size_t i = 0; i < backward_seeds.size(); ++i) {
        auto &o = out.observations[backward_slots[i]];
        o.backward_distance = backward.distance_after[i];
        if (o.backward_distance < 0)
            continue;
        o.decision = "backward_patch_disagreement";
        if (o.backward_distance > c.maximum_distance)
            continue;
        const auto returned = backward.proposed[i].points.right;
        o.roundtrip = std::hypot(returned.x - o.original.x, returned.y - o.original.y);
        o.decision = "roundtrip_inconsistent";
        if (o.roundtrip > c.maximum_roundtrip)
            continue;
        o.accepted = true;
        o.image_accepted = true;
        o.decision = "image_fitting_proposal";
        ++accepted_per_edge[o.edge];
    }
    if (c.check_pair_geometry) {
        out.geometry.resize(edges.size());
        std::fill(accepted_per_edge.begin(), accepted_per_edge.end(), 0);
        for (std::size_t edge = 0; edge < edges.size(); ++edge) {
            std::vector<PointPair> points;
            std::vector<std::size_t> indices;
            for (std::size_t i = 0; i < out.observations.size(); ++i) {
                const auto &o = out.observations[i];
                if (o.edge == edge && o.image_accepted) {
                    indices.push_back(i);
                    points.push_back(o.source == edges[edge].source ? PointPair{o.original, o.matched}
                                                                    : PointPair{o.matched, o.original});
                }
            }
            auto &g = out.geometry[edge];
            if (points.size() >= 8)
                g = estimate_pair_geometry(points, images[edges[edge].source].width, images[edges[edge].source].height,
                                           images[edges[edge].target].width, images[edges[edge].target].height,
                                           c.geometry);
            else
                g.rejection_reasons = {"insufficient_grid_image_matches"};
            for (std::size_t i = 0; i < indices.size(); ++i) {
                auto &o = out.observations[indices[i]];
                o.accepted = g.accepted && g.inliers.at(i);
                o.decision = o.accepted   ? "geometry_checked_fitting_proposal"
                             : g.accepted ? "grid_geometry_outlier"
                                          : "grid_geometry_rejected";
                accepted_per_edge[edge] += o.accepted;
            }
        }
    }
    for (const auto &o : out.observations)
        if (o.accepted)
            out.matches.push_back(
                {o.source, o.target, {o.original, o.matched}, 1 / std::sqrt(double(accepted_per_edge[o.edge]))});
    return out;
}
} // namespace panorama
