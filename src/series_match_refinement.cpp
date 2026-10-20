#include "panorama/series_match_refinement.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace panorama {
SeriesMatchRefinement refine_series_match_centres(std::span<const RgbImage> images,
                                                  std::span<const Homography> to_reference,
                                                  std::span<const SeriesFitMatch> matches, double maximum_displacement,
                                                  const GuidedConfig &config) {
    validate_guided_config(config);
    if (images.size() < 2 || images.size() > 15 || to_reference.size() != images.size() || matches.size() > 100000 ||
        !std::isfinite(maximum_displacement) || maximum_displacement < 0 || maximum_displacement > 4)
        throw std::invalid_argument("Invalid series image-driven match budget");
    std::vector<FloatImage> gray;
    std::size_t total = 0;
    for (const auto &image : images) {
        const auto area = checked_area(image.width, image.height);
        if (area > 8'000'000 || image.pixels.size() != 3 * area || total + area > 32'000'000)
            throw std::invalid_argument("Series match-refinement image budget exceeded");
        total += area;
        gray.push_back(gaussian_blur(to_grayscale(image), 1));
    }
    std::vector<std::optional<Homography>> mappings(images.size() * images.size());
    for (const auto &pose : to_reference)
        if (!invert_homography(pose))
            throw std::invalid_argument("Invalid series match-refinement pose");
    for (std::size_t a = 0; a < images.size(); ++a)
        for (std::size_t b = 0; b < images.size(); ++b) {
            const auto inverse = invert_homography(to_reference[b]);
            mappings[a * images.size() + b] = inverse ? multiply_homographies(*inverse, to_reference[a]) : std::nullopt;
        }
    SeriesMatchRefinement out;
    out.proposed.assign(matches.begin(), matches.end());
    out.distance_before.resize(matches.size(), -1);
    out.distance_after.resize(matches.size(), -1);
    out.displacement.resize(matches.size(), 0);
    for (std::size_t i = 0; i < matches.size(); ++i) {
        const auto &match = matches[i];
        if (match.source >= images.size() || match.target >= images.size() || match.source == match.target ||
            !std::isfinite(match.weight) || match.weight <= 0 || match.weight > 1)
            throw std::invalid_argument("Invalid image-driven fitting match");
        for (const auto [p, index] :
             {std::pair{match.points.left, match.source}, std::pair{match.points.right, match.target}})
            if (!std::isfinite(p.x) || !std::isfinite(p.y) || p.x < 0 || p.y < 0 || p.x > images[index].width - 1 ||
                p.y > images[index].height - 1)
                throw std::invalid_argument("Image-driven fitting centre outside image");
        const auto &mapping = mappings[match.source * images.size() + match.target];
        const auto source = sample_canonical_patch(gray[match.source], match.points.left.x, match.points.left.y, 0,
                                                   config.patch_radius, config.minimum_stddev);
        if (!mapping || !source)
            continue;
        const auto distance = [&](Point2d centre) {
            const auto target = sample_projective_patch(gray[match.target], *mapping, match.points.left, centre,
                                                        config.patch_radius, config.minimum_stddev);
            if (!target)
                return std::numeric_limits<double>::infinity();
            double squared = 0;
            for (std::size_t j = 0; j < 81; ++j) {
                const double delta = double(source->values[j]) - target->values[j];
                squared += delta * delta;
            }
            return squared;
        };
        auto centre = match.points.right;
        double best = distance(centre);
        if (!std::isfinite(best))
            continue;
        out.distance_before[i] = std::sqrt(best);
        ++out.measured;
        for (const double step : {1., .5, .25, .125})
            for (std::size_t trial = 0; trial < 2 * std::size_t(std::ceil(maximum_displacement / step)) + 1; ++trial) {
                auto next = centre;
                double value = best;
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx) {
                        const Point2d candidate{centre.x + dx * step, centre.y + dy * step};
                        if (candidate.x < 0 || candidate.y < 0 || candidate.x > images[match.target].width - 1 ||
                            candidate.y > images[match.target].height - 1)
                            continue;
                        if (std::hypot(candidate.x - match.points.right.x, candidate.y - match.points.right.y) >
                            maximum_displacement)
                            continue;
                        const auto error = distance(candidate);
                        if (error + 1e-12 < value) {
                            value = error;
                            next = candidate;
                        }
                    }
                if (next.x == centre.x && next.y == centre.y)
                    break;
                centre = next;
                best = value;
            }
        out.proposed[i].points.right = centre;
        out.distance_after[i] = std::sqrt(best);
        out.displacement[i] = std::hypot(centre.x - match.points.right.x, centre.y - match.points.right.y);
        out.changed += out.displacement[i] > 0;
    }
    return out;
}
} // namespace panorama
