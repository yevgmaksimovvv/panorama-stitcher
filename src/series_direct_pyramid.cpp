#include "panorama/series_direct_refinement.hpp"
#include "panorama/oriented_matching.hpp"
#include <algorithm>
#include <stdexcept>
namespace panorama {
SeriesDirectPyramid refine_series_direct_pyramid(std::span<const RgbImage> images,
    std::span<const SeriesEdge> edges, std::span<const std::uint8_t> eligible,
    std::span<const Homography> initial, std::size_t reference, const SeriesDirectConfig &config) {
    validate_series_direct_config(config);
    if (images.size() < 2 || images.size() > 15 || initial.size() != images.size() || reference >= images.size())
        throw std::invalid_argument("Invalid direct pyramid source slots");
    std::vector<FloatImage> originals;
    std::size_t total = 0;
    for (const auto &image : images) {
        const auto area = checked_area(image.width, image.height);
        if (image.width < 8 || image.height < 8 || image.pixels.size() != 3 * area ||
            area > std::min<std::size_t>(8'000'000, config.maximum_image_pixels) ||
            total + area > config.maximum_total_pixels)
            throw std::invalid_argument("Direct pyramid original-pixel work budget exceeded");
        total += area;
        originals.push_back(to_grayscale(image));
    }
    SeriesDirectPyramid result;
    const auto anchor = invert_homography(initial[reference]);
    if (!anchor) throw std::invalid_argument("Singular direct pyramid reference");
    for (const auto &pose : initial) {
        const auto normalized = multiply_homographies(*anchor, pose);
        if (!normalized || !invert_homography(*normalized)) throw std::invalid_argument("Invalid direct pyramid initial pose");
        result.initial.push_back(*normalized);
    }
    result.initial[reference] = identity_homography;
    result.proposed = result.initial;
    for (const double scale : {4., 2., 1.}) {
        std::vector<FloatImage> level;
        for (const auto &image : originals) level.push_back(oriented_pyramid_level(image, scale));
        const Homography lift{scale, 0, (scale-1)/2, 0, scale, (scale-1)/2, 0, 0, 1};
        const auto inverse_lift = invert_homography(lift);
        if (!inverse_lift) throw std::logic_error("Singular fixed pyramid lift");
        std::vector<Homography> seed;
        for (const auto &pose : result.proposed) {
            const auto a = multiply_homographies(*inverse_lift, pose);
            const auto b = a ? multiply_homographies(*a, lift) : std::nullopt;
            if (!b) throw std::runtime_error("Unbounded direct pyramid seed");
            seed.push_back(*b);
        }
        seed[reference] = identity_homography;
        auto fit = refine_series_direct_luminance(level, edges, eligible, seed, reference, config);
        if (fit.fit.improved_fit) {
            std::vector<Homography> candidate;
            for (const auto &pose : fit.fit.proposed) {
                const auto a = multiply_homographies(lift, pose);
                const auto b = a ? multiply_homographies(*a, *inverse_lift) : std::nullopt;
                if (!b) throw std::runtime_error("Unbounded direct pyramid native proposal");
                candidate.push_back(*b);
            }
            candidate[reference] = identity_homography;
            result.proposed = std::move(candidate);
            result.improved_fit = true;
        }
        result.levels.push_back({scale, std::move(fit), result.proposed});
    }
    return result;
}
}
