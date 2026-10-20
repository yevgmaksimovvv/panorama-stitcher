#include "panorama/alignment.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace panorama {
SourceQualityMaps analyze_anchor_frame(const RgbImage &image, const SourceQualityConfig &c) {
    const auto n = checked_area(image.width, image.height);
    if (n > quality_pixel_budget || image.pixels.size() != 3 * n)
        throw std::invalid_argument("Invalid anchor-quality image budget");
    std::vector<std::uint8_t> observed(n, 1), clipped(n);
    for (std::size_t i = 0; i < n; ++i)
        clipped[i] = std::max({image.pixels[3 * i], image.pixels[3 * i + 1], image.pixels[3 * i + 2]}) >= 250 ? 1 : 0;
    return analyze_source_quality(to_grayscale(image), observed, clipped, c);
}
std::vector<AnchorQuality> sample_anchor_quality(const SourceQualityMaps &q, std::span<const PhysicalFeature> points) {
    const auto w = q.score.width(), h = q.score.height();
    if (points.size() > 1000 || checked_area(w, h) > quality_pixel_budget)
        throw std::invalid_argument("Too many quality anchors");
    for (const auto *f : {&q.score, &q.structure, &q.noise_sigma, &q.valid, &q.clipped_fraction}) {
        if (f->width() != w || f->height() != h)
            throw std::invalid_argument("Anchor quality field dimensions differ");
        validate_finite(*f);
    }
    std::vector<AnchorQuality> out;
    out.reserve(points.size());
    for (const auto &p : points) {
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.scale) || p.scale <= 0 ||
            !std::isfinite(p.response) || p.x < 0 || p.y < 0 || p.x > w - 1 || p.y > h - 1)
            throw std::invalid_argument("Anchor outside quality image");
        const auto x = static_cast<std::size_t>(std::llround(p.x)), y = static_cast<std::size_t>(std::llround(p.y)),
                   i = y * w + x;
        const double valid = q.valid.pixels()[i], clip = q.clipped_fraction.pixels()[i], response = q.score.pixels()[i];
        if ((valid != 0 && valid != 1) || clip < 0 || clip > 1 || response < 0 || q.structure.pixels()[i] < 0 ||
            (q.noise_sigma.pixels()[i] < 0 && q.noise_sigma.pixels()[i] != -1) ||
            (valid == 1 && q.noise_sigma.pixels()[i] < 0) || (valid == 0 && response != 0))
            throw std::invalid_argument("Invalid anchor quality measurement");
        AnchorQuality value;
        value.measured = valid == 1;
        value.structure = q.structure.pixels()[i];
        value.noise_sigma = q.noise_sigma.pixels()[i];
        value.clipped_fraction = clip;
        value.response = response;
        value.sampling_priority = clip >= .5 ? .1 : (!value.measured ? .5 : .1 + .9 * response / (response + .2));
        out.push_back(value);
    }
    return out;
}
} // namespace panorama
