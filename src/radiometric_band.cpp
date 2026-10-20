#include "panorama/radiometric_band.hpp"
#include "panorama/detail/window_average.hpp"
#include <cmath>
#include <limits>
#include <stdexcept>

namespace panorama {
ObservedLowBand observed_box_band(std::size_t width, std::size_t height, std::span<const BandColour> rgb,
                                  std::span<const std::uint8_t> observed, std::size_t radius) {
    const auto area = checked_area(width, height);
    if (!width || !height || area > 8000000 || rgb.size() != area || observed.size() != area || !radius || radius > 64)
        throw std::invalid_argument("Invalid observed low-band dimensions/budget");
    for (std::size_t p = 0; p < area; ++p) {
        if (observed[p] > 1)
            throw std::invalid_argument("Invalid low-band observation mask");
        for (const auto value : rgb[p])
            if (!std::isfinite(value) || std::abs(value) > 1000000)
                throw std::invalid_argument("Invalid floating low-band sample");
    }
    ObservedLowBand result{std::vector<BandColour>(area), std::vector<std::uint8_t>(area)};
    if (width <= 2 * radius || height <= 2 * radius)
        return result;
    const auto support = detail::local_average(width, height, radius, [&](auto p) { return double(observed[p]); });
    for (std::size_t y = radius; y < height && radius < height - y; ++y)
        for (std::size_t x = radius; x < width && radius < width - x; ++x)
            result.valid[y * width + x] = support[y * width + x] > 1 - 1e-12;
    for (std::size_t c = 0; c < 3; ++c) {
        const auto mean =
            detail::local_average(width, height, radius, [&](auto p) { return observed[p] ? double(rgb[p][c]) : 0.; });
        for (std::size_t p = 0; p < area; ++p)
            if (result.valid[p])
                result.rgb[p][c] = float(mean[p]);
    }
    return result;
}
BandColour mix_low_bands(const BandColour &primary, const BandColour &primary_low, std::span<const BandColour> low,
                         std::span<const float> weights) {
    if (low.empty() || low.size() > 15 || low.size() != weights.size())
        throw std::invalid_argument("Invalid low-band mixture dimensions");
    double mass = 0;
    for (std::size_t i = 0; i < weights.size(); ++i) {
        if (!std::isfinite(weights[i]) || weights[i] < 0 || weights[i] > 1)
            throw std::invalid_argument("Invalid low-band mixture weight");
        mass += weights[i];
    }
    if (std::abs(mass - 1) > 1e-6)
        throw std::invalid_argument("Low-band mixture lost original-source mass");
    BandColour result;
    for (std::size_t c = 0; c < 3; ++c) {
        if (!std::isfinite(primary[c]) || !std::isfinite(primary_low[c]))
            throw std::invalid_argument("Nonfinite primary band");
        double value = double(primary[c]) - primary_low[c];
        for (std::size_t i = 0; i < weights.size(); ++i)
            if (weights[i] > 0) {
                if (!std::isfinite(low[i][c]))
                    throw std::invalid_argument("Nonfinite contributing low band");
                value += weights[i] * double(low[i][c]);
            }
        if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<float>::max())
            throw std::invalid_argument("Nonfinite reconstructed band");
        result[c] = float(value);
    }
    return result;
}
} // namespace panorama
