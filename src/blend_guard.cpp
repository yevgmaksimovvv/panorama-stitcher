#include "panorama/blend_guard.hpp"
#include "panorama/image.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace panorama {
BlendGuardResult guard_blended_rgb(std::size_t width, std::size_t height,
                                   std::span<const std::uint8_t> observed,
                                   std::span<std::array<float, 3>> current, std::span<std::uint8_t> blended,
                                   const BlendPrimary &primary, const BlendNativeContrast &native_contrast,
                                   double threshold) {
    return guard_blended_rgb(width, height, observed, current, blended, primary, native_contrast, threshold,
                             {});
}
BlendGuardResult guard_blended_rgb(std::size_t width, std::size_t height,
                                   std::span<const std::uint8_t> observed,
                                   std::span<std::array<float, 3>> current, std::span<std::uint8_t> blended,
                                   const BlendPrimary &primary, const BlendNativeContrast &native_contrast,
                                   double threshold, const BlendGuardConfig &config) {
    const auto area = checked_area(width, height);
    if (!config.maximum_pixels || config.maximum_pixels > 32'000'000 || area > config.maximum_pixels ||
        !std::isfinite(config.numerical_slack) || config.numerical_slack < 0 ||
        config.numerical_slack > 1e-7 || observed.size() != area || current.size() != area ||
        blended.size() != area || !primary || !native_contrast || !std::isfinite(threshold) ||
        threshold <= 0 || threshold > .5)
        throw std::invalid_argument("Invalid blend guard dimensions/budget");
    const double numerical_slack = config.numerical_slack;
    for (std::size_t p = 0; p < area; ++p) {
        if (observed[p] > 1 || blended[p] > 1 || (!observed[p] && blended[p]))
            throw std::invalid_argument("Invalid blend observation/activity mask");
        const auto original = observed[p] ? primary(p) : std::array<float, 3>{};
        for (std::size_t c = 0; c < 3; ++c)
            if (!std::isfinite(current[p][c]) || !std::isfinite(original[c]) ||
                (!blended[p] && current[p][c] != original[c]))
                throw std::invalid_argument("Untracked/nonfinite blend modification");
    }
    const auto edges = [&](auto fn) {
        for (std::size_t p = 0; p < area; ++p)
            if (observed[p]) {
                if (p % width + 1 < width && observed[p + 1])
                    fn(p, p + 1);
                if (p + width < area && observed[p + width])
                    fn(p, p + width);
            }
    };
    const auto excess = [&](std::size_t a, std::size_t b, bool baseline) {
        const auto evidence = native_contrast(a, b);
        if (!evidence)
            throw std::invalid_argument("Unknown native blend contrast evidence");
        const auto first = baseline ? primary(a) : current[a], second = baseline ? primary(b) : current[b];
        double result = 0;
        for (std::size_t c = 0; c < 3; ++c) {
            if (!std::isfinite((*evidence)[c]) || (*evidence)[c] < 0)
                throw std::invalid_argument("Invalid native blend contrast bound");
            result = std::max(result, std::max(0., std::abs(double(first[c]) - second[c]) - (*evidence)[c]));
        }
        return result;
    };
    // Do not 'repair' bad geometry/colour evidence by painting over it.
    edges([&](auto a, auto b) {
        if (excess(a, b, true) > threshold + numerical_slack)
            throw std::invalid_argument("Primary RGB field is not already native-contrast safe");
    });
    BlendGuardResult result;
    std::vector<std::size_t> queue;
    const auto restore = [&](std::size_t p) {
        if (blended[p]) {
            blended[p] = 0;
            current[p] = primary(p);
            queue.push_back(p);
            ++result.restored_pixels;
        }
    };
    const auto repair = [&](std::size_t a, std::size_t b) {
        if (!observed[a] || !observed[b] || excess(a, b, false) <= threshold + numerical_slack)
            return;
        if (!blended[a] && !blended[b])
            throw std::logic_error("Blend repair invalidated an immutable primary edge");
        ++result.blocked_edges;
        restore(a);
        restore(b);
    };
    edges(repair);
    for (std::size_t at = 0; at < queue.size(); ++at) {
        const auto p = queue[at];
        if (p % width)
            repair(p - 1, p);
        if (p % width + 1 < width)
            repair(p, p + 1);
        if (p >= width)
            repair(p - width, p);
        if (p + width < area)
            repair(p, p + width);
    }
    edges([&](auto a, auto b) {
        result.maximum_excess = std::max(result.maximum_excess, excess(a, b, false));
    });
    if (result.maximum_excess > threshold + numerical_slack)
        throw std::logic_error("Blend guard failed its final complete edge audit");
    return result;
}
} // namespace panorama
