#include "panorama/response_holdout.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace panorama::response {
ResponseHoldout protect_response_holdout(std::span<const NativeResponseExtent> frames,
                                         std::span<const ResponseFootprint> footprints, std::size_t radius) {
    if (frames.size() < 2 || frames.size() > 15 || footprints.size() > 500000 || radius < 1 || radius > 4)
        throw std::invalid_argument("Invalid common response holdout budget");
    std::vector<std::vector<std::uint8_t>> masks;
    for (const auto &frame : frames) {
        if (!frame.width || !frame.height || frame.width > 8000000 / frame.height)
            throw std::invalid_argument("Invalid holdout native extent");
        masks.emplace_back(frame.width * frame.height);
    }
    const auto visit = [&](const ResponseFootprint &p, const auto &apply) {
        if (p.first >= frames.size() || p.second >= frames.size() || p.first == p.second || p.eligible_channels > 7 ||
            !std::isfinite(p.target.x) || !std::isfinite(p.target.y))
            throw std::invalid_argument("Malformed common response footprint");
        for (const auto v : p.target_to_first)
            if (!std::isfinite(v))
                throw std::invalid_argument("Nonfinite response holdout geometry");
        for (std::size_t side = 0; side < 2; ++side) {
            const auto frame = side == 0 ? p.first : p.second;
            const auto &extent = frames[frame];
            for (int y = -int(radius); y <= int(radius); ++y)
                for (int x = -int(radius); x <= int(radius); ++x) {
                    const Point2d target{p.target.x + x, p.target.y + y};
                    const auto point = side == 0 ? project(p.target_to_first, target) : std::optional<Point2d>{target};
                    if (!point || point->x < 0 || point->y < 0 || point->x > extent.width - 1 ||
                        point->y > extent.height - 1)
                        throw std::invalid_argument("Response holdout footprint outside original image");
                    const auto ix = std::size_t(point->x), iy = std::size_t(point->y);
                    const auto xx = std::min(ix + 1, extent.width - 1), yy = std::min(iy + 1, extent.height - 1);
                    const double u = point->x - ix, v = point->y - iy;
                    const std::array<std::size_t, 4> index{iy * extent.width + ix, iy * extent.width + xx,
                                                           yy * extent.width + ix, yy * extent.width + xx};
                    const std::array<double, 4> weights{(1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v};
                    for (std::size_t k = 0; k < 4; ++k)
                        if (weights[k] > 0)
                            apply(frame, index[k]);
                }
        }
    };
    // Validate geometry even when a row has no usable channels, and before any
    // data-dependent result is returned. Masks contain only heldout evidence.
    for (const auto &p : footprints)
        visit(p, [&](std::size_t frame, std::size_t index) {
            if (p.validation)
                masks[frame][index] |= p.eligible_channels;
        });
    ResponseHoldout out;
    for (const auto &mask : masks)
        for (const auto value : mask)
            for (std::size_t c = 0; c < 3; ++c)
                out.protected_native_pixels[c] += bool(value & (1U << c));
    out.training_channels.resize(footprints.size());
    for (std::size_t i = 0; i < footprints.size(); ++i) {
        const auto &p = footprints[i];
        if (p.validation)
            continue;
        std::uint8_t conflicts = 0;
        visit(p, [&](std::size_t frame, std::size_t index) { conflicts |= masks[frame][index]; });
        out.training_channels[i] = std::uint8_t(p.eligible_channels & ~conflicts);
        for (std::size_t c = 0; c < 3; ++c)
            out.removed_training[c] += bool(p.eligible_channels & conflicts & (1U << c));
    }
    return out;
}
} // namespace panorama::response
