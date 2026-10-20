#include "panorama/subpixel_bridge.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace panorama {
SubpixelBridge measure_subpixel_bridge(Point2d p, Point2d q, const SubpixelRgbSampler &a,
                                       const SubpixelRgbSampler &b) {
    const auto dx = q.x - p.x, dy = q.y - p.y;
    if (!a || !b || !std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(q.x) ||
        !std::isfinite(q.y) ||
        !((std::abs(std::abs(dx) - 1) <= 1e-12 && dy == 0) ||
          (std::abs(std::abs(dy) - 1) <= 1e-12 && dx == 0)))
        throw std::invalid_argument(
            "Subpixel bridge needs two adjacent raster centres and original-RGB samplers");
    const auto sample = [](const auto &sampler, Point2d at) {
        const auto value = sampler(at);
        if (value)
            for (auto c : *value)
                if (!std::isfinite(c))
                    throw std::invalid_argument("Nonfinite original bridge observation");
        return value;
    };
    SubpixelBridge out;
    const auto ap = sample(a, p), bq = sample(b, q);
    if (!ap || !bq) {
        out.status = "endpoint_unobserved";
        return out;
    }
    for (std::size_t level = 1; level <= 6; ++level) {
        const auto denominator = std::size_t(1) << level;
        for (std::size_t numerator = 1; numerator < denominator; numerator += 2) {
            const auto t = double(numerator) / denominator;
            const Point2d at{p.x + t * dx, p.y + t * dy};
            ++out.queries;
            const auto av = sample(a, at), bv = sample(b, at);
            if (!av || !bv)
                continue;
            out.observed = true;
            out.status = "shared_original_subpixel_observed";
            out.fraction = t;
            out.colours = {*ap, *av, *bv, *bq};
            out.mismatch = out.excess = 0;
            for (std::size_t c = 0; c < 3; ++c) {
                out.native_contrast[c] =
                    std::abs(double((*ap)[c]) - (*av)[c]) + std::abs(double((*bv)[c]) - (*bq)[c]);
                out.mismatch = std::max(out.mismatch, std::abs(double((*av)[c]) - (*bv)[c]));
                out.excess =
                    std::max(out.excess, std::abs(double((*ap)[c]) - (*bq)[c]) - out.native_contrast[c]);
            }
            return out;
        }
    }
    out.status = "no_shared_subpixel_observed";
    return out;
}
} // namespace panorama
