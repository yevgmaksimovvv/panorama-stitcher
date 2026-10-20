#pragma once
#include "panorama/geometry.hpp"
#include <functional>

namespace panorama {
using SubpixelRgbSampler = std::function<std::optional<std::array<float, 3>>(Point2d)>;
struct SubpixelBridge {
    bool observed = false;
    std::string_view status = "not_processed";
    double fraction = -1, mismatch = -1, excess = -1;
    std::size_t queries = 0;
    std::array<std::array<float, 3>, 4> colours{}; // A(p), A(t), B(t), B(q).
    std::array<double, 3> native_contrast{-1, -1, -1};
};
// Missing full-pixel evidence can sometimes be MEASURED at a shared subpixel
// location. The first geometrically shared dyadic point is chosen WITHOUT
// looking at RGB. No shared point -> unknown; mismatch is never searched away.
// Per channel: |A(p)-B(q)| <= |A(p)-A(t)| + |B(t)-B(q)| + |A(t)-B(t)|.
// No quality threshold is accepted or changed by this measurement primitive.
SubpixelBridge measure_subpixel_bridge(Point2d first, Point2d second, const SubpixelRgbSampler &a,
                                       const SubpixelRgbSampler &b);
} // namespace panorama
