#include "panorama/rotation_focal.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace panorama {
namespace {
Homography multiply(const Homography &a, const Homography &b) {
    Homography c{};
    for (std::size_t r = 0; r < 3; ++r)
        for (std::size_t j = 0; j < 3; ++j)
            for (std::size_t k = 0; k < 3; ++k)
                c[3 * r + j] += a[3 * r + k] * b[3 * k + j];
    return c;
}
double determinant(const Homography &m) {
    return m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6]);
}
Homography intrinsic(SeriesFrame frame, double ratio, bool inverse) {
    const auto f = ratio * std::max(frame.width, frame.height), cx = (frame.width - 1) / 2.,
               cy = (frame.height - 1) / 2.;
    return inverse ? Homography{1 / f, 0, -cx / f, 0, 1 / f, -cy / f, 0, 0, 1}
                   : Homography{f, 0, cx, 0, f, cy, 0, 0, 1};
}
} // namespace
void validate_rotation_focal_config(const RotationFocalConfig &c) {
    if (!std::isfinite(c.minimum_ratio) || !std::isfinite(c.maximum_ratio) || c.minimum_ratio < .01 ||
        c.maximum_ratio > 100 || c.maximum_ratio <= c.minimum_ratio || !std::isfinite(c.minimum_profile_curvature) ||
        c.minimum_profile_curvature <= 0 || !std::isfinite(c.maximum_orthogonality_error) ||
        c.maximum_orthogonality_error <= 0 || c.grid_samples < 9 || c.grid_samples > 257 || c.refinement_steps < 8 ||
        c.refinement_steps > 96)
        throw std::invalid_argument("Invalid rotation focal model or search budget");
}
RotationFocalFit estimate_rotation_focal(std::span<const SeriesFrame> frames, std::span<const Homography> poses,
                                         std::size_t reference, const RotationFocalConfig &c) {
    validate_rotation_focal_config(c);
    if (frames.size() < 2 || frames.size() > 15 || poses.size() != frames.size() || reference >= frames.size())
        throw std::invalid_argument("Invalid rotation focal model or search budget");
    for (const auto &frame : frames)
        if (!frame.width || !frame.height || frame.width > maximum_original_image_pixels / frame.height)
            throw std::invalid_argument("Invalid focal-model image dimensions");
    for (const auto &h : poses)
        for (const auto value : h)
            if (!std::isfinite(value))
                throw std::invalid_argument("Nonfinite focal-model pose");
    RotationFocalFit out;
    const auto inverse = invert_homography(poses[reference]);
    if (!inverse) {
        out.status = "noninvertible_focal_reference";
        return out;
    }
    std::vector<Homography> relative;
    for (const auto &h : poses) {
        const auto model = multiply_homographies(*inverse, h);
        if (!model) {
            out.status = "noninvertible_focal_pose";
            return out;
        }
        relative.push_back(*model);
    }
    const auto score = [&](double logarithm, std::vector<double> *errors = nullptr) {
        const auto ratio = std::exp(logarithm);
        double total = 0;
        for (std::size_t i = 0; i < frames.size(); ++i) {
            auto m = multiply(multiply(intrinsic(frames[reference], ratio, true), relative[i]),
                              intrinsic(frames[i], ratio, false));
            const auto det = determinant(m);
            if (!std::isfinite(det) || std::abs(det) < 1e-24)
                return 1e30;
            const auto scale = std::cbrt(det);
            for (auto &v : m)
                v /= scale;
            double squared = 0;
            for (std::size_t a = 0; a < 3; ++a)
                for (std::size_t b = 0; b < 3; ++b) {
                    double dot = 0;
                    for (std::size_t r = 0; r < 3; ++r)
                        dot += m[3 * r + a] * m[3 * r + b];
                    squared += std::pow(dot - (a == b ? 1. : 0.), 2);
                }
            if (!std::isfinite(squared))
                return 1e30;
            if (i != reference)
                total += squared;
            if (errors)
                errors->push_back(std::sqrt(squared));
        }
        return total / (frames.size() - 1);
    };
    const auto low = std::log(c.minimum_ratio), high = std::log(c.maximum_ratio),
               step = (high - low) / (c.grid_samples - 1);
    std::size_t best = 0;
    double minimum = 1e30;
    for (std::size_t i = 0; i < c.grid_samples; ++i) {
        const auto e = score(low + step * i);
        if (e < minimum) {
            minimum = e;
            best = i;
        }
    }
    if (!best || best + 1 == c.grid_samples) {
        out.status = "focal_minimum_at_search_boundary";
        return out;
    }
    double a = low + step * (best - 1), b = low + step * (best + 1);
    constexpr double golden = .6180339887498948482;
    double x = b - golden * (b - a), y = a + golden * (b - a), fx = score(x), fy = score(y);
    for (std::size_t i = 0; i < c.refinement_steps; ++i) {
        if (fx < fy) {
            b = y;
            y = x;
            fy = fx;
            x = b - golden * (b - a);
            fx = score(x);
        } else {
            a = x;
            x = y;
            fx = fy;
            y = a + golden * (b - a);
            fy = score(y);
        }
    }
    const auto location = .5 * (a + b), value = score(location), delta = .02;
    out.profile_curvature = (score(location - delta) + score(location + delta) - 2 * value) / (delta * delta);
    if (!std::isfinite(out.profile_curvature) || out.profile_curvature < c.minimum_profile_curvature) {
        out.status = "unobservable_focal_profile";
        return out;
    }
    std::vector<double> errors;
    score(location, &errors);
    out.focal_ratio = std::exp(location);
    out.rms_orthogonality_error = std::sqrt(value);
    out.maximum_orthogonality_error = *std::max_element(errors.begin(), errors.end());
    out.available = true;
    out.rotation_compatible = out.maximum_orthogonality_error <= c.maximum_orthogonality_error;
    out.status = out.rotation_compatible ? "identified_shared_focal_rotation_hypothesis"
                                         : "identified_projection_parameter_rotation_not_supported";
    return out;
}
} // namespace panorama
