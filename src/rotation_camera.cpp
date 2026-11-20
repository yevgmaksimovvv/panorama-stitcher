#include "panorama/rotation_camera.hpp"
#include "panorama/division_lens.hpp"
#include <bit>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace panorama {
namespace {
constexpr double pi = std::numbers::pi;
double determinant(const Homography &m) {
    return m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) +
           m[2] * (m[3] * m[7] - m[4] * m[6]);
}
Homography multiply(const Homography &a, const Homography &b) {
    Homography out{};
    for (unsigned r = 0; r < 3; ++r)
        for (unsigned c = 0; c < 3; ++c)
            for (unsigned k = 0; k < 3; ++k)
                out[3 * r + c] += a[3 * r + k] * b[3 * k + c];
    return out;
}
Direction3d transform(const Homography &m, Direction3d p, bool transpose = false) {
    const std::array<double, 3> v{p.x, p.y, p.z};
    std::array<double, 3> out{};
    for (unsigned r = 0; r < 3; ++r)
        for (unsigned c = 0; c < 3; ++c)
            out[r] += m[transpose ? 3 * c + r : 3 * r + c] * v[c];
    return {out[0], out[1], out[2]};
}
Direction3d unit(Direction3d d) {
    if (!std::isfinite(d.x) || !std::isfinite(d.y) || !std::isfinite(d.z))
        throw std::invalid_argument("Nonfinite camera direction");
    const auto scale = std::max({std::abs(d.x), std::abs(d.y), std::abs(d.z)});
    if (!scale)
        throw std::invalid_argument("Zero camera direction");
    d = {d.x / scale, d.y / scale, d.z / scale};
    const auto length = std::hypot(d.x, d.y, d.z);
    return {d.x / length, d.y / length, d.z / length};
}
double orthogonality(const Homography &m) {
    double squared = 0;
    for (unsigned a = 0; a < 3; ++a)
        for (unsigned b = 0; b < 3; ++b) {
            double dot = 0;
            for (unsigned r = 0; r < 3; ++r)
                dot += m[3 * r + a] * m[3 * r + b];
            squared += std::pow(dot - (a == b ? 1. : 0.), 2);
        }
    return std::sqrt(squared);
}
void dimensions(std::size_t width, std::size_t height) {
    if (!width || !height || width > maximum_original_image_pixels / height)
        throw std::invalid_argument("Invalid camera sensor dimensions");
}
Homography intrinsic(const PinholeIntrinsics &k, bool inverse = false) {
    return inverse ? Homography{1 / k.fx, 0, -k.cx / k.fx, 0, 1 / k.fy, -k.cy / k.fy, 0, 0, 1}
                   : Homography{k.fx, 0, k.cx, 0, k.fy, k.cy, 0, 0, 1};
}
void equirectangular_size(std::size_t width, std::size_t height) {
    if (!height || !width || width > 8'000'000 / height)
        throw std::invalid_argument("Invalid equirectangular dimensions");
    if (width != 2 * height)
        throw std::invalid_argument("Equirectangular direction chart must have 2:1 dimensions");
}
struct FocalProfile {
    RotationFocalFit fit;
    std::vector<double> pixels;
};
FocalProfile independent_focals(std::span<const SeriesFrame> frames, std::span<const Homography> poses,
                                std::size_t reference, const RotationFocalConfig &c) {
    FocalProfile out;
    const auto inverse = invert_homography(poses[reference]);
    if (!inverse) {
        out.fit.status = "noninvertible_focal_reference";
        return out;
    }
    std::vector<Homography> centred;
    const auto rx = (frames[reference].width - 1) / 2., ry = (frames[reference].height - 1) / 2.;
    for (std::size_t i = 0; i < frames.size(); ++i) {
        const auto relative = multiply_homographies(*inverse, poses[i]);
        if (!relative) {
            out.fit.status = "noninvertible_focal_pose";
            return out;
        }
        const Homography ti{1, 0, (frames[i].width - 1) / 2., 0, 1, (frames[i].height - 1) / 2., 0, 0, 1};
        centred.push_back(multiply(multiply({1, 0, -rx, 0, 1, -ry, 0, 0, 1}, *relative), ti));
    }
    const auto score = [&](double logarithm, std::vector<double> *focals = nullptr,
                           std::vector<double> *errors = nullptr) {
        const auto fr = std::exp(logarithm) * std::max(frames[reference].width, frames[reference].height);
        double sum = 0;
        for (std::size_t i = 0; i < frames.size(); ++i) {
            auto m = centred[i];
            for (unsigned j = 0; j < 6; ++j)
                m[j] /= fr;
            const auto a = m[0] * m[0] + m[3] * m[3] + m[6] * m[6],
                       b = m[1] * m[1] + m[4] * m[4] + m[7] * m[7],
                       d = m[2] * m[2] + m[5] * m[5] + m[8] * m[8];
            if (!(a + b > 0) || !(d > 0))
                return 1e30;
            // Exact rotational constraints: first two column lengths agree
            // with the third after multiplying by this source's focal.
            const auto fi = std::sqrt(2 * d / (a + b));
            // The profile must not gain artificial curvature from a source
            // focal search bound. Validate source bounds AFTER fitting instead.
            if (!std::isfinite(fi) || !(fi > 0))
                return 1e30;
            for (unsigned j : {0U, 1U, 3U, 4U, 6U, 7U})
                m[j] *= fi;
            const auto det = determinant(m);
            if (!std::isfinite(det) || !det)
                return 1e30;
            for (auto &v : m)
                v /= std::cbrt(det);
            const auto error = orthogonality(m);
            if (!std::isfinite(error))
                return 1e30;
            if (i != reference)
                sum += error * error;
            if (focals)
                focals->push_back(fi);
            if (errors)
                errors->push_back(error);
        }
        return sum / (frames.size() - 1);
    };
    const auto low = std::log(c.minimum_ratio), high = std::log(c.maximum_ratio),
               step = (high - low) / (c.grid_samples - 1);
    std::size_t best = 0;
    double minimum = 1e30;
    for (std::size_t i = 0; i < c.grid_samples; ++i) {
        const auto value = score(low + i * step);
        if (value < minimum) {
            minimum = value;
            best = i;
        }
    }
    if (!best || best + 1 == c.grid_samples) {
        out.fit.status = "focal_minimum_at_search_boundary";
        return out;
    }
    double a = low + (best - 1) * step, b = low + (best + 1) * step;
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
    const auto at = .5 * (a + b), value = score(at), delta = .02;
    out.fit.profile_curvature = (score(at - delta) + score(at + delta) - 2 * value) / (delta * delta);
    if (!std::isfinite(out.fit.profile_curvature) ||
        out.fit.profile_curvature < c.minimum_profile_curvature) {
        out.fit.status = "unobservable_independent_focal_profile";
        return out;
    }
    std::vector<double> errors;
    score(at, &out.pixels, &errors);
    if (out.pixels.size() != frames.size()) {
        out.fit.status = "unresolved_source_focal_profile";
        return out;
    }
    for (std::size_t i = 0; i < frames.size(); ++i) {
        const auto ratio = out.pixels[i] / std::max(frames[i].width, frames[i].height);
        if (ratio < c.minimum_ratio || ratio > c.maximum_ratio) {
            out.fit.status = "source_focal_outside_search_interval";
            return out;
        }
    }
    out.fit.focal_ratio = std::exp(at);
    out.fit.rms_orthogonality_error = std::sqrt(value);
    out.fit.maximum_orthogonality_error = *std::max_element(errors.begin(), errors.end());
    out.fit.available = true;
    out.fit.rotation_compatible = out.fit.maximum_orthogonality_error <= c.maximum_orthogonality_error;
    out.fit.status = out.fit.rotation_compatible ? "identified_independent_focal_rotation_hypothesis"
                                                 : "identified_independent_focals_rotation_not_supported";
    return out;
}
} // namespace
RotationCamera::RotationCamera(PinholeIntrinsics k, const Homography &r, double division)
    : intrinsics_(k), rotation_(r), division_coefficient_(division) {
    dimensions(k.width, k.height);
    if (!std::isfinite(k.fx) || !std::isfinite(k.fy) || !std::isfinite(k.cx) || !std::isfinite(k.cy) ||
        k.fx <= 0 || k.fy <= 0 || k.fx > 1e9 || k.fy > 1e9 || std::abs(k.cx) > 1e9 || std::abs(k.cy) > 1e9)
        throw std::invalid_argument("Invalid declared pinhole calibration");
    const auto dx = std::max(std::abs(-.5 - k.cx), std::abs(double(k.width) - .5 - k.cx));
    const auto dy = std::max(std::abs(-.5 - k.cy), std::abs(double(k.height) - .5 - k.cy));
    aperture_radius_squared_ = dx * dx + dy * dy;
    validate_division_lens(aperture_radius_squared_, division);
    for (auto v : r)
        if (!std::isfinite(v))
            throw std::invalid_argument("Nonfinite camera orientation");
    if (orthogonality(r) > 128 * std::numeric_limits<double>::epsilon() ||
        std::abs(determinant(r) - 1) > 128 * std::numeric_limits<double>::epsilon())
        throw std::invalid_argument("Camera orientation is not a proper orthogonal rotation");
}
std::optional<Direction3d> RotationCamera::original_direction(Point2d p) const {
    if (!std::isfinite(p.x) || !std::isfinite(p.y))
        throw std::invalid_argument("Nonfinite camera pixel");
    const auto &k = intrinsics_;
    if (p.x < -.5 || p.y < -.5 || p.x > double(k.width) - .5 || p.y > double(k.height) - .5)
        return {};
    if (division_coefficient_ == 0)
        return unit(transform(rotation_, {(p.x - k.cx) / k.fx, (p.y - k.cy) / k.fy, 1}));
    const auto ideal =
        division_ideal_offset({p.x - k.cx, p.y - k.cy}, aperture_radius_squared_, division_coefficient_);
    return ideal ? std::optional{unit(transform(rotation_, {ideal->x / k.fx, ideal->y / k.fy, 1}))}
                 : std::nullopt;
}
std::optional<Point2d> RotationCamera::original_coordinate(Direction3d direction) const {
    const auto p = transform(rotation_, unit(direction), true);
    if (!(p.z > 0))
        return {};
    const auto &k = intrinsics_;
    Point2d q{k.fx * p.x / p.z + k.cx, k.fy * p.y / p.z + k.cy};
    if (division_coefficient_ != 0) {
        const auto native = division_native_offset({k.fx * p.x / p.z, k.fy * p.y / p.z},
                                                   aperture_radius_squared_, division_coefficient_);
        if (!native)
            return {};
        q = {native->offset.x + k.cx, native->offset.y + k.cy};
    }
    if (!std::isfinite(q.x) || !std::isfinite(q.y))
        return {};
    // Machine-roundoff enclosure only, not a geometric/pixel quality tolerance.
    const auto tolerance =
        64 * std::numeric_limits<double>::epsilon() *
        std::max({1., double(k.width), double(k.height), std::abs(k.cx), std::abs(k.cy), k.fx, k.fy});
    if (q.x < -.5 - tolerance || q.y < -.5 - tolerance || q.x > double(k.width) - .5 + tolerance ||
        q.y > double(k.height) - .5 + tolerance)
        return {};
    return Point2d{std::clamp(q.x, -.5, double(k.width) - .5), std::clamp(q.y, -.5, double(k.height) - .5)};
}
Direction3d RotationCamera::optical_axis() const { return transform(rotation_, {0, 0, 1}); }
std::uint64_t rotation_camera_fingerprint(const RotationCamera &camera) {
    std::uint64_t hash = 14695981039346656037ULL;
    const auto add = [&](std::uint64_t bits) {
        for (unsigned byte = 0; byte < 8; ++byte) {
            hash ^= (bits >> (8 * byte)) & 255;
            hash *= 1099511628211ULL;
        }
    };
    const auto scalar = [&](double value) { add(std::bit_cast<std::uint64_t>(value == 0 ? 0. : value)); };
    const auto &k = camera.intrinsics();
    add(k.width);
    add(k.height);
    for (auto value : {k.fx, k.fy, k.cx, k.cy})
        scalar(value);
    for (auto value : camera.camera_to_world())
        scalar(value);
    scalar(camera.division_coefficient());
    scalar(camera.aperture_radius_squared());
    return hash;
}
bool rotation_camera_pose_context_matches(std::span<const RotationCamera> cameras,
                                          std::span<const Homography> poses) {
    if (cameras.empty() || cameras.size() > 15 || cameras.size() != poses.size())
        return false;
    std::optional<Homography> reference;
    for (std::size_t f = 0; f < cameras.size(); ++f) {
        if (!invert_homography(poses[f]))
            return false;
        auto inverse_rotation = cameras[f].camera_to_world();
        std::swap(inverse_rotation[1], inverse_rotation[3]);
        std::swap(inverse_rotation[2], inverse_rotation[6]);
        std::swap(inverse_rotation[5], inverse_rotation[7]);
        const auto first = multiply_homographies(poses[f], intrinsic(cameras[f].intrinsics()));
        auto chart = first ? multiply_homographies(*first, inverse_rotation) : std::nullopt;
        if (!chart)
            return false;
        double norm = 0;
        for (auto v : *chart)
            norm += v * v;
        norm = std::sqrt(norm);
        if (!(norm > 0) || !std::isfinite(norm))
            return false;
        for (auto &v : *chart)
            v /= norm;
        if (!reference) {
            reference = *chart;
            continue;
        }
        double same = 0, opposite = 0;
        for (unsigned j = 0; j < 9; ++j) {
            same += std::pow((*chart)[j] - (*reference)[j], 2);
            opposite += std::pow((*chart)[j] + (*reference)[j], 2);
        }
        if (std::sqrt(std::min(same, opposite)) > 4096 * std::numeric_limits<double>::epsilon())
            return false;
    }
    return true;
}
void validate_rotation_camera_config(const RotationCameraConfig &config) {
    if (!config.maximum_polar_iterations || config.maximum_polar_iterations > 64)
        throw std::invalid_argument("Invalid camera polar work budget");
    validate_rotation_focal_config(config.focal);
    if (config.intrinsics != RotationCameraIntrinsics::independent_focal &&
        config.intrinsics != RotationCameraIntrinsics::shared_normalized_focal)
        throw std::invalid_argument("Unknown camera intrinsic model");
}
RotationCameraHypothesis estimate_rotation_cameras(std::span<const SeriesFrame> frames,
                                                   std::span<const Homography> poses, std::size_t reference,
                                                   const RotationCameraConfig &config) {
    validate_rotation_camera_config(config);
    RotationCameraHypothesis out;
    out.reference = reference;
    out.configuration = config;
    out.focal = estimate_rotation_focal(frames, poses, reference, config.focal);
    if (config.intrinsics == RotationCameraIntrinsics::independent_focal) {
        const auto profile = independent_focals(frames, poses, reference, config.focal);
        out.focal = profile.fit;
        out.focal_pixels = profile.pixels;
    } else if (config.intrinsics == RotationCameraIntrinsics::shared_normalized_focal) {
        if (out.focal.available)
            for (const auto &f : frames)
                out.focal_pixels.push_back(out.focal.focal_ratio * std::max(f.width, f.height));
    } else
        throw std::invalid_argument("Invalid camera intrinsic parameter model");
    out.original_poses.assign(poses.begin(), poses.end());
    if (!out.focal.available) {
        out.status = out.focal.status;
        return out;
    }
    const auto inverse = invert_homography(poses[reference]);
    if (!inverse)
        throw std::logic_error("Identified focal reference has no inverse");
    std::vector<PinholeIntrinsics> calibration;
    for (std::size_t i = 0; i < frames.size(); ++i) {
        const auto &f = frames[i];
        const auto focal = out.focal_pixels[i];
        calibration.push_back({f.width, f.height, focal, focal, (f.width - 1) / 2., (f.height - 1) / 2.});
    }
    const auto inverse_k = intrinsic(calibration[reference], true), kref = intrinsic(calibration[reference]);
    for (std::size_t i = 0; i < frames.size(); ++i) {
        const auto relative = multiply_homographies(*inverse, poses[i]);
        if (!relative) {
            out.status = "unresolved_relative_camera_pose";
            return out;
        }
        out.relative_poses.push_back(*relative);
        auto m = multiply(multiply(inverse_k, *relative), intrinsic(calibration[i]));
        const auto det = determinant(m);
        if (!std::isfinite(det) || !det) {
            out.status = "singular_normalized_camera_pose";
            return out;
        }
        for (auto &v : m)
            v /= std::cbrt(det);
        RotationCameraFrameFit fit;
        fit.orthogonality_error = orthogonality(m);
        auto rotation = m;
        while (orthogonality(rotation) > 64 * std::numeric_limits<double>::epsilon() &&
               fit.polar_iterations < config.maximum_polar_iterations) {
            // Generic homography inversion renormalizes its homogeneous gauge.
            // For the polar iteration we explicitly restore the ACTUAL inverse.
            const auto d = determinant(rotation);
            if (!std::isfinite(d) || !d) {
                out.status = "unresolved_polar_inverse";
                return out;
            }
            const Homography inverse_matrix{(rotation[4] * rotation[8] - rotation[5] * rotation[7]) / d,
                                            (rotation[2] * rotation[7] - rotation[1] * rotation[8]) / d,
                                            (rotation[1] * rotation[5] - rotation[2] * rotation[4]) / d,
                                            (rotation[5] * rotation[6] - rotation[3] * rotation[8]) / d,
                                            (rotation[0] * rotation[8] - rotation[2] * rotation[6]) / d,
                                            (rotation[2] * rotation[3] - rotation[0] * rotation[5]) / d,
                                            (rotation[3] * rotation[7] - rotation[4] * rotation[6]) / d,
                                            (rotation[1] * rotation[6] - rotation[0] * rotation[7]) / d,
                                            (rotation[0] * rotation[4] - rotation[1] * rotation[3]) / d};
            Homography next{};
            for (unsigned r = 0; r < 3; ++r)
                for (unsigned c = 0; c < 3; ++c)
                    next[3 * r + c] = .5 * (rotation[3 * r + c] + inverse_matrix[3 * c + r]);
            rotation = next;
            ++fit.polar_iterations;
        }
        fit.polar_residual = orthogonality(rotation);
        if (!std::isfinite(fit.polar_residual) ||
            fit.polar_residual > 64 * std::numeric_limits<double>::epsilon()) {
            out.status = "camera_polar_work_budget_exhausted";
            out.frames.push_back(fit);
            return out;
        }
        out.cameras.emplace_back(calibration[i], rotation);
        out.camera_poses.push_back(multiply(multiply(kref, rotation), intrinsic(calibration[i], true)));
        fit.maximum_reference_chart_displacement = 0;
        for (unsigned y = 0; y <= 8; ++y)
            for (unsigned x = 0; x <= 8; ++x) {
                const Point2d p{-.5 + frames[i].width * double(x) / 8,
                                -.5 + frames[i].height * double(y) / 8};
                const auto a = project(*relative, p), b = project(out.camera_poses.back(), p);
                if (!a || !b) {
                    ++fit.unprojectable_chart_samples;
                    continue;
                }
                ++fit.chart_samples;
                fit.maximum_reference_chart_displacement =
                    std::max(fit.maximum_reference_chart_displacement, std::hypot(a->x - b->x, a->y - b->y));
            }
        out.frames.push_back(fit);
    }
    out.available = true;
    out.rotation_compatible = out.focal.rotation_compatible;
    out.status = out.rotation_compatible ? "rigid_camera_hypothesis_requires_native_image_validation"
                                         : "diagnostic_rigid_projection_original_homographies_incompatible";
    return out;
}
Point2d direction_angles(Direction3d d) {
    d = unit(d);
    auto longitude = (d.x == 0 && d.z == 0) ? 0 : std::atan2(d.x, d.z);
    if (longitude >= pi)
        longitude = -pi;
    return {longitude, std::atan2(-d.y, std::hypot(d.x, d.z))};
}
Direction3d angles_direction(Point2d a) {
    if (!std::isfinite(a.x) || !std::isfinite(a.y) || a.x < -pi || a.x > pi || a.y < -pi / 2 || a.y > pi / 2)
        throw std::invalid_argument("Invalid spherical direction angles");
    if (std::abs(a.y) == pi / 2)
        return {0, a.y > 0 ? -1. : 1., 0};
    const auto c = std::cos(a.y);
    return {c * std::sin(a.x), -std::sin(a.y), c * std::cos(a.x)};
}
Point2d equirectangular_coordinate(Direction3d d, std::size_t width, std::size_t height) {
    equirectangular_size(width, height);
    const auto a = direction_angles(d);
    return {(a.x / (2 * pi) + .5) * width - .5, (.5 - a.y / pi) * height - .5};
}
Direction3d equirectangular_direction(Point2d p, std::size_t width, std::size_t height) {
    equirectangular_size(width, height);
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || p.x < -.5 || p.y < -.5 || p.x > double(width) - .5 ||
        p.y > double(height) - .5)
        throw std::invalid_argument("Equirectangular pixel is outside the direction chart");
    return angles_direction({((p.x + .5) / width - .5) * 2 * pi, (.5 - (p.y + .5) / height) * pi});
}
} // namespace panorama
