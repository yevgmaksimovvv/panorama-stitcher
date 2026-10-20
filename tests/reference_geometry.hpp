#pragma once
#include "reference.hpp"
#include <optional>

namespace reference {
struct PlanarPair {
    double ax, ay, bx, by;
};
using Matrix3 = std::array<double, 9>;
struct AlignmentAuditOracle {
    bool available = false;
    std::vector<double> errors;
    std::size_t inliers = 0;
    double ratio = 0, hull_left = 0, hull_right = 0, median_error = -1, p95_error = -1;
    std::vector<std::array<double, 2>> conflicts;
};
AlignmentAuditOracle alignment_audit_oracle(std::span<const PlanarPair> points, const std::optional<Matrix3> &model,
                                            std::size_t aw, std::size_t ah, std::size_t bw, std::size_t bh,
                                            double threshold = 2.5);
// Independent inhomogeneous 8-parameter least squares with Householder QR.
// Unlike production homogeneous DLT, this oracle assumes normalized h33 != 0.
std::optional<Matrix3> qr_homography(std::span<const PlanarPair> pairs);
std::optional<std::array<float, 81>> projective_patch_oracle(const Plane &target, const Matrix3 &h, double ax,
                                                             double ay, double bx, double by, std::size_t radius = 12,
                                                             double floor = .01);
struct RegisteredOracle {
    std::vector<std::uint8_t> checkerboard, overlay, difference, coverage;
    Plane luminance_error;
    std::size_t overlap = 0;
};
RegisteredOracle registration_oracle(std::span<const std::uint8_t> a, std::size_t aw, std::size_t ah,
                                     std::span<const std::uint8_t> b, std::size_t bw, std::size_t bh, const Matrix3 &h);
struct CompositeOracle {
    std::size_t width, height;
    long long origin_x, origin_y;
    std::vector<std::uint8_t> rgb, valid;
};
CompositeOracle composite_oracle(std::span<const std::uint8_t> source, std::size_t sw, std::size_t sh,
                                 std::span<const std::uint8_t> target, std::size_t tw, std::size_t th, const Matrix3 &h,
                                 const std::array<double, 3> &gain, const std::array<double, 3> &bias,
                                 const Plane &alpha, const std::array<double, 3> &highlight,
                                 const std::array<std::size_t, 3> &highlight_samples,
                                 const std::array<double, 3> &target_gain = {1, 1, 1},
                                 const std::array<double, 3> &target_bias = {});
} // namespace reference
