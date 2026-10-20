#pragma once
#include "panorama/geometry.hpp"
#include "panorama/image.hpp"
#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace panorama::response {
inline constexpr std::size_t maximum_knots = 17;
using Basis = std::array<double, maximum_knots>;
using Colour = std::array<double, 3>;
struct CurveConfig {
    std::size_t knots = 9, minimum_training = 128, minimum_validation = 32;
    std::size_t iterations = 8, maximum_qp_iterations = 256, minimum_knot_windows = 8;
    double minimum_slope = 1. / 64, maximum_slope = 64;
    double curvature_weight = 1e-4, ridge_weight = 1e-8;
    double minimum_correlation = .94, median_limit = .002, p95_limit = .005;
};
struct CurveObservation {
    Basis basis{};
    double target = 0, native_quantization = 0;
    bool validation = false, eligible = true;
};
struct ResponseCurve {
    std::size_t knots = 0;
    Basis values{};
    std::array<std::size_t, maximum_knots> training_windows{};
    std::array<bool, maximum_knots> measured{};
    double minimum_slope = 0, maximum_slope = 0;
};
struct CurveFit {
    bool available = false, supported = false;
    bool validation_limits_informative = false;
    bool data_rank_converged = false;
    std::string_view status = "not_processed";
    ResponseCurve curve;
    std::size_t training = 0, validation = 0, unknown_validation = 0, qp_iterations = 0, data_rank = 0;
    double correlation = -1, median = -1, p95 = -1, maximum_roundoff_clamp = 0;
    double maximum_kkt_error = -1;
    std::vector<double> residuals;
};
void validate_curve_config(const CurveConfig &config);
void validate_curve(const ResponseCurve &curve);
Basis response_basis(double native_linear_value, std::size_t knots);
CurveFit fit_response_curve(std::span<const CurveObservation> observations, const CurveConfig &config = {});
// Candidate evaluation is mathematically bounded; it does not certify evidence.
double evaluate_candidate(const ResponseCurve &curve, double native_linear_value);
std::optional<double> measured_response(const ResponseCurve &curve, double native_linear_value);
std::optional<double> invert_measured_response(const ResponseCurve &curve, double mapped_value);

struct BasisWindow {
    Basis basis{};
    double raw_mean = 0;
    double mass_roundoff = 0;
    bool source_working_range = true;
};
struct CurveColourSample {
    Colour value{};
    std::uint8_t measured_channels = 0;
};
class PreparedCurveImage;
class NativeCurveImage {
  public:
    explicit NativeCurveImage(const RgbImage &image, std::size_t knots = 9);
    [[nodiscard]] std::size_t width() const noexcept { return width_; }
    [[nodiscard]] std::size_t height() const noexcept { return height_; }
    // Basis is formed at original native pixels, BEFORE geometric interpolation.
    [[nodiscard]] std::optional<BasisWindow> window(const Homography &target_to_source, Point2d target,
                                                    std::size_t channel, std::size_t radius = 3) const;
    [[nodiscard]] PreparedCurveImage prepare_candidates(const std::array<ResponseCurve, 3> &curves) const;
    // source -> common reference -> target, at ORIGINAL native pixels.
    // Unmeasured or out-of-inverse-domain values remain explicitly unknown.
    [[nodiscard]] PreparedCurveImage prepare_composed(const std::array<ResponseCurve, 3> &source_to_reference,
                                                      const std::array<ResponseCurve, 3> &target_to_reference) const;

  private:
    friend class PreparedCurveImage;
    std::size_t width_, height_, knots_;
    std::vector<std::array<float, 3>> pixels_;
};
class PreparedCurveImage {
  public:
    // Original pixels were transformed to floating-point colours; no RGB8
    // correction is resampled. This performs the one geometric interpolation.
    [[nodiscard]] std::optional<CurveColourSample> sample_candidate(Point2d source) const;
    [[nodiscard]] std::optional<Colour> sample_supported_rgb(Point2d source) const;
    [[nodiscard]] std::optional<CurveColourSample> window(const Homography &target_to_source, Point2d target,
                                                          std::size_t radius = 3) const;

  private:
    friend class NativeCurveImage;
    std::size_t width_ = 0, height_ = 0;
    std::vector<Colour> pixels_;
    std::vector<std::uint8_t> measured_;
};
} // namespace panorama::response
