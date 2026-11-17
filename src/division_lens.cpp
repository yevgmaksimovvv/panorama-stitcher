#include "panorama/division_lens.hpp"
#include <cmath>
#include <limits>
#include <stdexcept>

namespace panorama {
bool division_lens_domain_supported(double radius_squared, double beta) noexcept {
    if (!std::isfinite(radius_squared) || radius_squared <= 0 || !std::isfinite(beta) || std::abs(beta) >= 1)
        return false;
    // At the disk boundary the inverse discriminant is ((1-beta)/(1+beta))^2.
    // Certify it above the double roundoff enclosure, not just mathematically
    // positive. A nearly folded lens must not acquire a fabricated inverse.
    return beta <= 0 ||
           (1 - beta) * (1 - beta) > 128 * std::numeric_limits<double>::epsilon() * (1 + beta) * (1 + beta);
}
void validate_division_lens(double radius_squared, double beta) {
    if (!division_lens_domain_supported(radius_squared, beta))
        throw std::invalid_argument("Division lens is not invertible on its complete aperture disk");
}
std::optional<Point2d> division_ideal_offset(Point2d native, double radius_squared, double beta) {
    validate_division_lens(radius_squared, beta);
    if (!std::isfinite(native.x) || !std::isfinite(native.y))
        throw std::invalid_argument("Nonfinite division lens coordinate");
    const auto denominator = 1 + beta * (native.x * native.x + native.y * native.y) / radius_squared;
    if (!(denominator > 0) || !std::isfinite(denominator))
        return {};
    return Point2d{native.x / denominator, native.y / denominator};
}
std::optional<DivisionLensProjection> division_native_offset(Point2d ideal, double radius_squared,
                                                             double beta) {
    validate_division_lens(radius_squared, beta);
    if (!std::isfinite(ideal.x) || !std::isfinite(ideal.y))
        throw std::invalid_argument("Nonfinite division lens coordinate");
    const auto rho = (ideal.x * ideal.x + ideal.y * ideal.y) / radius_squared;
    const auto discriminant = 1 - 4 * beta * rho;
    if (!(discriminant > 0) || !std::isfinite(discriminant))
        return {};
    const auto root = std::sqrt(discriminant), scale = 2 / (1 + root);
    const auto derivative_rho = beta * scale * scale / root;
    const auto derivative_beta = rho * scale * scale / root;
    DivisionLensProjection out;
    out.offset = {scale * ideal.x, scale * ideal.y};
    out.jacobian = {{{scale + ideal.x * derivative_rho * 2 * ideal.x / radius_squared,
                      ideal.x * derivative_rho * 2 * ideal.y / radius_squared},
                     {ideal.y * derivative_rho * 2 * ideal.x / radius_squared,
                      scale + ideal.y * derivative_rho * 2 * ideal.y / radius_squared}}};
    out.coefficient_derivative = {ideal.x * derivative_beta, ideal.y * derivative_beta};
    for (const auto &row : out.jacobian)
        for (auto v : row)
            if (!std::isfinite(v))
                return {};
    if (!std::isfinite(out.offset.x) || !std::isfinite(out.offset.y) ||
        !std::isfinite(out.coefficient_derivative.x) || !std::isfinite(out.coefficient_derivative.y))
        return {};
    return out;
}
} // namespace panorama
