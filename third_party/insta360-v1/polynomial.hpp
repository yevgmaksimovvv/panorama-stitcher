// SPDX-License-Identifier: Apache-2.0
// Adapted from OpenSpeleo/insta360-rs, src-rust/calibration/polynomial.rs.
// Exact upstream revision and the extent of the port are recorded in NOTICE.md.
#pragma once

namespace panorama::third_party::insta360_v1 {

constexpr double reference_half_angle = 100.;

constexpr double lens_19_polynomial(double degrees) {
    return degrees * (0.024134 + degrees * (-7.4557e-05
        + degrees * (2.0846e-06 - degrees * 1.4576e-08)));
}

constexpr double lens_19_radius_ratio(double degrees) {
    return lens_19_polynomial(degrees) / lens_19_polynomial(reference_half_angle);
}

} // namespace panorama::third_party::insta360_v1
