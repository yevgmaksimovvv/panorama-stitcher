# Insta360 V1 polynomial projection

The optical table entry 19, reference field of view and normalization are
adapted from [OpenSpeleo/insta360-rs](https://github.com/OpenSpeleo/insta360-rs)
revision c238bd9f2d2fad8af6a8df5d5e5455bc1950f193, file
[src-rust/calibration/polynomial.rs](https://github.com/OpenSpeleo/insta360-rs/blob/c238bd9f2d2fad8af6a8df5d5e5455bc1950f193/src-rust/calibration/polynomial.rs).
Upstream is distributed under Apache-2.0. See LICENSE.md.

The C++ port retains only this optical entry and evaluates its normalized
radius directly in degrees. Calibration parsing, the stored-angle convention,
measured camera apertures, and overlap verification are part of this project.
The V1 stored-angle hypothesis follows the documented
[web360 calibration convention](https://github.com/bvdmitri/web360/blob/main/docs/FORMAT-insta360.md#calibration);
no web360 code is included. No vendor binary or calibration database is
bundled. The port describes one supported V1 optical profile.
