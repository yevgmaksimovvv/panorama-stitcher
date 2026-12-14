# Scalar median of nine samples

OpenCV **4.12.0**, [modules/imgproc/src/median_blur.simd.hpp](https://github.com/opencv/opencv/blob/4.12.0/modules/imgproc/src/median_blur.simd.hpp).
Upstream file SHA-256: `92945babdfd756a28019ea93c3d3f89efd3b243329a8edf5096aa337b879407c`. The upstream header notice is retained in
`median9.hpp`; the top-level OpenCV license is included in `LICENSE`.

Only the 19 scalar comparisons in the 3×3 path of `medianBlur_SortNet` were
copied. This header uses a local compare-exchange instead of the private
lookup table, takes nine 8-bit values and returns the fifth order statistic.
The wrapping, polar reflection, brightness hypothesis, evidence tests,
component selection and provenance are project code. No SIMD dispatch, image
loader, histogram implementation or additional model is required.
