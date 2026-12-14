# OpenCV affine ECC source port

From OpenCV 4.12.0, [modules/video/src/ecc.cpp](https://github.com/opencv/opencv/blob/49486f61fb25722cbcf586b7f4320921d46fb38e/modules/video/src/ecc.cpp)
at 49486f61fb25722cbcf586b7f4320921d46fb38e.
Upstream blob eede0e7071c2ffe76650a76b8fbb64a33640a73b,
SHA-256 a0f36ae6677368e6632c18f58c222130b726822b4287e40762dc1d4a328ab0f2.
The original file-level notice and upstream [LICENSE](LICENSE) are preserved.

Only the affine path of findTransformECC and its image Jacobian, projection and
matrix update are compiled. Private headers were replaced by public OpenCV
Core/Imgproc. The local API takes Mat objects, requires an initialized six-parameter
transform and validates dimensions. Unused motion models, convenience overload
and computeECC were removed. The project computes the rectified evidence,
field-of-view masks, acceptance tests and synthesis; none are part of upstream.
This port requires neither a video backend nor a neural model.
