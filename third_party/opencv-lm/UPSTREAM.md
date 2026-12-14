# Bounded calibration fallback

OpenCV 4.12.0, [modules/calib3d/src/levmarq.cpp](https://github.com/opencv/opencv/blob/4.12.0/modules/calib3d/src/levmarq.cpp).
Upstream SHA-256 `b772e92305d1a845af1d0382d9f25db571d68a0f12a11fbea5455a929df7e6f2`.
The original Intel / OpenCV Foundation and Miroslav Balda notices are preserved
in `bounded_lm.cpp`. The top-level OpenCV license is included in `LICENSE`.

`bounded_lm.cpp` adapts the CPU iteration of `LMSolverImpl::run` for one
double-precision column vector. `bounded_lm.hpp` is the project interface.
Reuses OpenCV matrices, the project calibration callback and its Jacobian.
A rejected **trial** increases damping instead of terminating the fit. Invalid
starting states, invalid Jacobians and exhausted iteration budgets are not
accepted. Keeps the caller's parameters unchanged on failure. No private OpenCV
headers, factory registration, debug printing or copied image I/O.
