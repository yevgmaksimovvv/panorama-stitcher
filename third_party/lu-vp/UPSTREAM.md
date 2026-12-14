# Vanishing directions for rectified structural hypotheses

C++ translation of selected routines by Raymond (Ray) Phan, distributed under
the [MIT license](LICENSE). Upstream: [XiaohuLuVPDetection](https://github.com/rayryeng/XiaohuLuVPDetection/blob/56b8a2b3c5a12f02430d3d4c4612aaff79d2e6ed/lu_vp_detect/vp_detection.py)
at `56b8a2b3c5a12f02430d3d4c4612aaff79d2e6ed`.

- Input: `lu_vp_detect/vp_detection.py` (SHA-256 `27a75756d632ab43d17634e9edab1b6334f06ec220d7d9d61cda1bf1aa90c911`),
  `LICENSE` (SHA-256 `dcb0b1b8013585c86b6ee9f3a4660333398d177f0445ee4f8d6582bc5bc1926e`).
- Translated the two-line hypothesis search, spherical voting grid, winning
  triad and line grouping into `vanishing.cpp`, with the interface in
  `vanishing.hpp`. The WACV 2017 method is by Lu, Yao, Li, Liu and Zhang.
- Differences: the caller supplies measured LSD segments; no Python, GUI or
  image file handling. Uses OpenCV C++ vectors and double precision, streams
  the votes, deterministic sampling with bounded retries, no result for
  degenerate input. The application handles reflection, masking and blending.
  This port is not a copy of the GPL C++ repository.
