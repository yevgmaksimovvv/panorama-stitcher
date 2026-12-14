# OpenCV DIS CPU source port

Upstream: [OpenCV 4.12.0](https://github.com/opencv/opencv/tree/4.12.0),
annotated tag object `cbee6841638edb6fbc8110df7cd52bb8e3d66211`.

| Upstream source | SHA-256 before adaptation |
| --- | --- |
| `modules/video/src/dis_flow.cpp` | `4818e89a4044e5bcc1feaab559569ec4b05f5fe3a2932cabcc77c0b1cf3af024` |
| `modules/video/src/variational_refinement.cpp` | `bddc0e978ebc0b7a0ce9c8798350c11cd9b19cd5f1f286ef76f99f9fec418d90` |
| `LICENSE` | `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30` |

The copyright and redistribution notices in both original source files
are retained. The upstream `LICENSE` is included unchanged.

Adaptations: the CPU code uses public OpenCV headers through
`opencv_dis_precomp.hpp`. The two factories and their implementation
classes have project-unique names to coexist with the static video
archive used by the existing sparse PyrLK path. The OpenCL dispatch and
generated kernel-header dependency are not built; the numerical CPU
path and the preset values are unchanged. `opencv_dis_cpu.hpp` and
`opencv_dis_precomp.hpp` are project-owned adapters.

The pipeline calls the locally compiled CPU factory through
`src/fisheye_factory_dense_ring.inc`. The existing independent ring
folds and native seam checks still decide whether the result is usable.
