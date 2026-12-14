# OpenCV GrabCut

Source: [opencv/opencv, tag 4.12.0](https://github.com/opencv/opencv/tree/4.12.0),
commit `49486f61fb25722cbcf586b7f4320921d46fb38e`. Upstream file notices and the top-level LICENSE are retained.

| Upstream path | Original SHA-256 |
| --- | --- |
| `modules/imgproc/src/grabcut.cpp` | `3f0beac701baf341ca48d18c000ee85926f089786254fcd1805572ebeed3b5ff` |
| `modules/imgproc/include/opencv2/imgproc/detail/gcgraph.hpp` | `e9e67386e93dd84a428af70e31313a0240a4df982f6c184d50180d9d6c2ea2f9` |
| `LICENSE` | `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30` |

The graph implementation and mixture estimation are upstream code. Local integration replaces the private
precompiled header with public headers, includes the pinned graph header locally, removes OpenCV's private
instrumentation macro and gives the exported function its own namespace. `grab_cut.hpp` is the project adapter.
Seed selection from overlap, angular reprojection, source bookkeeping and publication policy are project code.
