# OpenCV inpainting source port

- OpenCV `4.12.0`, commit [49486f61fb25722cbcf586b7f4320921d46fb38e](https://github.com/opencv/opencv/tree/49486f61fb25722cbcf586b7f4320921d46fb38e):
  [modules/photo/src/inpaint.cpp](https://github.com/opencv/opencv/blob/49486f61fb25722cbcf586b7f4320921d46fb38e/modules/photo/src/inpaint.cpp), original SHA-256 `15c66e1f742fd8a08590996e80e06895c5355126bd9457ab613be03179019734`.
- OpenCV Contrib `4.12.0`, commit [d943e1d61c8bc556a13783e1546ee7c1a9e0b1cf](https://github.com/opencv/opencv_contrib/tree/d943e1d61c8bc556a13783e1546ee7c1a9e0b1cf):
  [modules/xphoto/src/inpainting.cpp](https://github.com/opencv/opencv_contrib/blob/d943e1d61c8bc556a13783e1546ee7c1a9e0b1cf/modules/xphoto/src/inpainting.cpp), original SHA-256 `3ffb02489304b8d9c176c5e1cbc0bd52b00b073affe18ffcfc7dc8d8e1a159aa`.
  The companion headers `advanced_types.hpp`, `annf.hpp`, `blending.hpp`,
  `gcgraph.hpp`, `norm2.hpp`, `photomontage.hpp` and `whs.hpp` come
  from the same directory and are copied byte-for-byte.

The original file-level copyrights and notices remain in place; see also
the upstream top-level [LICENSE](LICENSE).

Local changes:

- `inpaint.cpp`: use public OpenCV headers instead of the module's private
  precompiled header, remove private instrumentation, and put the entry
  point and mode constants in the local namespace. Both algorithm bodies
  are preserved.
- `shift_map.cpp`: keep the entire implementation of `shiftMapInpaint`,
  with its original parameters. Replace xphoto's unrelated algorithm and
  type dispatch with a local wrapper for the only input type used here
  (8-bit, three-channel Lab); allocate the destination as upstream did.
  Frequency-selective reconstruction is not used or copied.
- `opencv_inpaint.hpp` and the CMake target are local integration code.
  Image-domain selection, perspective reprojection, synthetic masks,
  composite policy and tests belong to the prototype, not OpenCV.

`missing_frame_preview` links the locally built static target. It uses
public OpenCV core, imgproc and imgcodecs primitives but does not load the
photo or xphoto inpainting libraries.
