# Optional Big-LaMa inpainting model

- Code and trained network: https://github.com/advimman/lama (Apache-2.0).
- ONNX weights: https://huggingface.co/Carve/LaMa-ONNX/tree/c3c0c9e468934d62e79c329e35d82dd09ff8c444
  (`lama_fp32.onnx`, SHA-256 `1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6`).
- The weights and ONNX Runtime SDK are not vendored. `src/fisheye_gap/lama_runtime.*`
  adapts this exported network's tensor interface to the existing C++ masks;
  it does not reimplement or train the network. Tested with ONNX Runtime 1.23.2.

Configure with the ordinary experimental sphere-gap options and the explicit
`-DPANORAMA_SPHERE_GAP_ONNX_ROOT=/path/to/onnxruntime-sdk`. To opt in for a
run, use `--export --experiment-sphere-gap-lama /path/to/lama_fp32.onnx`
with the desired separate-JPEG stitch options. Without this flag the sphere
stage does not use a model. Recorded RGB, visibility and geometry proofs are
unchanged. Any approved prediction is an unverified synthetic preview only.

## Optical margin in diagnostic component previews

With automatic or mixed calibration, add `--experiment-lama-rim-context`
to `--experiment-sphere-gap-component-lama MODEL.onnx` to keep the optical
falloff of measured circular lenses out of the model's input. The mixed
renderer excludes a ray only when its owner is on the measured margin and
there is no interior alternative. Other routes keep the original predictor.
The guard is twice the difference between the measured and usable radius of
that lens. No image name or manually drawn mask is used.

`result/component-rim-context.png` is an **input exclusion mask**, not a
synthesis mask. The separate `sphere-gap/component-preview/preview.png`
may change only pixels marked in its `synthetic-mask.png`. The fitted
visibility ledger, strict PNG, registration and publication decision are
not changed by this option. Large generated areas can have plausible
colours and still omit or invent objects.
