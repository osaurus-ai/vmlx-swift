# Granite Docling v2 fixtures

The references are mlx-vlm 0.8.2 (`mlx_vlm/models/granite_docling`), Pillow 12.0 and transformers, the versions
pinned in each script's inline header. Run a script with any tool that reads PEP 723 headers, for example
`uv run --no-project <script> ...`.

- `generate_model_fixture.py --output DIR` builds the model from a tiny configuration with deterministic synthetic
  weights. It runs on the CPU in float32. The weights and pixels are float16-exact values, stored as float16. The
  output goes to `Tests/VMLXLinuxTests/Fixtures/GraniteDocling`: `config.json`, `model-weights.safetensors` and
  `model-reference.{json,safetensors}`.
- `generate_processor_fixture.py --output DIR` writes `processor-reference.{json,safetensors}`: Pillow bicubic
  resizes, an RGBA page over white, tile grids under both checkpoints' settings, page prompts, and one page tiled
  with 32-pixel tiles.
- `generate_bundle_fixtures.py --model BUNDLE --out DIR --vision-act tanh32 PAGE...` runs a released bundle on
  the GPU. Its output stays outside the repository. `GraniteDoclingBundleTests` reads it, with
  `GRANITE_DOCLING_BUNDLE=BUNDLE GRANITE_DOCLING_REF=DIR/<bundle>/tanh32`.

- `generate_torch_fixtures.py --model BUNDLE --out DIR PAGE...` runs transformers' `GraniteDoclingForConditionalGeneration`,
  IBM's PyTorch implementation, in float32 on the CPU, on the bundle's own weights: keys mapped back, the patch
  convolution in PyTorch's layout, 8-bit weights dequantized in float32. It writes the same fixture format to
  `DIR/<bundle>/torch-f32`, so `GraniteDoclingBundleTests` with `GRANITE_DOCLING_FP32=1` checks the Swift port against
  IBM's code directly. `--erf` swaps in the erf GELU, to measure that choice inside IBM's implementation.

mlx-vlm 0.8.2 computes the vision MLP with the erf GELU, but the checkpoints declare
`hidden_act: gelu_pytorch_tanh`. The Swift port follows the checkpoints: the tanh approximation, in float32 as
PyTorch computes it. `generate_model_fixture.py` swaps that one activation. `generate_bundle_fixtures.py` swaps it
with `--vision-act tanh32`; `--vision-act precise` keeps mlx-vlm's activation, to measure the difference. `--float32`
upcasts the weights, for the comparison that decides (bfloat16 runs differ from each other by more than a port's error).

Before replacing a committed fixture, compare every tensor's name, shape, dtype and value with the new one.
