# /// script
# requires-python = ">=3.12"
# dependencies = ["mlx-vlm==0.8.2", "pillow"]
# ///
"""Reference outputs of mlx-vlm 0.8.2 on a released Granite Docling v2 bundle, for
Tests/MLXLMTests/GraniteDoclingBundleTests.swift (GRANITE_DOCLING_BUNDLE, GRANITE_DOCLING_REF).

For each page and route this writes <out>/<model>/<vision-act>/<page>-<route>.safetensors and
a .json next to it, stage by stage, so a mismatch in Swift can be placed:

  processor  input_ids, pixel_values (tiles, 3, 512, 512, float32), rows, cols
  router     router_logit, router_fine (500M only; same for every route of a page)
  vision     encoded (post-layernorm encoder output), image_features, deepstack (tiles*tokens, taps, hidden)
  language   last_logits (first step, float32), greedy (token ids of a greedy decode)

--vision-act: "precise" is mlx-vlm as shipped (erf GELU in the vision MLP). "tanh32" matches the
checkpoint's hidden_act gelu_pytorch_tanh as transformers computes it: the tanh approximation, in
float32 for bfloat16 input. The language model and the connector are the same in both.

Usage: generate_bundle_fixtures.py --model DIR --out DIR [--vision-act precise|tanh32] [--max-tokens N] PAGE...
Pages are PNG files; the JSON records their absolute paths, which the Swift test opens.
"""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from PIL import Image

from mlx.utils import tree_map

from mlx_vlm import load
from mlx_vlm.prompt_utils import apply_chat_template


def tanh32_gelu(x: mx.array) -> mx.array:
    return nn.gelu_approx(x.astype(mx.float32)).astype(x.dtype)


def set_vision_act(model, act: str) -> None:
    if act == "precise":
        return
    for layer in model.vision_model.encoder.layers:
        layer.mlp.activation_fn = tanh32_gelu


def greedy(model, input_ids, pixel_values, kwargs, max_tokens, eos):
    cache = model.language_model.make_cache()
    out = model(input_ids, pixel_values, cache=cache, **kwargs)
    first = out.logits[0, -1].astype(mx.float32)
    token = mx.argmax(out.logits[:, -1], axis=-1)
    tokens = []
    for _ in range(max_tokens):
        t = token.item()
        tokens.append(t)
        if t in eos:
            break
        out = model.language_model(token[None], cache=cache)
        token = mx.argmax(out.logits[:, -1], axis=-1)
    return first, tokens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vision-act", default="precise", choices=["precise", "tanh32"])
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--cpu", action="store_true", help="smoke runs only; fixtures come from the GPU")
    ap.add_argument("--float32", action="store_true",
                    help="upcast every half-precision parameter: implementations agree to rounding, not to bf16 noise")
    ap.add_argument("pages", nargs="+")
    a = ap.parse_args()
    if a.cpu:
        mx.set_default_device(mx.cpu)

    model, processor = load(a.model)
    set_vision_act(model, a.vision_act)
    if a.float32:
        half = (mx.bfloat16, mx.float16)
        model.update(tree_map(lambda x: x.astype(mx.float32) if x.dtype in half else x, model.parameters()))
        mx.eval(model.parameters())
    cfg = model.config
    eos = {cfg.eos_token_id} if isinstance(cfg.eos_token_id, int) else set(cfg.eos_token_id or [])
    prompt = apply_chat_template(processor, cfg, "<doclang>", num_images=1)
    has_router = "density_router" in model
    out_dir = Path(a.out) / Path(a.model).name / (
        a.vision_act + ("-f32" if a.float32 else "") + ("-cpu" if a.cpu else ""))
    out_dir.mkdir(parents=True, exist_ok=True)

    for page in (Path(p).resolve() for p in a.pages):
        image = Image.open(page)
        tiles = processor.image_processor(image, return_tensors="np")
        pv = mx.array(tiles["pixel_values"])
        pam = mx.array(tiles["pixel_attention_mask"])
        router = {}
        if has_router:
            real, per_sample = model._real_tiles(pv, pam)
            hidden, _ = model.vision_model.encode(
                real.astype(model.vision_model.embeddings.patch_embedding.weight.dtype)
            )
            logit = model.density_router(hidden, per_sample)
            router = {
                "router_logit": logit.astype(mx.float32),
                "router_fine": (mx.sigmoid(logit) >= cfg.density_router_threshold),
            }
        routes = [False, True] if model.vision_model.config.use_fine_route else [False]
        for fine in routes:
            name = f"{page.stem}-{'fine' if fine else 'coarse'}"
            inputs = processor(images=[image], text=[prompt], fine_route=fine, return_tensors="np")
            input_ids = mx.array(inputs["input_ids"])
            pixel_values = mx.array(inputs["pixel_values"])
            kwargs = {"pixel_attention_mask": mx.array(inputs["pixel_attention_mask"])}
            if fine:
                kwargs["tile_fine_mask"] = mx.array(inputs["tile_fine_mask"])
            real, _ = model._real_tiles(pixel_values, kwargs["pixel_attention_mask"])
            encoded, _ = model.vision_model.encode(
                real.astype(model.vision_model.embeddings.patch_embedding.weight.dtype)
            )
            features, deepstack, _ = model.encode_images(pixel_values, **kwargs)
            first, tokens = greedy(model, input_ids, pixel_values, kwargs, a.max_tokens, eos)
            text = processor.tokenizer.decode(tokens)
            arrays = {
                "input_ids": input_ids.astype(mx.int32),
                "pixel_values": pixel_values[0, : real.shape[0]].astype(mx.float32),
                # Model outputs in their own dtype (bfloat16 for the bundles): lossless and half the size.
                "encoded": encoded,
                "image_features": features,
                "deepstack": deepstack,
                "last_logits": first,
                "greedy": mx.array(tokens, dtype=mx.int32),
                **router,
            }
            mx.save_safetensors(str(out_dir / f"{name}.safetensors"), arrays)
            meta = {
                "model": a.model,
                "page": str(page),
                "page_size": list(image.size),
                "route": "fine" if fine else "coarse",
                "vision_act": a.vision_act,
                "float32": a.float32,
                "mlx_vlm": "0.8.2",
                "prompt": prompt,
                "grid": list(processor.image_processor.get_tile_grid(image.height, image.width)),
                "tiles": int(real.shape[0]),
                "prompt_tokens": int(input_ids.shape[1]),
                "router_fine": bool(router["router_fine"].item()) if has_router else None,
                "router_prob": float(mx.sigmoid(router["router_logit"]).item()) if has_router else None,
                "greedy_tokens": len(tokens),
                "text": text,
            }
            (out_dir / f"{name}.json").write_text(json.dumps(meta, indent=1))
            print(f"{name}: tiles {meta['tiles']} grid {meta['grid']} prompt {meta['prompt_tokens']} "
                  f"router {meta['router_prob']} tokens {len(tokens)}: {text[:120]!r}", flush=True)


if __name__ == "__main__":
    main()
