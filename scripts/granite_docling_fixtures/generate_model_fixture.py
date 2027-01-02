# /// script
# requires-python = ">=3.12"
# dependencies = ["mlx-vlm==0.8.2"]
# ///
"""Tiny-weight reference fixture for the Granite Docling v2 port.

Builds mlx-vlm 0.8.2's granite_docling model with a small configuration and deterministic
synthetic weights, runs it on the CPU in float32, and writes every stage the Swift port
must reproduce:

  config.json                  the model configuration, in the bundle format
  model-weights.safetensors    the synthetic weights, under the bundle's key names
  model-reference.safetensors  inputs and outputs (printed when it runs)
  model-reference.json         provenance and the prompts

The vision MLP uses the tanh approximation of GELU in float32, as the checkpoints'
hidden_act gelu_pytorch_tanh and transformers do; mlx-vlm 0.8.2 itself uses the erf form
there, so the generator replaces that one activation.

Usage: generate_model_fixture.py --output DIR
"""

import argparse
import hashlib
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

from importlib.metadata import version
from mlx_vlm.models.granite_docling import Model, ModelConfig
from mlx_vlm.models.granite_docling.granite_docling import _expand_routed_prompt

IMAGE = 200  # image_token_id
FAKE, GLOBAL, NEWLINE = 201, 202, 10
ROW_COL = {(r, c): 210 + 4 * r + c for r in range(4) for c in range(4)}

CONFIG = {
    "model_type": "granite_docling",
    "image_token_id": IMAGE,
    "eos_token_id": 1,
    "density_router_hidden_size": 16,
    "density_router_threshold": 0.5,  # replaced below, between the two pages' probabilities
    "tie_word_embeddings": True,
    "text_config": {
        "model_type": "granite_docling_text",
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-5,
        "vocab_size": 256,
        "max_position_embeddings": 4096,
        "embedding_multiplier": 12.0,
        "logits_scaling": 4.0,
        "residual_multiplier": 0.263,
        "attention_multiplier": 0.0625,
        "rope_parameters": {"rope_theta": 10000000.0, "rope_type": "default"},
        "tie_word_embeddings": True,
        "num_mtp_layers": 0,
    },
    "vision_config": {
        "model_type": "granite_docling_vision",
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_channels": 3,
        "image_size": 64,
        "patch_size": 8,
        "layer_norm_eps": 1e-6,
        "out_hidden_size": 64,
        "scale_factor": 4,
        "deepstack_visual_indexes": [0, 2, 3],
        "use_fine_route": True,
        "hidden_act": "gelu_pytorch_tanh",
    },
}


def tanh32_gelu(x):
    return nn.gelu_approx(x.astype(mx.float32)).astype(x.dtype)


def synthetic_weights(model, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for key, value in tree_flatten(model.parameters()):
        shape = value.shape
        leaf = key.rsplit(".", 1)[-1]
        norm = any(part in key for part in ("norm", "ln_", "layer_norm"))
        if leaf == "bias":
            w = 0.05 * rng.standard_normal(shape)
        elif norm:
            w = 1.0 + 0.1 * rng.standard_normal(shape)
        else:
            fan_in = int(np.prod(shape[1:])) if len(shape) > 1 else shape[0]
            w = rng.standard_normal(shape) / np.sqrt(fan_in)
        # float16-exact values: stored as float16, computed in float32, with no rounding between.
        out.append((key, mx.array(w.astype(np.float16).astype(np.float32))))
    return out


def page_tokens(rows, cols, per_tile):
    """The token ids of one page, as GraniteDoclingProcessor._page_prompt lays them out."""
    ids = []
    for r in range(rows):
        for c in range(cols):
            ids += [FAKE, ROW_COL[(r, c)]] + [IMAGE] * per_tile
        ids.append(NEWLINE)
    if rows * cols > 1:
        ids += [NEWLINE, FAKE, GLOBAL] + [IMAGE] * per_tile + [FAKE]
    return ids


def prompt(pages, per_tile):
    """pages: [(rows, cols)]; per_tile: one count per page."""
    ids = [3, 17, 29]
    for (rows, cols), n in zip(pages, per_tile):
        ids += page_tokens(rows, cols, n) + [41]
    return ids + [5, 7, 9]


FORCED = [11, 23, 47, 95, 191, 131, 7, 63]  # decode inputs: the logits, not argmax, are compared


def forced_decode(model, ids, pixels, kwargs):
    """Prefill with a KV cache, then feed FORCED one token at a time; logits of every decode step."""
    cache = model.language_model.make_cache()
    model(mx.array([ids]), pixels, cache=cache, **kwargs)
    steps = []
    for t in FORCED:
        out = model.language_model(mx.array([[t]]), cache=cache)
        steps.append(out.logits[0, -1])
    return mx.stack(steps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    out = Path(ap.parse_args().output)
    out.mkdir(parents=True, exist_ok=True)
    mx.set_default_device(mx.cpu)

    config = ModelConfig.from_dict(json.loads(json.dumps(CONFIG)))
    model = Model(config)
    weights = synthetic_weights(model)
    model.update(tree_unflatten(weights))
    for layer in model.vision_model.encoder.layers:
        layer.mlp.activation_fn = tanh32_gelu
    mx.eval(model.parameters())

    vc = config.vision_config
    coarse_n = ((vc.image_size // vc.patch_size) // vc.scale_factor) ** 2
    fine_n = 4 * coarse_n

    # Page 1: a 1x2 grid plus its global tile; page 2: one tile.
    pages = [(1, 2), (1, 1)]
    tiles_per_page = [3, 1]
    rng = np.random.default_rng(1)
    tiles = rng.uniform(-1.8, 2.1, (4, vc.image_size, vc.image_size, 3)).astype(np.float16).astype(np.float32)
    # The reference model takes (batch, tiles, C, H, W), channels first, as the processor makes them.
    pixels = mx.array(tiles.transpose(0, 3, 1, 2)[None])

    hidden, taps = model.vision_model.encode(mx.array(tiles))
    router_logits = model.density_router(hidden, tiles_per_page)
    probs = mx.sigmoid(router_logits).tolist()
    # Put the threshold between the two pages, so that "auto" routes them differently.
    config.density_router_threshold = float(np.mean(probs))
    page_fine = [p >= config.density_router_threshold for p in probs]
    assert page_fine[0] != page_fine[1], probs

    arrays = {
        "pixel_values": mx.array(tiles).astype(mx.float16),
        "encoded": hidden,
        "router_logits": router_logits,
    }
    for i, tap in enumerate(taps):
        arrays[f"tap_{i}"] = tap

    for route in ("coarse", "fine"):
        fine = route == "fine"
        features, deepstack = model.vision_model(mx.array(tiles), fine=fine)
        ids = prompt(pages, [fine_n if fine else coarse_n] * 2)
        kwargs = {"tile_fine_mask": mx.array([True])} if fine else {}
        logits = model(mx.array([ids]), pixels, **kwargs).logits
        arrays[f"{route}_input_ids"] = mx.array(ids, dtype=mx.int32)
        arrays[f"{route}_image_features"] = features
        arrays[f"{route}_deepstack"] = mx.stack(deepstack, axis=1)
        arrays[f"{route}_logits"] = logits[0]
        arrays[f"{route}_decode_logits"] = forced_decode(model, ids, pixels, kwargs)

    # "auto": the prompt has coarse tokens; the router expands the fine page's tiles fourfold.
    ids = prompt(pages, [coarse_n] * 2)
    kwargs = {
        "auto_fine_route": mx.array([True]),
        "image_tiles_per_page": np.array(tiles_per_page, dtype=np.int32),
    }
    expanded, _ = model.resolve_generation_inputs(mx.array([ids]), pixels, None, kwargs)
    logits = model(expanded, pixels, **kwargs).logits
    arrays["auto_input_ids"] = mx.array(ids, dtype=mx.int32)
    arrays["auto_expanded_ids"] = expanded[0].astype(mx.int32)
    arrays["auto_tile_routes"] = kwargs["cached_image_features"][2]
    arrays["auto_logits"] = logits[0]
    arrays["auto_decode_logits"] = forced_decode(model, expanded[0].tolist(), pixels, kwargs)

    expected_expansion = prompt(pages, [fine_n if f else coarse_n for f in page_fine])
    assert expanded[0].tolist() == expected_expansion

    CONFIG["density_router_threshold"] = config.density_router_threshold
    (out / "config.json").write_text(json.dumps(CONFIG, indent=1) + "\n")
    mx.save_safetensors(str(out / "model-weights.safetensors"), {k: v.astype(mx.float16) for k, v in weights})
    mx.save_safetensors(str(out / "model-reference.safetensors"), arrays)
    meta = {
        "generator": Path(__file__).name,
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "reference": f"mlx-vlm {version('mlx-vlm')}, mlx {version('mlx')}, CPU float32",
        "vision_activation": "gelu tanh approximation in float32 (checkpoint hidden_act gelu_pytorch_tanh)",
        "pages": pages,
        "tiles_per_page": tiles_per_page,
        "router_probabilities": probs,
        "page_fine": page_fine,
        "coarse_tokens_per_tile": coarse_n,
        "fine_tokens_per_tile": fine_n,
        "forced_decode_tokens": FORCED,
    }
    (out / "model-reference.json").write_text(json.dumps(meta, indent=1) + "\n")
    for k, v in sorted(arrays.items()):
        print(f"{k:24s} {v.dtype} {v.shape}")
    print(json.dumps({k: meta[k] for k in ("router_probabilities", "page_fine")}))


if __name__ == "__main__":
    main()
