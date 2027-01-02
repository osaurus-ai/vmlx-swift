# /// script
# requires-python = ">=3.12"
# dependencies = ["torch", "transformers==5.25.0", "mlx==0.32.5", "numpy", "pillow==12.0.0"]
# ///
"""Granite Docling v2 in transformers (IBM's PyTorch implementation), float32 on the CPU, on the weights of a
released MLX bundle, written in the fixture format of GraniteDoclingBundleTests.

The MLX bundle's keys are mapped back to transformers' (model.text_model., model.vision_model.,
model.density_router.), the patch-embedding convolution goes back to PyTorch's (out, in, kH, kW), and 8-bit
weights (the 2B text model) are dequantized with MLX, i.e. to exactly the values the MLX models compute with.

--erf replaces the vision MLP's activation with the erf GELU (what mlx-vlm 0.8.2 uses) to show its effect inside
IBM's own implementation.

Usage: generate_torch_fixtures.py --model BUNDLE --out DIR [--erf] [--max-tokens N] PAGE...
Output: DIR/<bundle>/torch-f32[-erf]/<page>-<route>.{json,safetensors}
"""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
from PIL import Image
from transformers import AutoConfig, AutoTokenizer
from transformers.models.granite_docling.image_processing_pil_granite_docling import GraniteDoclingImageProcessorPil
from transformers.models.granite_docling.modeling_granite_docling import GraniteDoclingForConditionalGeneration
from transformers.models.granite_docling.processing_granite_docling import GraniteDoclingProcessor

PROMPT = "<|start_of_role|>user<|end_of_role|><image><doclang><|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>"


def mlx_weights(bundle: Path, group_size: int, bits: int):
    arrays = {}
    for f in sorted(bundle.glob("model*.safetensors")):
        arrays.update(mx.load(str(f)))
    out = {}
    for key, value in arrays.items():
        if key.endswith((".scales", ".biases")):
            continue
        base = key[: -len(".weight")] if key.endswith(".weight") else None
        if base and f"{base}.scales" in arrays:
            # dequantize returns the scales' dtype: with bf16 scales the weights would be rounded to bf16. MLX's
            # float32 run dequantizes in float32, so do the same here.
            value = mx.dequantize(value, arrays[f"{base}.scales"].astype(mx.float32),
                                  arrays[f"{base}.biases"].astype(mx.float32), group_size=group_size, bits=bits)
        if key.endswith("patch_embedding.weight"):
            value = value.transpose(0, 3, 1, 2)
        for source, target in (("language_model.model.", "model.text_model."), ("vision_model.", "model.vision_model."),
                               ("density_router.", "model.density_router.")):
            if key.startswith(source):
                key = target + key[len(source):]
                break
        out[key] = torch.from_numpy(np.array(value.astype(mx.float32)))
    return out


def main():
    # MLX only reads and dequantizes the bundle here: keep it off the GPU, which test batches may hold. Under a GPU
    # held by another batch, the 2B embedding dequantized to all zeros without an error (2026-12-02).
    mx.set_default_device(mx.cpu)
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--erf", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("pages", nargs="+")
    a = ap.parse_args()
    torch.manual_seed(0)
    bundle = Path(a.model)

    config = AutoConfig.from_pretrained(bundle)
    if a.erf:
        config.vision_config.hidden_act = "gelu"
    quant = json.loads((bundle / "config.json").read_text()).get("quantization") or {}
    model = GraniteDoclingForConditionalGeneration(config).to(torch.float32).eval()
    missing, unexpected = model.load_state_dict(
        mlx_weights(bundle, quant.get("group_size", 64), quant.get("bits", 8)), strict=False)
    model.tie_weights()
    missing = [k for k in missing if k != "lm_head.weight"]
    print("missing", missing, "unexpected", unexpected, flush=True)
    assert not unexpected and not missing, "weight names do not map"

    tokenizer = AutoTokenizer.from_pretrained(bundle)
    image_processor = GraniteDoclingImageProcessorPil.from_pretrained(bundle)
    seq_len = json.loads((bundle / "processor_config.json").read_text())["image_seq_len"]
    processor = GraniteDoclingProcessor(image_processor, tokenizer, image_seq_len=seq_len)
    eos = config.eos_token_id

    out_dir = Path(a.out) / bundle.name / ("torch-f32-erf" if a.erf else "torch-f32")
    out_dir.mkdir(parents=True, exist_ok=True)
    routes = [False, True] if config.vision_config.use_fine_route else [False]
    with torch.no_grad():
        for page in (Path(p).resolve() for p in a.pages):
            image = Image.open(page)
            for fine in routes:
                name = f"{page.stem}-{'fine' if fine else 'coarse'}"
                inputs = processor(images=[image], text=[PROMPT], fine_route=fine, return_tensors="pt")
                pv, pam = inputs["pixel_values"], inputs["pixel_attention_mask"]
                tfm = inputs.get("tile_fine_mask")
                feats = model.model.get_image_features(pv, pam, tile_fine_mask=tfm)
                encoded = feats.last_hidden_state
                image_features = torch.cat(list(feats.pooler_output))
                deepstack = torch.stack([torch.cat(list(f)) for f in feats.deepstack_features], dim=1)
                kwargs = {k: v for k, v in inputs.items() if k not in ("rows", "cols")}
                logits = model(**kwargs).logits[0, -1].float()
                assert not torch.isnan(logits).any(), f"{name}: NaN logits"
                generated = model.generate(**kwargs, max_new_tokens=a.max_tokens, do_sample=False,
                                           eos_token_id=eos, pad_token_id=config.pad_token_id)
                greedy = generated[0, inputs["input_ids"].shape[1]:].tolist()
                router = {}
                if getattr(feats, "router_logits", None) is not None:
                    logit = feats.router_logits.float()
                    router = {"router_logit": logit,
                              "router_fine": torch.sigmoid(logit) >= config.density_router_threshold}
                tensors = {
                    "input_ids": inputs["input_ids"].to(torch.int32),
                    "pixel_values": pv[0][pam[0]].float(),
                    "encoded": encoded.float(), "image_features": image_features.float(),
                    "deepstack": deepstack.float(), "last_logits": logits,
                    "greedy": torch.tensor(greedy, dtype=torch.int32), **router,
                }
                mx.save_safetensors(str(out_dir / f"{name}.safetensors"),
                                    {k: mx.array(v.numpy()) for k, v in tensors.items()})
                meta = {
                    "model": str(bundle), "page": str(page), "page_size": list(image.size),
                    "route": "fine" if fine else "coarse", "reference": "transformers 5.25.0 PyTorch, CPU float32",
                    "vision_act": "gelu (erf)" if a.erf else config.vision_config.hidden_act, "float32": True,
                    "prompt": PROMPT, "tiles": int(pam.sum()), "prompt_tokens": int(inputs["input_ids"].shape[1]),
                    "router_fine": bool(router["router_fine"].item()) if router else None,
                    "router_prob": float(torch.sigmoid(router["router_logit"]).item()) if router else None,
                    "greedy_tokens": len(greedy), "text": tokenizer.decode(greedy),
                }
                (out_dir / f"{name}.json").write_text(json.dumps(meta, indent=1))
                print(f"{name}: tiles {meta['tiles']} prompt {meta['prompt_tokens']} router {meta['router_prob']} "
                      f"tokens {len(greedy)}: {meta['text'][:100]!r}", flush=True)


if __name__ == "__main__":
    main()
