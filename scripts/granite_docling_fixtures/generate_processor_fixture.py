# /// script
# requires-python = ">=3.12"
# dependencies = ["mlx-vlm==0.8.2", "pillow==12.0.0"]
# ///
"""Reference fixture for the Granite Docling v2 image processor.

Writes, from Pillow and mlx-vlm 0.8.2's GraniteDoclingImageProcessor / GraniteDoclingProcessor:

  processor-reference.safetensors
    src_<i>                  random RGB uint8 images (H, W, 3)
    resized_<i>_<h>x<w>      Pillow's BICUBIC resize of src_<i> to (h, w), uint8
    rgba                     a random RGBA uint8 image; rgba_on_white is the processor's RGB of it
    page                     an RGB uint8 page; page_pixels its tiles, (tiles, 32, 32, 3) float32,
                             from an image processor with 32-pixel tiles and max_patches 6
  processor-reference.json   resize cases, tile grids for many page sizes under the 500M and 2B
                             settings, and page prompts for several grids and both paths

Usage: generate_processor_fixture.py --output DIR
"""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import mlx.core as mx
import numpy as np
from PIL import Image

from mlx_vlm.models.granite_docling.processing_granite_docling import (
    GraniteDoclingImageProcessor,
    GraniteDoclingProcessor,
)

SETTINGS = {
    # processor_config.json "image_processor" of the two checkpoints
    "500m": {"dense_max_patches": 54, "dense_max_scale": 0.75, "dense_min_aspect": 1.2, "dense_max_aspect": 2.5},
    "2b": {"dense_max_patches": 54, "dense_max_scale": 0.75, "dense_min_aspect": 0.0, "dense_max_aspect": 2.5},
}
COMMON = {
    "crop_to_patches": True,
    "min_patches": 1,
    "max_patches": 32,
    "size": {"height": 512, "width": 512},
}
PAGE_SIZES = [
    (1584, 1224), (1298, 1080), (1080, 1296), (1055, 1584), (2339, 1654), (1654, 2339), (512, 512),
    (500, 400), (300, 2000), (2000, 300), (1000, 1000), (1024, 2560), (768, 1536), (900, 1200),
    (1200, 900), (6000, 400), (400, 6000), (511, 513), (1, 1), (3000, 4500), (1080, 1920), (1920, 1080),
]
RESIZES = [(0, 17, 23), (0, 100, 120), (0, 37, 53), (0, 37, 200), (1, 64, 64), (1, 12, 90), (2, 40, 31), (2, 300, 210)]


def processor_stub(seq_len):
    """GraniteDoclingProcessor._page_prompt needs only these attributes."""
    p = GraniteDoclingProcessor.__new__(GraniteDoclingProcessor)
    p.image_token = "<image>"
    p.fake_image_token = "<fake_token_around_image>"
    p.global_image_tag = "<global-img>"
    p.image_seq_len = seq_len
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    out = Path(ap.parse_args().output)
    out.mkdir(parents=True, exist_ok=True)
    mx.set_default_device(mx.cpu)
    rng = np.random.default_rng(7)

    arrays = {}
    sources = [rng.integers(0, 256, shape, dtype=np.uint8) for shape in [(37, 53, 3), (61, 29, 3), (128, 96, 3)]]
    for i, src in enumerate(sources):
        arrays[f"src_{i}"] = src
    resizes = []
    for i, h, w in RESIZES:
        resized = np.asarray(Image.fromarray(sources[i]).resize((w, h), Image.Resampling.BICUBIC))
        arrays[f"resized_{i}_{h}x{w}"] = resized
        resizes.append([i, h, w])

    # Alpha over white, as the processor does it (Image.alpha_composite).
    rgba = rng.integers(0, 256, (9, 11, 4), dtype=np.uint8)
    rgba[0, :, 3] = 0
    rgba[1, :, 3] = 255
    base = GraniteDoclingImageProcessor(**COMMON)
    arrays["rgba"] = rgba
    on_white = base.process_image(Image.fromarray(rgba, "RGBA"), do_convert_rgb=True).transpose(1, 2, 0)
    assert on_white.shape == (9, 11, 3), on_white.shape
    arrays["rgba_on_white"] = on_white

    # A whole page through a processor with 32-pixel tiles: grid, resize, crop, global tile, normalisation.
    page = rng.integers(0, 256, (70, 45, 3), dtype=np.uint8)
    small = GraniteDoclingImageProcessor(**{**COMMON, "size": {"height": 32, "width": 32}, "max_patches": 6})
    feature = small(Image.fromarray(page), return_tensors="np")
    arrays["page"] = page
    arrays["page_pixels"] = feature["pixel_values"][0].transpose(0, 2, 3, 1).astype(np.float32)
    page_grid = small.get_tile_grid(70, 45)

    grids = {}
    for name, dense in SETTINGS.items():
        proc = GraniteDoclingImageProcessor(**COMMON, **dense)
        grids[name] = [[h, w, *proc.get_tile_grid(h, w)] for h, w in PAGE_SIZES]

    prompts = []
    # The layout does not depend on the run length; short runs keep the fixture small.
    for seq_len in (2, 3):
        stub = processor_stub(seq_len)
        for rows, cols in [(1, 1), (1, 2), (2, 1), (4, 3), (3, 4)]:
            for fine in (False, True):
                prompts.append({
                    "seq_len": seq_len, "rows": rows, "cols": cols, "fine": fine,
                    "prompt": stub._page_prompt(rows, cols, fine),
                })

    mx.save_safetensors(str(out / "processor-reference.safetensors"), {k: mx.array(v) for k, v in arrays.items()})
    meta = {
        "generator": Path(__file__).name,
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "reference": f"pillow {version('pillow')}, mlx-vlm {version('mlx-vlm')}, transformers {version('transformers')}",
        "resizes": resizes,
        "page_tile": 32,
        "page_max_patches": 6,
        "page_grid": list(page_grid),
        "image_mean": list(small.image_mean),
        "image_std": list(small.image_std),
        "grids": grids,
        "prompts": prompts,
    }
    (out / "processor-reference.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps({"page_grid": page_grid, "grids": grids["500m"][:6]}))


if __name__ == "__main__":
    main()
