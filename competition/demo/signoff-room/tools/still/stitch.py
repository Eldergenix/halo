"""Stitches the tiles from render.cjs into one still and puts back the whole-picture effects the tiles leave out.

    python3 tools/still/stitch.py <tilesDir> <out.png>

Needs Pillow and NumPy. Tiles are blended across their overlap; bloom is taken from the two half-size frames and the
vignette is computed, both in linear light as the page applies them.
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

# The <Vignette> settings in src/App.tsx.
VIGNETTE_OFFSET = 0.2
VIGNETTE_DARKNESS = 0.42


def to_linear(srgb: np.ndarray) -> np.ndarray:
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)


def to_srgb(linear: np.ndarray) -> np.ndarray:
    linear = np.clip(linear, 0.0, 1.0)
    return np.where(linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055)


def load(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def ramp(length: int, start: int, tile: int, frame: int, overlap: int) -> np.ndarray:
    """Blend weight along one axis of a tile: 1 inside, falling to 0 across the middle half of each shared edge."""
    weight = np.ones(length, dtype=np.float32)
    fade = np.linspace(0.0, 1.0, overlap // 2, dtype=np.float32)
    quarter = overlap // 4
    if start > 0:
        weight[:quarter] = 0.0
        weight[quarter : quarter + fade.size] = fade
    if start + tile < frame:
        weight[length - quarter :] = 0.0
        weight[length - quarter - fade.size : length - quarter] = fade[::-1]
    return weight


def main(tiles_dir: Path, out: Path) -> None:
    manifest = json.loads((tiles_dir / "tiles.json").read_text())
    scale = manifest["scale"]
    frame_w, frame_h = (v * scale for v in manifest["frame"])
    tile_w, tile_h = (v * scale for v in manifest["tile"])
    xs = sorted({t["x"] for t in manifest["tiles"]})
    ys = sorted({t["y"] for t in manifest["tiles"]})
    overlap_x = (xs[0] + manifest["tile"][0] - xs[1]) * scale if len(xs) > 1 else 0
    overlap_y = (ys[0] + manifest["tile"][1] - ys[1]) * scale if len(ys) > 1 else 0

    total = np.zeros((frame_h, frame_w, 3), dtype=np.float32)
    weights = np.zeros((frame_h, frame_w, 1), dtype=np.float32)
    for tile in manifest["tiles"]:
        pixels = to_linear(load(tiles_dir / tile["file"]))
        if pixels.shape[:2] != (tile_h, tile_w):
            raise SystemExit(f"{tile['file']} is {pixels.shape[1]} x {pixels.shape[0]}, expected {tile_w} x {tile_h}")
        x, y = tile["x"] * scale, tile["y"] * scale
        weight = (
            ramp(tile_h, y, tile_h, frame_h, overlap_y)[:, None, None]
            * ramp(tile_w, x, tile_w, frame_w, overlap_x)[None, :, None]
        )
        total[y : y + tile_h, x : x + tile_w] += pixels * weight
        weights[y : y + tile_h, x : x + tile_w] += weight
    if weights.min() <= 0:
        raise SystemExit("the tiles do not cover the frame")
    picture = total / weights
    del total, weights

    bloom = to_linear(load(tiles_dir / "lens-bloom.png")) - to_linear(load(tiles_dir / "lens-plain.png"))
    bloom = np.clip(bloom, 0.0, None)
    for channel in range(3):
        layer = Image.fromarray(bloom[..., channel]).resize((frame_w, frame_h), Image.BICUBIC)
        picture[..., channel] += np.asarray(layer)

    v, u = np.mgrid[0:frame_h, 0:frame_w].astype(np.float32)
    distance = np.hypot((u + 0.5) / frame_w - 0.5, (v + 0.5) / frame_h - 0.5)
    t = np.clip((distance * (VIGNETTE_DARKNESS + VIGNETTE_OFFSET) - 0.8) / (VIGNETTE_OFFSET * 0.799 - 0.8), 0.0, 1.0)
    picture *= (t * t * (3.0 - 2.0 * t))[..., None]

    Image.fromarray((to_srgb(picture) * 255.0 + 0.5).astype(np.uint8)).save(out, optimize=True)
    print(f"{out}: {frame_w} x {frame_h}")  # noqa: T201 - CLI output


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
