#!/usr/bin/env python3
"""Regenerate assets/states/*.png from Run_States/ and Coral_TPU.png.

The Run_States mockups are 2048x2048 renders; this trims each to the device
outline (+3 % margin) and scales it to 620 px tall so the five images line up
and can be embedded in the exe with include_bytes!. Dev-only (needs Pillow):

    python scripts/prepare_assets.py
"""
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "assets" / "states"
HEIGHT = 620


def trim_and_scale(src: Path, dst: Path) -> None:
    im = Image.open(src).convert("RGBA")
    # Ignore near-transparent fringe pixels when finding the outline.
    bbox = im.getchannel("A").point(lambda v: 255 if v > 40 else 0).getbbox()
    x0, y0, x1, y1 = bbox
    pad = int((y1 - y0) * 0.03)
    im = im.crop((x0 - pad, y0 - pad, x1 + pad, y1 + pad))
    im = im.resize((round(im.width * HEIGHT / im.height), HEIGHT), Image.LANCZOS)
    im.save(dst)
    print(f"{src.name} -> {dst.relative_to(ROOT)} {im.size}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for colour in ("Yellow", "Green", "Blue", "Red"):
        trim_and_scale(ROOT / "Run_States" / f"Coral_{colour}.png", OUT / f"coral_{colour.lower()}.png")
    trim_and_scale(ROOT / "Coral_TPU.png", OUT / "coral_unlit.png")


if __name__ == "__main__":
    main()
