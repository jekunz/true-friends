"""Slavic 'water' words -> patch-grid renderings in plots/paper/water_*.{png,pdf}.
Usage (mpixel on PYTHONPATH): python render_water_slavic.py"""
from __future__ import annotations

import os
import sys

import numpy as np
from PIL import Image, ImageDraw
from font_download import FontConfig
from mpixel.renderer.fonts import FONTS_NOTO_SANS_EXTENDED
from mpixel.renderer.processor import AdaptiveRenderingProcessor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "pretraining"))
import font_alias  # noqa: E402,F401

OUT_DIR = os.path.join("plots", "paper")
WORDS = [("вода", "water_voda_cyrl"), ("вада", "water_vada_cyrl"), ("woda", "water_woda"), ("voda", "water_voda")]
BLOCK, FONT_SIZE = 96, 72            # 6x training size (16 px / 12 pt)
LINE = (42, 120, 214)                # patch boundary colour
SEP_PATCH = False                    # PIXEL's black end-of-text patch


def render(proc, word):
    img = proc(text=word, block_size=BLOCK, font_size=FONT_SIZE)["pixel_values"]
    if not SEP_PATCH:
        img = img[:, :-BLOCK]
    im = Image.fromarray(np.ascontiguousarray(img)).convert("RGB")
    d = ImageDraw.Draw(im)
    w = max(2, BLOCK // 24)
    for x in range(0, im.width + 1, BLOCK):
        x0 = min(x, im.width - w)
        d.rectangle([x0, 0, x0 + w - 1, im.height - 1], fill=LINE)
    d.rectangle([0, 0, im.width - 1, w - 1], fill=LINE)
    d.rectangle([0, im.height - w, im.width - 1, im.height - 1], fill=LINE)
    return im


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs(OUT_DIR, exist_ok=True)
    proc = AdaptiveRenderingProcessor(font=FontConfig(sources=FONTS_NOTO_SANS_EXTENDED))
    images = []
    for word, name in WORDS:
        im = render(proc, word)
        images.append(im)
        for ext in ("png", "pdf"):
            im.save(os.path.join(OUT_DIR, f"{name}.{ext}"), dpi=(600, 600))
        print(f"{word}: {im.width // BLOCK} patches -> {OUT_DIR}/{name}.png/.pdf")
    gap = BLOCK // 4
    strip = Image.new("RGB", (max(i.width for i in images), sum(i.height for i in images) + gap * (len(images) - 1)), "white")
    y = 0
    for im in images:
        strip.paste(im, (0, y))
        y += im.height + gap
    for ext in ("png", "pdf"):
        strip.save(os.path.join(OUT_DIR, f"water_slavic_strip.{ext}"), dpi=(600, 600))
    print(f"wrote {OUT_DIR}/water_slavic_strip.png/.pdf")
