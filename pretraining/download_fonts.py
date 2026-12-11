"""Pre-download the renderer's Noto fonts with retries (on-demand download hits HTTP 500/429).

Usage: python pretraining/download_fonts.py   # set XDG_CACHE_HOME as in the job scripts
"""
from __future__ import annotations

import sys
import time

from font_download import download_fonts
from font_download.download_fonts import FONT_DOWNLOAD_CACHE_DIR
from font_download.example_fonts.noto_sans import FONTS_NOTO_SANS

try:
    from mpixel.renderer.fonts import FONTS_NOTO_SANS_EXTENDED
except ImportError:
    FONTS_NOTO_SANS_EXTENDED = None
FONT_SETS = [FONTS_NOTO_SANS] + ([FONTS_NOTO_SANS_EXTENDED] if FONTS_NOTO_SANS_EXTENDED else [])

MAX_WORKERS = 4
ATTEMPTS = 8

if __name__ == "__main__":
    print(f"font cache: {FONT_DOWNLOAD_CACHE_DIR}  (font sets: {[len(s) for s in FONT_SETS]} fonts)")
    for attempt in range(1, ATTEMPTS + 1):
        try:
            config_dirs = [download_fonts(s, max_workers=MAX_WORKERS) for s in FONT_SETS]
            n = len(list((FONT_DOWNLOAD_CACHE_DIR / "fonts").glob("*")))
            print(f"complete: {n} font files; font set configs: {', '.join(str(d) for d in config_dirs)}")
            sys.exit(0)
        except Exception as e:
            wait = min(300, 15 * 2 ** (attempt - 1))
            have = len(list((FONT_DOWNLOAD_CACHE_DIR / "fonts").glob("*")))
            print(f"attempt {attempt}/{ATTEMPTS} failed ({type(e).__name__}: {e}); "
                  f"{have} files cached so far; retrying in {wait}s", flush=True)
            time.sleep(wait)
    print("font download did not complete -- re-run later")
    sys.exit(1)
