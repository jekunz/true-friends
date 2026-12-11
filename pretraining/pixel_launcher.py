"""Run mpixel's PIXEL trainer with a per-process fontconfig file (avoids a shared-cache race).

Usage: python pretraining/pixel_launcher.py fit --config pretraining/configs/pixel.yaml
"""
from __future__ import annotations

import os
import pathlib
import runpy
import sys
import tempfile

from font_configurator.font_configurator import FontConfigurator

import font_alias  # noqa: E402,F401

_original_setup_font = FontConfigurator.setup_font


def _setup_font_per_process(self, mode, fontconfig_source_path=None, font_dir=None,
                            fontconfig_destination_dir=None, *, force_reinitialize=True):
    destination = pathlib.Path(tempfile.gettempdir()) / f"tf-fontconfig-{os.getpid()}"
    destination.mkdir(parents=True, exist_ok=True)
    return _original_setup_font(self, mode, fontconfig_source_path=fontconfig_source_path, font_dir=font_dir,
                                fontconfig_destination_dir=destination, force_reinitialize=force_reinitialize)


FontConfigurator.setup_font = _setup_font_per_process

if __name__ == "__main__":
    if "MPIXEL" not in os.environ:
        sys.exit("pixel_launcher.py: set MPIXEL to the mpixel checkout (the job scripts export it)")
    script = os.path.join(os.environ["MPIXEL"], "mpixel", "experiments", "pretraining.py")
    sys.argv = [script] + sys.argv[1:]
    runpy.run_path(script, run_name="__main__")
