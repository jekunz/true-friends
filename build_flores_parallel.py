"""FLORES+ dev, first N sentences x 21 languages -> pretraining/data/flores_parallel.jsonl.
Usage: python3 build_flores_parallel.py [N]   (default 200)"""
from __future__ import annotations

import json
import os
import sys

from datasets import load_dataset

LANGS = {  # FLORES code: (family, branch)
    "rus_Cyrl": ("Slavic", "East Slavic"), "ukr_Cyrl": ("Slavic", "East Slavic"), "bel_Cyrl": ("Slavic", "East Slavic"),
    "pol_Latn": ("Slavic", "West Slavic"), "ces_Latn": ("Slavic", "West Slavic"), "slk_Latn": ("Slavic", "West Slavic"),
    "bul_Cyrl": ("Slavic", "South Slavic"), "mkd_Cyrl": ("Slavic", "South Slavic"), "srp_Cyrl": ("Slavic", "South Slavic"),
    "hrv_Latn": ("Slavic", "South Slavic"), "slv_Latn": ("Slavic", "South Slavic"), "bos_Latn": ("Slavic", "South Slavic"),
    "eng_Latn": ("Germanic", "West Germanic"), "deu_Latn": ("Germanic", "West Germanic"), "nld_Latn": ("Germanic", "West Germanic"),
    "afr_Latn": ("Germanic", "West Germanic"), "ltz_Latn": ("Germanic", "West Germanic"),
    "swe_Latn": ("Germanic", "North Germanic"), "dan_Latn": ("Germanic", "North Germanic"),
    "nob_Latn": ("Germanic", "North Germanic"), "isl_Latn": ("Germanic", "North Germanic"),
}

if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    rows = []
    for code, (family, branch) in LANGS.items():
        ds = load_dataset("openlanguagedata/flores_plus", code, split="dev")
        by_id = {r["id"]: r["text"] for r in ds}
        for sid in sorted(by_id)[:n]:
            rows.append({"sentence_id": f"dev-{sid}", "lang": code[:3], "script": code[4:], "family": family,
                         "branch": branch, "text": by_id[sid]})
    os.makedirs(os.path.join("pretraining", "data"), exist_ok=True)
    path = os.path.join("pretraining", "data", "flores_parallel.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {path}: {len(rows)} sentences ({n} per language x {len(LANGS)} languages)")
