"""ABX accuracy table of all probed runs (from probe_models.py's summary.json files).

Usage: python pretraining/summarize_probes.py <RESULTS_ROOT> [--best] [--steps] [--analysis <tag>]
"""
from __future__ import annotations

import glob
import json
import os
import sys

DEFAULT_ANALYSIS = {"byte": "center-script-charpool"}   # sync with probe_models.DEFAULTS


def analysis_of(run, override=None):
    return override if override is not None else DEFAULT_ANALYSIS.get(run.split("-")[0], "")


COLUMNS = [  # (header, key in summary["results"], sub-key)
    ("Sla same", "words/slavic", "last_same_script"),
    ("Sla cross", "words/slavic", "last_cross_script"),
    ("Ger", "words/germanic", "last"),
    ("ctrl Sla", "words_control/slavic", "last"),
    ("ctrl Ger", "words_control/germanic", "last"),
    ("ctx Sla", "words_context/slavic", "last"),
    ("ctx Ger", "words_context/germanic", "last"),
    ("ctxIS Sla", "words_context_insent/slavic", "last"),
    ("ctxIS Ger", "words_context_insent/germanic", "last"),
    ("sent Sla", "sentences/slavic", "last"),
    ("sent Ger", "sentences/germanic", "last"),
]


def main():
    root = sys.argv[1]
    best = "--best" in sys.argv
    override = sys.argv[sys.argv.index("--analysis") + 1] if "--analysis" in sys.argv else None
    paths = []
    for run_dir in sorted(glob.glob(os.path.join(root, "*", ""))):
        base = os.path.join(run_dir, analysis_of(os.path.basename(run_dir[:-1]), override))
        paths += glob.glob(os.path.join(base, "summary.json"))
        if "--steps" in sys.argv:
            paths += glob.glob(os.path.join(base, "step-*", "summary.json"))
    runs = []
    for path in paths:
        s = json.load(open(path))
        step = s.get("step", "final")
        s["label"] = s["run"] if step == "final" else f"  {s['run']} @{int(step) // 1000}k"
        s["order_step"] = 10**9 if step == "final" else int(step)
        runs.append(s)
    order = {"original": 0, "romanized": 1, "mixed": 2}
    runs.sort(key=lambda s: (order.get(s["variant"], 9), s["model"], s["run"], s["order_step"]))

    print(f"ABX accuracy (%), {'best layer' if best else 'last layer'}; chance = 50\n")
    header = f"{'run':30s}" + "".join(f"{h:>10s}" for h, _, _ in COLUMNS) + f"{'gain Sla':>10s}{'gain Ger':>10s}"
    print(header)
    print("-" * len(header))
    for s in runs:
        r = s["results"]
        def val(key, sub):
            if key not in r:
                return None
            v = r[key]["best"] if best and sub == "last" else r[key].get(sub)
            return None if v is None else 100 * v
        cells = [val(k, sub) for _, k, sub in COLUMNS]
        gains = [None if val(f"words/{f}", "last") is None or val(f"words_control/{f}", "last") is None
                 else val(f"words/{f}", "last") - val(f"words_control/{f}", "last") for f in ("slavic", "germanic")]
        fmt = lambda v, sign=False: f"{'':>10s}" if v is None else (f"{v:>+10.1f}" if sign else f"{v:>10.1f}")
        print(f"{s['label']:30s}" + "".join(fmt(c) for c in cells) + "".join(fmt(g, True) for g in gains))
    print("\nctx = words in their sentences (B from another sentence); ctxIS = distractor from A's own sentence.")
    print("gain = true friends minus control (Slavic / Germanic, all script categories); "
          "romanized runs use transliterated test sets.")
    if override is None:
        print("Byte models: script-centred, per-character pooling (center-script-charpool); "
              "others as trained.")


if __name__ == "__main__":
    main()
