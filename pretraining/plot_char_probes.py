"""Plots and LaTeX tables of the character probes (char_probes.py output), mean over seeds.

Outputs: char_layers, char_top1_isolated_context, char_confusion_*, char_nearest_*.tex, char_pixel_mismatches.tex.
Usage: python pretraining/plot_char_probes.py <CHAR_RESULTS> [<out dir>] [--models ...] [--context [--script-centred]]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_trained_probes import GRID, MODELS, MUTED, TEXT, save   # noqa: E402

VARIANTS = [("original", "original"), ("mixed", "+translit")]   # romanized: no Cyrillic
SCRIPT = "Cyrillic"
# set by --context / --script-centred
STEM, LAYERS_KEY, SIM_KEY, SUFFIX = "chars", "layers", "sim", ""


def runs(root, model, var):
    return sorted(glob.glob(os.path.join(root, f"{model}-{var}-s*")))


def load_json(root, model, var):
    return [json.load(open(os.path.join(r, f"{STEM}.json"))) for r in runs(root, model, var)
            if os.path.exists(os.path.join(r, f"{STEM}.json"))]


def load_sims(root, model, var):
    out = []
    for r in runs(root, model, var):
        p = os.path.join(r, f"{STEM}_sim.npz")
        if os.path.exists(p):
            z = np.load(p)
            out.append({"sim": z[SIM_KEY], "cyrillic": z["cyrillic"], "latin": z["latin"]})
    return out


def metric_curves(runs_json, metric):
    curves = []
    for d in runs_json:
        L = d[LAYERS_KEY]
        if metric == "top1":
            curves.append([l[SCRIPT]["translit_top1"] for l in L])
        elif metric == "cos_gap":
            curves.append([l[SCRIPT]["translit_cos"] - l[SCRIPT]["mean_cos_latin"] for l in L])
        else:
            curves.append([l["sound_vs_shape"]["sound_wins"] for l in L])
    return np.array(curves, dtype=float)


def n_cyrillic(root):
    ns = {d[LAYERS_KEY][0][SCRIPT]["n_letters"] for m in MODELS for v, _ in VARIANTS for d in load_json(root, m[0], v)}
    if len(ns) > 1:
        print(f"warning: plotted runs mix letter sets of {sorted(ns)} letters -- re-run char_probes.py for all")
    return max(ns, default=32)


def plot_layers(root, out):
    n = n_cyrillic(root)
    metrics = [("top1", f"nearest Latin = transliteration (of {n})", (0, n + 0.5)),
               ("sound", "sound beats look-alike (of 6)", (0, 6.3)),
               ("cos_gap", "cos(translit.) - mean cos(Latin)", None)]
    fig, axes = plt.subplots(len(VARIANTS), len(metrics), figsize=(8.2, 2.4 * len(VARIANTS) + 0.6), sharex=True, constrained_layout=True)
    for r, (var, vlabel) in enumerate(VARIANTS):
        for c, (metric, mlabel, ylim) in enumerate(metrics):
            ax = axes[r, c]
            ax.set_title(f"{vlabel}", fontsize=9, color=TEXT, loc="left")
            ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
            for model, _, color, marker in MODELS:
                cv = metric_curves(load_json(root, model, var), metric)
                if not len(cv):
                    continue
                x = range(cv.shape[1])
                if len(cv) > 1:
                    ax.fill_between(x, cv.min(0), cv.max(0), color=color, alpha=0.18, lw=0)
                ax.plot(x, cv.mean(0), color=color, marker=marker, ms=3, lw=1.6)
            if ylim:
                ax.set_ylim(*ylim)
            if metric == "sound":
                ax.axhline(3, color=MUTED, lw=0.8, ls=":", zorder=0)
            ax.set_xticks(range(0, 13, 3))
            if r == 0:
                ax.text(0, 1.18, mlabel, transform=ax.transAxes, fontsize=9, color=TEXT, fontweight="bold")
            if r == len(VARIANTS) - 1:
                ax.set_xlabel("layer (0 = input embeddings)")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=c, marker=m, lw=2, label=l) for _, l, c, m in MODELS]
    fig.legend(handles=h, loc="outside upper center", ncol=len(h), frameon=False)
    save(fig, out, "char_layers" + SUFFIX)


def plot_top1_combined(root, out):
    global STEM
    keep = STEM
    curves = {}
    for stem in ("chars", "chars_context"):
        STEM = stem
        for model, *_ in MODELS:
            for var, _ in VARIANTS:
                cv = metric_curves(load_json(root, model, var), "top1")
                if len(cv):
                    curves[stem, model, var] = cv
    STEM = keep
    if not any(k[0] == "chars_context" for k in curves):
        return
    n = max(d["layers"][0][SCRIPT]["n_letters"] for m in MODELS for v, _ in VARIANTS
            for d in load_json(root, m[0], v))
    conds = (("chars", "isolated"), ("chars_context", "in script context"))
    fig, axes = plt.subplots(len(VARIANTS), 2, figsize=(6.8, 2.5 * len(VARIANTS) + 0.5), sharex=True, sharey=True,
                             constrained_layout=True, squeeze=False)
    for r, (var, vlabel) in enumerate(VARIANTS):
        for c, (stem, clabel) in enumerate(conds):
            ax = axes[r, c]
            ax.set_title(f"{vlabel} · {clabel}", fontsize=9, color=TEXT, loc="left")
            ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
            for model, _, color, marker in MODELS:
                cv = curves.get((stem, model, var))
                if cv is None:
                    continue
                x = range(cv.shape[1])
                if len(cv) > 1:
                    ax.fill_between(x, cv.min(0), cv.max(0), color=color, alpha=0.18, lw=0)
                ax.plot(x, cv.mean(0), color=color, lw=1.8, marker=marker, ms=3)
            ax.set_ylim(0, n + 0.5)
            ax.set_xticks(range(0, 13, 3))
            if r == len(VARIANTS) - 1:
                ax.set_xlabel("layer (0 = input embeddings)")
            if c == 0:
                ax.set_ylabel(f"matched (of {n})")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=c, marker=m, lw=2, label=l) for _, l, c, m in MODELS]
    fig.legend(handles=h, loc="outside upper center", ncol=len(h), frameon=False)
    save(fig, out, "char_top1_isolated_context")


def plot_confusion(root, out):
    for var, vlabel in VARIANTS:
        rows = [(m, load_sims(root, m[0], var)) for m in MODELS]
        rows = [(m, s) for m, s in rows if s]
        if not rows:
            continue
        cyr, lat = list(rows[0][1][0]["cyrillic"]), list(rows[0][1][0]["latin"])
        from char_probes import SCRIPTS
        translit = SCRIPTS[SCRIPT]
        fig, axes = plt.subplots(len(rows), 2, figsize=(4.2 + 0.17 * len(lat) * 2, 0.16 * len(cyr) * len(rows) + 1.2),
                                 constrained_layout=True, squeeze=False)
        im = None
        for r, ((model, mlabel, color, _), sims) in enumerate(rows):
            S = np.mean([s["sim"] for s in sims], axis=0)            # [layers, Cyrillic, Latin]
            for c, (layer, llabel) in enumerate(((0, "input layer"), (S.shape[0] - 1, "last layer"))):
                ax = axes[r, c]
                M = S[layer]
                im = ax.imshow(M, cmap="RdBu_r", vmin=-0.8, vmax=0.8, aspect="auto")
                ax.set_xticks(range(len(lat)))
                ax.set_xticklabels(lat, fontsize=7)
                ax.set_yticks(range(len(cyr)))
                ax.set_yticklabels(cyr, fontsize=7)
                ax.tick_params(length=0)
                for i, ch in enumerate(cyr):
                    for t in (t for t in translit[ch] if t in lat):
                        j = lat.index(t)
                        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=TEXT, lw=1.1))
                    ax.plot(int(np.argmax(M[i])), i, "o", ms=2.2, color=TEXT)
                n_ok = sum(lat[int(np.argmax(M[i]))] in translit[ch] for i, ch in enumerate(cyr))
                ax.set_title(f"{mlabel} · {llabel}: nearest = transliteration for {n_ok}/{len(cyr)}", fontsize=9,
                             color=TEXT, loc="left")
        cb = fig.colorbar(im, ax=axes, shrink=0.5, label="cosine (centred)")
        cb.outline.set_visible(False)
        save(fig, out, f"char_confusion_{var}{SUFFIX}")
        write_nearest_table(rows, cyr, lat, translit, os.path.join(out, f"char_nearest_{var}{SUFFIX}.tex"), vlabel)


def write_nearest_table(rows, cyr, lat, translit, path, vlabel):
    """Nearest Latin letter, input / last layer, majority over seeds."""
    def nearest(sims, layer, i):
        votes = Counter(lat[int(np.argmax(s["sim"][layer][i]))] for s in sims)
        return votes.most_common(1)[0][0]
    cols = [(m, sims, layer, tag) for (m, sims) in rows for layer, tag in ((0, "in"), (-1, "last"))]
    lines = [f"% {vlabel}: nearest Latin letter (majority over seeds); bold = accepted transliteration",
             "\\begin{tabular}{l" + "cc" * len(rows) + "}", "\\toprule",
             " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{m[1]}}}" for m, _ in rows) + " \\\\",
             " & " + " & ".join("in & last" for _ in rows) + " \\\\", "\\midrule"]
    for i, ch in enumerate(cyr):
        cells = []
        for m, sims, layer, tag in cols:
            n = nearest(sims, layer, i)
            cells.append(f"\\textbf{{{n}}}" if n in translit[ch] else n)
        lines.append(f"\\tok{{\\foreignlanguage{{russian}}{{{ch}}}}} ({'/'.join(translit[ch])}) & "
                     + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {path}")


def write_mismatch_table(root, path, model="pixel", variants=(("original", "original"), ("mixed", "+translit"))):
    """Per-layer nearest Latin letter of every Cyrillic letter mismatched at least once."""
    from char_probes import SCRIPTS
    translit = SCRIPTS[SCRIPT]
    blocks = []
    for var, vlabel in variants:
        sims = load_sims(root, model, var)
        if not sims:
            continue
        cyr, lat = list(sims[0]["cyrillic"]), list(sims[0]["latin"])
        n_layers = sims[0]["sim"].shape[0]
        rows, matched = [], []
        for layer in range(n_layers):
            matched.append(np.mean([sum(lat[int(np.argmax(s["sim"][layer][i]))] in translit[ch]
                                        for i, ch in enumerate(cyr)) for s in sims]))
        for i, ch in enumerate(cyr):
            cells, any_miss = [], False
            for layer in range(n_layers):
                # one entry per seed, most frequent first
                votes = Counter("\\checkmark" if (n := lat[int(np.argmax(s["sim"][layer][i]))]) in translit[ch]
                                else f"\\textit{{{n}}}" for s in sims)
                any_miss |= any(lab != "\\checkmark" for lab in votes)
                if len(votes) == 1:
                    cells.append(next(iter(votes)))
                else:
                    cells.append("\\multiple{" + "/".join(lab for lab, c in votes.most_common() for _ in range(c)) + "}")
            if any_miss:
                rows.append(f"\\foreignlanguage{{russian}}{{{ch}}} ({'/'.join(translit[ch])}) & "
                            + " & ".join(cells) + " \\\\")
        blocks.append((vlabel, rows, matched, len(sims), n_layers))
    if not blocks:
        return
    n_layers = blocks[0][4]
    lines = ["% requires \\usepackage{booktabs,amssymb,xcolor} and babel with russian",
             f"% {MODEL_LABELS.get(model, model)}: nearest Latin letter of every Cyrillic letter that is mismatched in "
             "at least one layer; \\checkmark = transliteration; letters separated by / = seeds disagree "
             "(one entry per seed, most frequent first)",
             "\\providecommand{\\multiple}[1]{\\textcolor{gray}{#1}}",
             "\\begin{table*}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{3.2pt}",
             "\\begin{tabular}{l" + "c" * n_layers + "}", "\\toprule",
             "Cyrillic & " + " & ".join(str(l) for l in range(n_layers)) + " \\\\"]
    for vlabel, rows, matched, n_seeds, _ in blocks:
        lines += ["\\midrule", f"\\multicolumn{{{n_layers + 1}}}{{l}}{{\\textit{{{vlabel}}}}} \\\\", "\\addlinespace[2pt]"]
        lines += rows
        lines += ["\\addlinespace[2pt]",
                  "matched & " + " & ".join(f"{m:.0f}" if float(m).is_integer() else f"{m:.1f}" for m in matched)
                  + " \\\\"]
    lines += ["\\bottomrule", "\\end{tabular}",
              f"\\caption{{{MODEL_LABELS.get(model, model)}: nearest Latin letter of each Cyrillic letter per layer. "
              f"\\checkmark: the nearest Latin letter is the transliteration; letters separated by / (grey): the "
              f"{blocks[0][3]} seeds disagree. Matched: mean number of the {len(cyr)} letters whose nearest Latin letter "
              f"is a transliteration.}}",
              f"\\label{{tab:{model}-letter-mismatches}}", "\\end{table*}"]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {path}")


MODEL_LABELS = {"pixel": "PIXEL", "subword": "Subword (BPE)", "codepoint": "Character"}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--context", action="store_true", help="plot the in-context probe (char_probes.py --context)")
    ap.add_argument("--script-centred", action="store_true", help="with --context: the per-script centred analysis")
    ap.add_argument("--models", default="pixel,subword,codepoint",
                    help="comma-separated subset (default: pixel,subword,codepoint -- no byte models)")
    args = ap.parse_args()
    out = args.out or os.path.join(args.root, "plots")
    if args.context:
        STEM, SUFFIX = "chars_context", "_context"
        if args.script_centred:
            LAYERS_KEY, SIM_KEY, SUFFIX = "layers_script_centred", "sim_script_centred", "_context_scriptcentred"
    os.makedirs(out, exist_ok=True)
    wanted = args.models.split(",")
    MODELS[:] = [m for m in MODELS if m[0] in wanted and glob.glob(os.path.join(args.root, f"{m[0]}-*"))]
    plot_layers(args.root, out)
    if not args.context:
        plot_top1_combined(args.root, out)
    plot_confusion(args.root, out)
    write_mismatch_table(args.root, os.path.join(out, f"char_pixel_mismatches{SUFFIX}.tex"))
    if not glob.glob(os.path.join(args.root, "*", f"{STEM}_sim.npz")):
        print(f"no {STEM}_sim.npz yet: run run_char_probe.sh" + (" --context" if args.context else ""))
