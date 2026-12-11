"""Plots of the word- and sentence-level ABX probes (probe_models.py output), as .pdf and .png.

Final models: mean over seeds; checkpoints and analyses: seed 1.
Usage: python pretraining/plot_trained_probes.py <RESULTS_ROOT> [<out dir>] [--models pixel,subword,codepoint]
"""
from __future__ import annotations

import glob
import re
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from summarize_probes import analysis_of  # noqa: E402

MODELS = [("pixel", "PIXEL", "#2a78d6", "o"), ("subword", "Subword (BPE)", "#eb6834", "s"), ("byte", "Byte", "#1baf7a", "^"),
          ("codepoint", "Character", "#8a4fd0", "D")]
VARIANTS = [("original", "original"), ("romanized", "romanized"), ("mixed", "+translit")]
SHOW_NOTES = False
NV = lambda: len(VARIANTS)   # rows of the per-variant grids
SUBSETS = [("slavic", "cross_script", "Slavic, cross-script"), ("slavic", "same_script", "Slavic, same-script"),
           ("germanic", None, "Germanic")]
TEXT, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})


ANALYSES = [("", "as trained (mean pooling)", "#0b0b0b", "-"), ("center-script", "script-centred", "#2a78d6", "-"),
            ("charpool", "per-character pooling", "#eda100", "--"),
            ("center-script-charpool", "both", "#e34948", "-")]


def load(root, run, step, level, family, analysis=None):
    """analysis=None: the model's default; "" = as trained."""
    sub = "" if step == "final" else f"step-{step:07d}"
    path = os.path.join(root, run, analysis_of(run, analysis), sub, f"{level}__{family}.npz")
    return np.load(path) if os.path.exists(path) else None


def acc(z, cat):
    if z is None:
        return None
    c = z["correct"]
    if cat is not None:
        c = c[z["script_category"] == cat]
    return 100 * c.mean(0)


def seeds_of(root, model, var):
    return sorted(int(p.rsplit("-s", 1)[1]) for p in glob.glob(os.path.join(root, f"{model}-{var}-s*")))


def seed_curves(root, model, var, level, family, cat, analysis=None):
    curves = [acc(load(root, f"{model}-{var}-s{sd}", "final", level, family, analysis), cat)
              for sd in seeds_of(root, model, var)]
    return [cv for cv in curves if cv is not None]


def seed_mean(root, model, var, level, family, cat, analysis=None):
    curves = seed_curves(root, model, var, level, family, cat, analysis)
    return np.mean(curves, axis=0) if curves else None


def seeds_label(root):
    n = sorted({len(seeds_of(root, m[0], v)) for m in MODELS for v, _ in VARIANTS} - {0})
    return "seed 1" if n == [1] else f"mean of {'/'.join(map(str, n))} seeds"


def steps_of(root, run):
    return sorted(int(p.rsplit("-", 1)[1]) for p in glob.glob(os.path.join(root, run, analysis_of(run), "step-*")))


def style(ax, title=None, chance=True):
    if title:
        ax.set_title(title, fontsize=9, color=TEXT, loc="left")
    if chance:
        ax.axhline(50, color=MUTED, lw=0.8, ls=":", zorder=0)
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)


def note(fig, text):
    if not any(v == "romanized" for v, _ in VARIANTS):
        text = re.sub(r" ?Romanized models are tested on transliterated test sets[^.]*\.", "", text)
    if not any(m[0] == "byte" for m in MODELS):
        text = text.replace(" Byte: script-centred, per-character pooling.", "").replace(
            "Byte: script-centred, per-character pooling. ", "")
    if SHOW_NOTES:
        fig.text(0.01, -0.01, text, fontsize=7.5, color=MUTED, ha="left", va="top")


def legend(fig, extra=(), models=None):
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=c, marker=m, lw=2, label=l) for k, l, c, m in MODELS if models is None or k in models]
    h += [Line2D([], [], color=MUTED, lw=1.5, ls=ls, label=l) for ls, l in extra]
    fig.legend(handles=h, loc="outside upper center", ncol=len(h), frameon=False)


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}/{name}.pdf/.png")


def plot_layers(root, out):
    fig, axes = plt.subplots(NV(), 3, figsize=(8.2, 2.45 * NV() + 0.05), sharex=True, sharey=True, constrained_layout=True, squeeze=False)
    for r, (var, vlabel) in enumerate(VARIANTS):
        for c, (fam, cat, slabel) in enumerate(SUBSETS):
            ax = axes[r, c]
            style(ax, f"{vlabel} · {slabel}")
            for model, _, color, marker in MODELS:
                tfs = seed_curves(root, model, var, "words", fam, cat)
                ct = seed_mean(root, model, var, "words_control", fam, cat)
                if tfs:
                    tf = np.mean(tfs, axis=0)
                    if len(tfs) > 1:
                        ax.fill_between(range(len(tf)), np.min(tfs, 0), np.max(tfs, 0), color=color, alpha=0.18, lw=0)
                    ax.plot(range(len(tf)), tf, color=color, marker=marker, ms=3.5, lw=1.8)
                if ct is not None:
                    ax.plot(range(len(ct)), ct, color=color, lw=1.2, ls="--", alpha=0.85)
            ax.set_ylim(40, 101)
            ax.set_xticks(range(0, 13, 3))
            if r == NV() - 1:
                ax.set_xlabel("layer (0 = input embeddings)")
            if c == 0:
                ax.set_ylabel("ABX accuracy (%)")
    legend(fig, [("-", "true friends"), ("--", "control (corrupted words)")])
    note(fig, f"Final models, {seeds_label(root)} (band: range over seeds); chance = 50%. Byte: script-centred, per-character pooling. Romanized models are tested on transliterated test sets, "
              "so their Slavic cross-script pairs are same-script there.")
    save(fig, out, "layers")


def plot_training(root, out, layer=-1, name="training"):
    where = "last layer" if layer == -1 else f"layer {layer}"
    drawn = set()
    fig, axes = plt.subplots(NV(), 3, figsize=(8.2, 2.45 * NV() + 0.05), sharex=True, sharey=True, constrained_layout=True, squeeze=False)
    for r, (var, vlabel) in enumerate(VARIANTS):
        for c, (fam, cat, slabel) in enumerate(SUBSETS):
            ax = axes[r, c]
            style(ax, f"{vlabel} · {slabel}")
            for model, _, color, marker in MODELS:
                run = f"{model}-{var}-s1"
                steps = steps_of(root, run)
                tf = [acc(load(root, run, s, "words", fam), cat) for s in steps]
                ct = [acc(load(root, run, s, "words_control", fam), cat) for s in steps]
                xs = [s / 1000 for s in steps]
                if steps and all(t is not None for t in tf):
                    ax.plot(xs, [t[layer] for t in tf], color=color, marker=marker, ms=4, lw=1.8)
                    drawn.add(model)
                if steps and all(t is not None for t in ct):
                    ax.plot(xs, [t[layer] for t in ct], color=color, lw=1.2, ls="--", alpha=0.85)
            ax.set_ylim(40, 101)
            if r == NV() - 1:
                ax.set_xlabel("training step (thousands)")
            if c == 0:
                ax.set_ylabel(f"accuracy, {where} (%)")
    legend(fig, [("-", "true friends"), ("--", "control")], models=drawn)
    note(fig, f"Checkpoints every 25k steps, {where}, seed 1. Byte: script-centred, per-character pooling. Romanized models are tested on transliterated test sets.")
    save(fig, out, name)


def plot_gain(root, out):
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.2), sharey=True, constrained_layout=True)
    w = 0.8 / len(MODELS)
    for ax, fam in zip(axes, ("slavic", "germanic")):
        style(ax, fam.capitalize() + ": true friends minus control", chance=False)
        ax.axhline(0, color=MUTED, lw=0.9)
        for i, (model, label, color, marker) in enumerate(MODELS):
            for j, (var, vlabel) in enumerate(VARIANTS):
                tfs = seed_curves(root, model, var, "words", fam, None)
                cts = seed_curves(root, model, var, "words_control", fam, None)
                if not tfs or len(tfs) != len(cts):
                    continue
                gs = np.array(tfs) - np.array(cts)
                g = gs.mean(0)
                x = j + (i - (len(MODELS) - 1) / 2) * w
                ax.bar(x, g[-1], width=w * 0.9, color=color, alpha=0.85)
                if len(gs) > 1:
                    ax.errorbar(x, g[-1], yerr=gs[:, -1].std(ddof=1), color=TEXT, lw=0.8, capsize=2)
                ax.plot(x, g.max(), marker="_", ms=12, mew=2, color=TEXT)
                y = max(g[-1], g.max()) + 1.2 if g[-1] >= 0 else g[-1] - 1.2
                ax.text(x, y, f"{g[-1]:+.0f}", ha="center", va="bottom" if g[-1] >= 0 else "top",
                        fontsize=7, color=MUTED)
        ax.set_xticks(range(len(VARIANTS)))
        ax.set_xticklabels([v for _, v in VARIANTS])
        ax.margins(y=0.15)
        ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    axes[0].set_ylabel("gain over control (pp)")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    h = [Patch(color=c, label=l) for _, l, c, _ in MODELS]
    h.append(Line2D([], [], marker="_", ls="", ms=12, mew=2, color=TEXT, label="best layer"))
    fig.legend(handles=h, loc="outside upper center", ncol=4, frameon=False)
    note(fig, f"Bars: last layer (error bar: SD over seeds); marker: best layer (largest gain). Final models, {seeds_label(root)}; "
              "all script categories. "
              "Byte: script-centred, per-character pooling.")
    save(fig, out, "gain")


def plot_heatmaps(root, out):
    fig, axes = plt.subplots(NV(), len(MODELS), figsize=(2.75 * len(MODELS), 2.5 * NV() + 0.1), sharex=True, sharey=True,
                             constrained_layout=True)
    im = None
    for r, (var, vlabel) in enumerate(VARIANTS):
        for c, (model, mlabel, _, _) in enumerate(MODELS):
            ax = axes[r, c]
            run = f"{model}-{var}-s1"
            steps = steps_of(root, run)
            cols = []
            for s in steps:
                tf, ct = acc(load(root, run, s, "words", "slavic"), None), acc(load(root, run, s, "words_control", "slavic"), None)
                cols.append(tf - ct if tf is not None and ct is not None else None)
            ax.set_title(f"{mlabel} · {vlabel}", fontsize=9, color=TEXT, loc="left")
            if cols and all(col is not None for col in cols):
                m = np.stack(cols, axis=1)
                im = ax.imshow(m, aspect="auto", origin="lower", cmap="RdBu", vmin=-30, vmax=30)
                for (yy, xx), v in np.ndenumerate(m):
                    if yy % 3 == 0 or yy == m.shape[0] - 1:
                        ax.text(xx, yy, f"{v:+.0f}", ha="center", va="center", fontsize=6,
                                color="white" if abs(v) > 18 else TEXT)
                ax.set_xticks(range(len(steps)))
                ax.set_xticklabels([f"{s // 1000}k" for s in steps])
            if c == 0:
                ax.set_ylabel("layer")
            if r == NV() - 1:
                ax.set_xlabel("training step")
    if im is not None:
        cb = fig.colorbar(im, ax=axes, shrink=0.6, label="Slavic: true friends minus control (pp)")
        cb.outline.set_visible(False)
    note(fig, "Blue: true friends beat their corrupted-word control (meaning); red: the control scores higher. "
              "Values shown every third layer; seed 1. Byte: script-centred, per-character pooling.")
    save(fig, out, "gain_heatmaps")


def plot_analyses(root, out):
    if not glob.glob(os.path.join(root, "*", "center-script", "summary.json")) + \
           glob.glob(os.path.join(root, "*", "charpool", "summary.json")):
        return
    fig, axes = plt.subplots(NV(), len(MODELS), figsize=(2.75 * len(MODELS), 2.45 * NV() + 0.05), sharex=True, sharey=True,
                             constrained_layout=True)
    for r, (var, vlabel) in enumerate(VARIANTS):
        for c, (model, mlabel, _, _) in enumerate(MODELS):
            ax = axes[r, c]
            style(ax, f"{mlabel} · {vlabel}")
            for tag, label, color, ls in ANALYSES:
                z = load(root, f"{model}-{var}-s1", "final", "words", "slavic", tag)
                a = acc(z, "cross_script")
                if a is not None:
                    ax.plot(range(len(a)), a, color=color, ls=ls, lw=1.8, marker="o", ms=2.5, label=label)
            ax.set_ylim(40, 101)
            ax.set_xticks(range(0, 13, 3))
            if r == NV() - 1:
                ax.set_xlabel("layer (0 = input embeddings)")
            if c == 0:
                ax.set_ylabel("Slavic cross-script ABX (%)")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=col, ls=ls, lw=2, label=l) for _, l, col, ls in ANALYSES]
    fig.legend(handles=h, loc="outside upper center", ncol=4, frameon=False)
    note(fig, "True friends, Slavic cross-script pairs, final models, seed 1. Script-centred: per-layer Cyrillic / "
              "Latin mean vector subtracted before the cosine comparison. Per-character pooling: byte model only.")
    save(fig, out, "analyses")


def isolated_level(root):
    """words_bare if probed, else words."""
    return "words_bare" if glob.glob(os.path.join(root, "*", "**", "words_bare__*.npz"), recursive=True) else "words"


def plot_context(root, out):
    if not glob.glob(os.path.join(root, "*", "**", "words_context_insent__*.npz"), recursive=True):
        return
    iso = isolated_level(root)
    iso_label = "isolated" + (" (same pooling)" if iso == "words_bare" else " (main probe pooling)")

    fig, axes = plt.subplots(NV(), 3, figsize=(8.2, 2.45 * NV() + 0.05), sharex=True, sharey=True, constrained_layout=True, squeeze=False)
    for r, (var, vlabel) in enumerate(VARIANTS):
        for c, (fam, cat, slabel) in enumerate(SUBSETS):
            ax = axes[r, c]
            style(ax, f"{vlabel} · {slabel}")
            for model, _, color, marker in MODELS:
                ctx = seed_mean(root, model, var, "words_context_insent", fam, cat)
                isol = seed_mean(root, model, var, iso, fam, cat)
                if ctx is not None:
                    ax.plot(range(len(ctx)), ctx, color=color, marker=marker, ms=3.5, lw=1.8)
                if isol is not None:
                    ax.plot(range(len(isol)), isol, color=color, lw=1.2, ls="--", alpha=0.85)
            ax.set_ylim(40, 101)
            ax.set_xticks(range(0, 13, 3))
            if r == NV() - 1:
                ax.set_xlabel("layer (0 = input embeddings)")
            if c == 0:
                ax.set_ylabel("ABX accuracy (%)")
    legend(fig, [("-", "in context (B from A's sentence)"), ("--", iso_label)])
    note(fig, f"Final models, {seeds_label(root)}. In context: the word's representation pooled from its FLORES sentence; X and A "
              "come from parallel sentences, B is another word of A's sentence. Byte: script-centred, per-character pooling.")
    save(fig, out, "context_layers")

    conds = [(iso, iso_label, 0.3), ("words_context", "in context, B from another sentence", 0.6),
             ("words_context_insent", "in context, B from A's sentence", 1.0)]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True, constrained_layout=True)
    w = 0.8 / (len(MODELS) * len(conds))
    for ax, (fam, cat, slabel) in zip(axes, SUBSETS):
        style(ax, slabel)
        for j, (var, vlabel) in enumerate(VARIANTS):
            for i, (model, _, color, _) in enumerate(MODELS):
                for k, (lv, _, alpha) in enumerate(conds):
                    a = seed_mean(root, model, var, lv, fam, cat)
                    if a is None:
                        continue
                    x = j + ((i * len(conds) + k) - (len(MODELS) * len(conds) - 1) / 2) * w
                    ax.bar(x, a[-1], width=w * 0.92, color=color, alpha=alpha, edgecolor=color, lw=0.6)
        ax.set_xticks(range(len(VARIANTS)))
        ax.set_xticklabels([v for _, v in VARIANTS])
        ax.set_ylim(50, 101)
    axes[0].set_ylabel("ABX accuracy, last layer (%)")
    from matplotlib.patches import Patch
    h = [Patch(color=c, label=l) for _, l, c, _ in MODELS]
    h += [Patch(facecolor=MUTED, alpha=a, label=l) for _, l, a in conds]
    fig.legend(handles=h, loc="outside upper center", ncol=3, frameon=False, fontsize=8)
    note(fig, f"Last layer, final models, {seeds_label(root)}; per model, bars from light to dark: " + ", ".join(l for _, l, _ in conds)
         + ". Byte: script-centred, per-character pooling.")
    save(fig, out, "context_bars")


def plot_seeds(root, out):
    if not any(len(seeds_of(root, m[0], v)) > 1 for m in MODELS for v, _ in VARIANTS):
        return
    panels = [(fam, cat, slabel, "words") for fam, cat, slabel in SUBSETS] + [("slavic", None, "Slavic: gain over control", "gain"),
                                                                             ("germanic", None, "Germanic: gain over control", "gain")]
    fig, axes = plt.subplots(1, len(panels), figsize=(2.3 * len(panels), 3.2), constrained_layout=True)
    w = 0.8 / len(MODELS)
    rng = np.random.default_rng(0)
    for ax, (fam, cat, slabel, kind) in zip(axes, panels):
        style(ax, slabel, chance=False)
        lowest = 101
        for j, (var, _) in enumerate(VARIANTS):
            for i, (model, _, color, marker) in enumerate(MODELS):
                tfs = seed_curves(root, model, var, "words", fam, cat)
                if kind == "gain":
                    cts = seed_curves(root, model, var, "words_control", fam, cat)
                    if len(cts) != len(tfs):
                        continue
                    vals = [t[-1] - c[-1] for t, c in zip(tfs, cts)]
                else:
                    vals = [t[-1] for t in tfs]
                if not vals:
                    continue
                x = j + (i - (len(MODELS) - 1) / 2) * w
                ax.bar(x, np.mean(vals), width=w * 0.85, color=color, alpha=0.35)
                ax.scatter(x + rng.uniform(-w * 0.2, w * 0.2, len(vals)), vals, color=color, marker=marker, s=12, zorder=3)
                lowest = min(lowest, min(vals))
        ax.set_xticks(range(len(VARIANTS)))
        ax.set_xticklabels([v if len(VARIANTS) < 3 or len(v) <= 6 else v[:5] + "." for v, _ in VARIANTS], fontsize=8)
        if kind == "words":
            ax.set_ylim(max(40, lowest - 3), 101)
        else:
            ax.axhline(0, color=MUTED, lw=0.8)
    axes[0].set_ylabel("last layer: accuracy (%) / gain (pp)")
    legend(fig)
    note(fig, "Final models; dots: single seeds, bars: mean. Byte: script-centred, per-character pooling.")
    save(fig, out, "seeds")


def plot_sentences(root, out, n_bins=5):
    if not glob.glob(os.path.join(root, "*", "**", "sentences__*.npz"), recursive=True):
        return
    fig, axes = plt.subplots(NV(), 3, figsize=(8.2, 2.45 * NV() + 0.05), sharex=True, sharey=True, constrained_layout=True, squeeze=False)
    for r, (var, vlabel) in enumerate(VARIANTS):
        for c, (fam, cat, slabel) in enumerate(SUBSETS):
            ax = axes[r, c]
            style(ax, f"{vlabel} · {slabel}")
            for model, _, color, marker in MODELS:
                a = seed_mean(root, model, var, "sentences", fam, cat)
                if a is not None:
                    ax.plot(range(len(a)), a, color=color, marker=marker, ms=3.5, lw=1.8)
            ax.set_ylim(40, 101)
            ax.set_xticks(range(0, 13, 3))
            if r == NV() - 1:
                ax.set_xlabel("layer (0 = input embeddings)")
            if c == 0:
                ax.set_ylabel("sentence ABX accuracy (%)")
    legend(fig)
    note(fig, "Sentences: X and A are translations (FLORES), B another sentence of A's language within +-3 words "
              "of A's length; whole-sentence mean pooling. Final models, " + seeds_label(root) + ". "
              "Byte: script-centred, per-character pooling.")
    save(fig, out, "sentences")

    import json
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    fig, axes = plt.subplots(1, len(SUBSETS), figsize=(9.6, 3.2), sharey=True, constrained_layout=True)
    for ax, (fam, cat, slabel) in zip(axes, SUBSETS):
        rows = [json.loads(l) for l in open(os.path.join(repo, fam, "true_friends_sentences.jsonl"), encoding="utf-8")]
        dens_all = np.array([t["cognate_density"] for t in rows])
        style(ax, f"{slabel} sentences, original", chance=False)
        drawn = False
        for model, _, color, marker in MODELS:
            zs = [load(root, f"{model}-original-s{sd}", "final", "sentences", fam) for sd in seeds_of(root, model, "original")]
            zs = [z for z in zs if z is not None and len(z["correct"]) == len(dens_all)]
            if not zs:
                continue
            sel = np.ones(len(dens_all), bool) if cat is None else zs[0]["script_category"] == cat
            dens = dens_all[sel]
            edges = np.quantile(dens, np.linspace(0, 1, n_bins + 1)[1:-1])
            bins = np.digitize(dens, edges)
            centers = [100 * dens[bins == b].mean() for b in range(n_bins)]
            last = np.mean([z["correct"][sel, -1] for z in zs], axis=0)
            ax.plot(centers, [100 * last[bins == b].mean() for b in range(n_bins)], color=color, marker=marker,
                    ms=4, lw=1.8)
            drawn = True
        ax.set_xlabel("cognate density (%)")
    axes[0].set_ylabel("ABX accuracy, last layer (%)")
    legend(fig)
    note(fig, "Cognate density: % of X's content words with a true friend in A. "
              f"Sentences binned into {n_bins} equal-sized groups (x = group mean). "
              f"Final models, {seeds_label(root)}. Byte: script-centred, per-character pooling.")
    save(fig, out, "sentences_density")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--models", help="comma-separated subset, e.g. pixel,subword,codepoint (default: all with results)")
    ap.add_argument("--notes", action="store_true", help="print the grey explanatory note under each figure")
    ap.add_argument("--variants", default="original,mixed",
                    help="corpus variants to plot (default: original,mixed; add romanized explicitly)")
    args = ap.parse_args()
    root, out = args.root, args.out or os.path.join(args.root, "plots")
    os.makedirs(out, exist_ok=True)
    wanted = args.models.split(",") if args.models else [m[0] for m in MODELS]
    MODELS[:] = [m for m in MODELS if m[0] in wanted and glob.glob(os.path.join(root, f"{m[0]}-*"))]
    VARIANTS[:] = [v for v in VARIANTS if v[0] in args.variants.split(",")]
    SHOW_NOTES = args.notes
    plot_layers(root, out)
    plot_training(root, out)
    plot_training(root, out, layer=0, name="training_layer0")
    plot_gain(root, out)
    plot_heatmaps(root, out)
    plot_analyses(root, out)
    plot_context(root, out)
    plot_seeds(root, out)
    plot_sentences(root, out)
