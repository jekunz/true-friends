"""Paper figures at printed ACL size (include at 1:1 scale), as .pdf and .png.

Outputs: layers, training*, context_layers, words_side_*, sentences*, char_top1, tsne.
Usage: python pretraining/plot_paper.py <PROBE_RESULTS> <CHAR_RESULTS> <CLUSTER_RESULTS> [<out dir>]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_char_probes as pc    # noqa: E402
import plot_clusters as pcl      # noqa: E402
import plot_trained_probes as ptp   # noqa: E402
from plot_trained_probes import GRID, MUTED, TEXT   # noqa: E402

COL_W, TEXT_W = 219.1 / 72.27, 455.2 / 72.27   # ACL \columnwidth, \textwidth in inches
PAPER_MODELS = ("pixel", "subword", "codepoint")
PAPER_VARIANTS = [("original", "original"), ("mixed", "+translit")]
SUBSET_HEADERS = ["Slavic, cross-script", "Slavic, same-script", "Germanic"]
LW, MS = 1.1, 2.6

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIX Two Text", "STIXGeneral"],
    "mathtext.fontset": "stix", "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 7, "axes.linewidth": 0.5,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
    "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "axes.labelpad": 2, "axes.titlepad": 3,
    "legend.handlelength": 1.6, "legend.handletextpad": 0.4, "legend.columnspacing": 1.0,
    "legend.borderpad": 0.1, "savefig.dpi": 300, "pdf.fonttype": 42,
})


def facet(nrows, ncols, height, width=COL_W, col_headers=None, row_labels=None, sharey=True):
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, height), sharex=sharey, sharey=sharey,
                             layout="constrained", squeeze=False)
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01, wspace=0.03, hspace=0.04)
    for c, head in enumerate(col_headers or []):
        axes[0, c].set_title(head, color=TEXT)
    for r, lab in enumerate(row_labels or []):
        axes[r, -1].text(1.04, 0.5, lab, transform=axes[r, -1].transAxes, rotation=-90, ha="left",
                         va="center", color=TEXT)
    for ax in axes.flat:
        ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
        ax.tick_params(colors=MUTED, labelcolor=TEXT)
    return fig, axes


def legend(fig, extra=(), models=True):
    """One-row legend in a strip above the panels."""
    h = [Line2D([], [], color=c, marker=m, ms=MS + 0.5, lw=LW + 0.3, label=l.split(" (")[0])
         for _, l, c, m in (ptp.MODELS if models else [])]
    h += [Line2D([], [], color=MUTED, lw=LW, ls=ls, label=l) for ls, l in extra]
    strip = 0.17 / fig.get_figheight()
    fig.get_layout_engine().set(rect=(0, 0, 1, 1 - strip))
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 1), ncol=len(h), frameon=False,
               handlelength=1.3, columnspacing=0.7, borderaxespad=0)


def chance(ax):
    ax.axhline(50, color=MUTED, lw=0.6, ls=":", zorder=0)


def acc_axis(axes, lo):
    lo = min(50, 10 * np.floor(lo / 10)) if lo < 55 else 10 * np.floor(lo / 10)
    axes[0, 0].set_ylim(lo - 0.5, 101)
    axes[0, 0].set_yticks(np.arange(100, lo - 1, -10 if 100 - lo <= 40 else -20)[::-1])


def layer_axis(fig, axes):
    axes[0, 0].set_xticks([0, 6, 12])
    axes[0, 0].set_xlim(-0.4, 12.4)
    fig.supxlabel("layer", fontsize=7.5)


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"))   # no bbox_inches: keep printed size
    plt.close(fig)
    print(f"wrote {out}/{name}.pdf/.png")


def layer_grid(root, out, name, solid, dashed=None, extra=(), ylabel="ABX accuracy (%)", height=2.3, width=COL_W,
               models=True, row_labels=True, lo=100):
    """Variants x subsets; solid() -> seed curves, dashed() -> mean curve or None."""
    fig, axes = facet(2, 3, height, width=width, col_headers=SUBSET_HEADERS,
                      row_labels=[v for _, v in PAPER_VARIANTS] if row_labels else None)
    for r, (var, _) in enumerate(PAPER_VARIANTS):
        for c, (fam, cat, _) in enumerate(ptp.SUBSETS):
            ax = axes[r, c]
            chance(ax)
            for model, _, color, marker in ptp.MODELS:
                curves = solid(model, var, fam, cat)
                if curves:
                    m = np.mean(curves, axis=0)
                    if len(curves) > 1:
                        ax.fill_between(range(len(m)), np.min(curves, 0), np.max(curves, 0), color=color, alpha=0.18, lw=0)
                    ax.plot(range(len(m)), m, color=color, marker=marker, ms=MS, lw=LW, mew=0)
                    lo = min(lo, np.min(curves))
                d = dashed(model, var, fam, cat) if dashed else None
                if d is not None:
                    ax.plot(range(len(d)), d, color=color, lw=LW * 0.8, ls="--", alpha=0.9)
                    lo = min(lo, np.min(d))
    acc_axis(axes, lo)
    layer_axis(fig, axes)
    if ylabel:
        fig.supylabel(ylabel, fontsize=7.5)
    legend(fig, extra, models=models)
    save(fig, out, name)


def plot_layers(root, out):
    layer_grid(root, out, "layers",
               lambda m, v, f, c: ptp.seed_curves(root, m, v, "words", f, c),
               lambda m, v, f, c: ptp.seed_mean(root, m, v, "words_control", f, c),
               [("-", "true friends"), ("--", "control")])


def plot_context(root, out):
    iso = ptp.isolated_level(root)
    layer_grid(root, out, "context_layers",
               lambda m, v, f, c: ptp.seed_curves(root, m, v, "words_context_insent", f, c),
               lambda m, v, f, c: ptp.seed_mean(root, m, v, iso, f, c),
               [("-", "in context"), ("--", "isolated")])


def plot_words_side(root, out):
    iso = ptp.isolated_level(root)
    half = 0.49 * TEXT_W
    layer_grid(root, out, "words_side_isolated",
               lambda m, v, f, c: ptp.seed_curves(root, m, v, "words", f, c),
               lambda m, v, f, c: ptp.seed_mean(root, m, v, "words_control", f, c),
               [("-", "true friends"), ("--", "control")], width=half, row_labels=False, lo=60)
    layer_grid(root, out, "words_side_context",
               lambda m, v, f, c: ptp.seed_curves(root, m, v, "words_context_insent", f, c),
               lambda m, v, f, c: ptp.seed_mean(root, m, v, iso, f, c),
               [("-", "in sentence context"), ("--", "isolated (same pooling)")], width=half, models=False,
               ylabel=None, lo=60)


def plot_sentences(root, out):
    layer_grid(root, out, "sentences", lambda m, v, f, c: ptp.seed_curves(root, m, v, "sentences", f, c),
               ylabel="sentence ABX accuracy (%)")


def training_rows(root, layers):
    """[(row label, variant, layer)]."""
    where = {0: "first layer", -1: "last layer"}
    rows = [(v, var, layer) for layer in layers for var, v in PAPER_VARIANTS]
    if len(layers) > 1:
        rows = [(f"{where[layer]}\n{v.split(' (')[0]}", var, layer) for v, var, layer in rows]
    return rows


def plot_training(root, out, layers, name, height, top=True, bottom=True, width=COL_W, legend_part="all",
                  ylabel=True, row_labels=True):
    """top/bottom/legend_part: parts to draw, for stacked or side-by-side subfigures."""
    rows = training_rows(root, layers)
    fig, axes = facet(len(rows), 3, height, width=width, col_headers=SUBSET_HEADERS if top else None,
                      row_labels=[r[0] for r in rows] if row_labels else None)
    lo = 100
    for r, (_, var, layer) in enumerate(rows):
        for c, (fam, cat, _) in enumerate(ptp.SUBSETS):
            ax = axes[r, c]
            chance(ax)
            for model, _, color, marker in ptp.MODELS:
                run = f"{model}-{var}-s1"
                steps = ptp.steps_of(root, run)
                xs = [s / 1000 for s in steps]
                for level, ls in (("words", "-"), ("words_control", "--")):
                    ys = [ptp.acc(ptp.load(root, run, s, level, fam), cat) for s in steps]
                    if steps and all(y is not None for y in ys):
                        ys = [y[layer] for y in ys]
                        ax.plot(xs, ys, color=color, ls=ls, lw=LW if ls == "-" else LW * 0.8,
                                marker=marker if ls == "-" else None, ms=MS, mew=0)
                        lo = min(lo, min(ys))
    acc_axis(axes, lo)
    axes[0, 0].set_xticks([25, 50, 75, 100])
    axes[0, 0].set_xticklabels(["25k", "50k", "75k", "100k"])
    axes[0, 0].set_xlim(18, 107)
    if bottom:
        fig.supxlabel("training step", fontsize=7.5)
    if ylabel:
        fig.supylabel("ABX accuracy (%)", fontsize=7.5)
    if top:
        legend(fig, [("-", "true friends"), ("--", "control")] if legend_part != "models" else [],
               models=legend_part != "styles")
    save(fig, out, name)


def plot_density(root, out, n_bins=5):
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    fig, axes = facet(1, 3, 1.45, col_headers=SUBSET_HEADERS)
    for ax, (fam, cat, _) in zip(axes[0], ptp.SUBSETS):
        rows = [json.loads(l) for l in open(os.path.join(repo, fam, "true_friends_sentences.jsonl"), encoding="utf-8")]
        dens_all = np.array([t["cognate_density"] for t in rows])
        for model, _, color, marker in ptp.MODELS:
            zs = [ptp.load(root, f"{model}-original-s{sd}", "final", "sentences", fam) for sd in ptp.seeds_of(root, model, "original")]
            zs = [z for z in zs if z is not None and len(z["correct"]) == len(dens_all)]
            if not zs:
                continue
            sel = np.ones(len(dens_all), bool) if cat is None else zs[0]["script_category"] == cat
            dens = dens_all[sel]
            bins = np.digitize(dens, np.quantile(dens, np.linspace(0, 1, n_bins + 1)[1:-1]))
            last = np.mean([z["correct"][sel, -1] for z in zs], axis=0)
            ax.plot([100 * dens[bins == b].mean() for b in range(n_bins)], [100 * last[bins == b].mean() for b in range(n_bins)],
                    color=color, marker=marker, ms=MS, lw=LW, mew=0)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3, integer=True))
    for ax in axes[0]:
        ax.tick_params(labelbottom=True)
    fig.get_layout_engine().set(wspace=0.06)
    fig.supxlabel("cognate density (%)", fontsize=7.5)
    axes[0, 0].set_ylabel("ABX acc., last layer (%)")
    legend(fig)
    save(fig, out, "sentences_density")


def plot_char_top1(root, out):
    pc.MODELS = ptp.MODELS
    curves = {}
    for stem in ("chars", "chars_context"):
        pc.STEM = stem
        for model, *_ in ptp.MODELS:
            for var, _ in PAPER_VARIANTS:
                cv = pc.metric_curves(pc.load_json(root, model, var), "top1")
                if len(cv):
                    curves[stem, model, var] = cv
    pc.STEM = "chars"
    n = pc.n_cyrillic(root)
    conds = (("chars", "isolated"), ("chars_context", "in script context"))
    fig, axes = facet(2, 2, 2.15, col_headers=[l for _, l in conds], row_labels=[v for _, v in PAPER_VARIANTS])
    for r, (var, _) in enumerate(PAPER_VARIANTS):
        for c, (stem, _) in enumerate(conds):
            ax = axes[r, c]
            for model, _, color, marker in ptp.MODELS:
                cv = curves.get((stem, model, var))
                if cv is None:
                    continue
                x = range(cv.shape[1])
                if len(cv) > 1:
                    ax.fill_between(x, cv.min(0), cv.max(0), color=color, alpha=0.18, lw=0)
                ax.plot(x, cv.mean(0), color=color, marker=marker, ms=MS, lw=LW, mew=0)
    axes[0, 0].set_ylim(0, n + 1)
    axes[0, 0].set_yticks(range(0, n + 1, 8))
    layer_axis(fig, axes)
    fig.supylabel(f"letters matched (of {n})", fontsize=7.5)
    legend(fig)
    save(fig, out, "char_top1")


def plot_tsne(root, out, layers=(0, 6, 10, 12)):
    models = [m for m in ptp.MODELS if os.path.exists(os.path.join(root, f"{m[0]}-original-s1", "clusters_2d.npz"))]
    zs = {m[0]: np.load(os.path.join(root, f"{m[0]}-original-s1", "clusters_2d.npz")) for m in models}
    fig, axes = facet(len(models), len(layers), 1.42 * len(models) + 0.55, width=TEXT_W,
                      col_headers=[f"layer {l}" for l in layers], row_labels=[m[1].split(" (")[0] for m in models],
                      sharey=False)
    for c, layer in enumerate(layers):
        for r, (model, *_) in enumerate(models):
            ax = axes[r, c]
            xy, langs = zs[model][f"tsne_{layer}"], zs[model]["lang"]
            for lang, col in pcl.LANG_COLOURS.items():
                sel = langs == lang
                ax.scatter(xy[sel, 0], xy[sel, 1], s=1.2, color=col, lw=0, rasterized=True)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for s in ax.spines.values():
                s.set_color(GRID)
    h = [Line2D([], [], marker="o", ls="", color=col, ms=3.5, label=lang) for lang, col in pcl.LANG_COLOURS.items()]
    strip = 0.38 / fig.get_figheight()   # legend strip below the panels
    fig.get_layout_engine().set(rect=(0, strip, 1, 1 - strip))
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0), ncol=11, frameon=False, handletextpad=0.05,
               columnspacing=0.8, borderaxespad=0)
    save(fig, out, "tsne")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("probes")
    ap.add_argument("chars")
    ap.add_argument("clusters")
    ap.add_argument("out", nargs="?", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "plots", "paper"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    ptp.MODELS[:] = [m for m in ptp.MODELS if m[0] in PAPER_MODELS]
    ptp.VARIANTS[:] = PAPER_VARIANTS
    plot_layers(args.probes, args.out)
    plot_training(args.probes, args.out, [0], "training_layer0", 2.0)
    plot_training(args.probes, args.out, [-1], "training", 2.0)
    plot_training(args.probes, args.out, [0, -1], "training_both", 3.4)
    plot_training(args.probes, args.out, [0], "training_sub_first", 1.85, bottom=False)
    plot_training(args.probes, args.out, [-1], "training_sub_last", 1.65, top=False)
    half = 0.49 * TEXT_W   # subfigure{0.49\textwidth}
    plot_training(args.probes, args.out, [0], "training_side_first", 2.0, width=half, legend_part="models",
                  row_labels=False)
    plot_training(args.probes, args.out, [-1], "training_side_last", 2.0, width=half, legend_part="styles",
                  ylabel=False)
    plot_context(args.probes, args.out)
    plot_words_side(args.probes, args.out)
    plot_sentences(args.probes, args.out)
    plot_density(args.probes, args.out)
    plot_char_top1(args.chars, args.out)
    plot_tsne(args.clusters, args.out)
