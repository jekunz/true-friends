"""Plots of the sentence clustering (cluster_sentences.py output), mean over seeds.

Outputs: clusters_neighbours, clusters_nmi, clusters_tsne_layer<L> (.pdf/.png).
Usage: python pretraining/plot_clusters.py <CLUSTER_RESULTS> [<out dir>] [--models pixel,subword,codepoint]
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_trained_probes import GRID, MODELS, MUTED, TEXT, save   # noqa: E402

VARIANTS = [("original", "original"), ("mixed", "+translit")]
CLASSES = [("translation", "translation", "#2a78d6"), ("same language", "same language", "#0b0b0b"),
           ("same family + script", "same family + script", "#eda100"),
           ("same family, other script", "same family, other script", "#8a4fd0"),
           ("other family", "other family", "#c4c3be")]
GROUPINGS = [("script", "script", "#e34948"), ("family", "family", "#eda100"), ("branch", "branch", "#1baf7a"),
             ("lang", "language", "#0b0b0b"), ("sentence_id", "sentence (content)", "#2a78d6")]
LANG_COLOURS = {  # Cyrillic Slavic blue, Latin Slavic green, Germanic red
    "rus": "#0b3d91", "ukr": "#1f5fbf", "bel": "#4a86e8", "bul": "#6fa8dc", "mkd": "#9fc5e8", "srp": "#3d5a80",
    "pol": "#1e7b34", "ces": "#38a852", "slk": "#6cc070", "hrv": "#93d18d", "slv": "#2e8b57", "bos": "#a8d5a2",
    "eng": "#b22222", "deu": "#e34948", "nld": "#f08a5d", "afr": "#f4a259", "ltz": "#eda100",
    "swe": "#8b4513", "dan": "#c0763a", "nob": "#d9a066", "isl": "#e6c08a",
}


def runs(root, model, var):
    return [json.load(open(p)) for p in sorted(glob.glob(os.path.join(root, f"{model}-{var}-s*", "clusters.json")))]


def neighbours(d):
    """[layers, classes], other-family classes merged."""
    out = []
    for l in d["layers"]:
        nb = l["neighbours"]
        out.append([nb["translation"], nb["same language"], nb["same family + script"], nb["same family, other script"],
                    nb["other family, same script"] + nb["other family + script"]])
    return np.array(out)


def plot_neighbours(root, out):
    fig, axes = plt.subplots(len(VARIANTS), len(MODELS), figsize=(2.75 * len(MODELS), 2.5 * len(VARIANTS) + 0.6),
                             sharex=True, sharey=True, constrained_layout=True, squeeze=False)
    for r, (var, vlabel) in enumerate(VARIANTS):
        for c, (model, mlabel, _, _) in enumerate(MODELS):
            ax = axes[r, c]
            ax.set_title(f"{mlabel.split(' (')[0]} · {vlabel}", fontsize=9, color=TEXT, loc="left")
            ds = runs(root, model, var)
            if not ds:
                continue
            M = np.mean([neighbours(d) for d in ds], axis=0) * 100
            x = np.arange(M.shape[0])
            ax.stackplot(x, M.T, colors=[col for *_, col in CLASSES], alpha=0.9, lw=0)
            ch = ds[0]["chance"]["neighbours"]
            cum = np.cumsum([ch["translation"], ch["same language"], ch["same family + script"],
                             ch["same family, other script"]]) * 100
            for y in cum:
                ax.axhline(y, color="white", lw=0.8, ls=":")
            ax.set_ylim(0, 100)
            ax.set_xlim(0, M.shape[0] - 1)
            ax.set_xticks(range(0, 13, 3))
            if r == len(VARIANTS) - 1:
                ax.set_xlabel("layer")
            if c == 0:
                ax.set_ylabel("10 nearest neighbours (%)")
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=col, label=lab) for _, lab, col in CLASSES], loc="outside upper center",
               ncol=len(CLASSES), frameon=False, fontsize=8)
    save(fig, out, "clusters_neighbours")


def plot_nmi(root, out):
    fig, axes = plt.subplots(len(VARIANTS), len(MODELS), figsize=(2.75 * len(MODELS), 2.5 * len(VARIANTS) + 0.6),
                             sharex=True, sharey=True, constrained_layout=True, squeeze=False)
    for r, (var, vlabel) in enumerate(VARIANTS):
        for c, (model, mlabel, _, _) in enumerate(MODELS):
            ax = axes[r, c]
            ax.set_title(f"{mlabel.split(' (')[0]} · {vlabel}", fontsize=9, color=TEXT, loc="left")
            ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
            ds = runs(root, model, var)
            for g, glabel, col in GROUPINGS:
                cv = np.array([[l["kmeans"][g]["nmi"] for l in d["layers"]] for d in ds])
                if not len(cv):
                    continue
                x = range(cv.shape[1])
                if len(cv) > 1:
                    ax.fill_between(x, cv.min(0), cv.max(0), color=col, alpha=0.15, lw=0)
                ax.plot(x, cv.mean(0), color=col, lw=1.8)
            ax.set_ylim(0, 1.02)
            ax.set_xticks(range(0, 13, 3))
            if r == len(VARIANTS) - 1:
                ax.set_xlabel("layer")
            if c == 0:
                ax.set_ylabel("k-means NMI")
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], color=col, lw=2, label=lab) for _, lab, col in GROUPINGS],
               loc="outside upper center", ncol=len(GROUPINGS), frameon=False, fontsize=8)
    save(fig, out, "clusters_nmi")


def plot_tsne(root, out, layer):
    panels = [(m, p) for m in MODELS
              for p in sorted(glob.glob(os.path.join(root, f"{m[0]}-original-s1", "clusters_2d.npz")))]
    panels = [(m, np.load(p)) for m, p in panels]
    panels = [(m, z) for m, z in panels if f"tsne_{layer}" in z]
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(3.0 * len(panels), 3.3), constrained_layout=True, squeeze=False)
    for ax, ((model, mlabel, _, _), z) in zip(axes[0], panels):
        xy, langs = z[f"tsne_{layer}"], z["lang"]
        for lang, col in LANG_COLOURS.items():
            sel = langs == lang
            ax.scatter(xy[sel, 0], xy[sel, 1], s=2.5, color=col, lw=0, label=lang)
        ax.set_title(f"{mlabel.split(' (')[0]} · layer {layer}", fontsize=9, color=TEXT, loc="left")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", color=col, ms=4, label=lang) for lang, col in LANG_COLOURS.items()]
    fig.legend(handles=h, loc="outside lower center", ncol=11, frameon=False, fontsize=7, handletextpad=0.1,
               columnspacing=0.6)
    save(fig, out, f"clusters_tsne_layer{layer}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--models", default="pixel,subword,codepoint")
    args = ap.parse_args()
    out = args.out or os.path.join(args.root, "plots")
    os.makedirs(out, exist_ok=True)
    MODELS[:] = [m for m in MODELS if m[0] in args.models.split(",") and glob.glob(os.path.join(args.root, f"{m[0]}-*"))]
    plot_neighbours(args.root, out)
    plot_nmi(args.root, out)
    for layer in (0, 6, 10, 12):
        plot_tsne(args.root, out, layer)
