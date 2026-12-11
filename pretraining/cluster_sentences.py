"""Per layer: do FLORES sentence embeddings cluster by script, family, language or content?

Output: <out>/<run>/clusters.json (neighbours, agreement, k-means, silhouette) + clusters_2d.npz.
Usage: python pretraining/cluster_sentences.py --run-dir <RUN_ROOT>/pixel-original-s1 --out <CLUSTER_RESULTS>
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_models import PixelEmbedder, TextEmbedder, list_checkpoints  # noqa: E402
from translit import CYRILLIC_LANGS, transliterate  # noqa: E402

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "flores_parallel.jsonl")
GROUPINGS = ("script", "family", "branch", "lang", "sentence_id")
K = 10
PROJECT_LAYERS = (0, 6, 10, 12)
NEIGHBOUR_CLASSES = ("translation", "same language", "same family + script", "same family, other script",
                     "other family, same script", "other family + script")


def load_sentences(romanize):
    rows = [json.loads(line) for line in open(DATA, encoding="utf-8")]
    if romanize:
        for r in rows:
            if r["lang"] in CYRILLIC_LANGS:
                r["text"] = transliterate(r["text"], r["lang"])
    return rows


@torch.no_grad()
def embed_all(embedder, texts, kind, batch_size):
    pooling = "char" if kind == "byte" else "mean"
    out = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i:i + batch_size]
        out.append(embedder.embed_spans(chunk, [(0, len(t)) for t in chunk], pooling))
    return np.concatenate(out, axis=1)


def neighbour_classes(rows):
    """[n, n] NEIGHBOUR_CLASSES index per pair, -1 on the diagonal."""
    lab = {g: np.array([r[g] for r in rows]) for g in ("sentence_id", "lang", "family", "script")}
    same = {g: lab[g][:, None] == lab[g][None, :] for g in lab}
    c = np.full(same["lang"].shape, 5)
    c[~same["family"] & same["script"]] = 4
    c[same["family"] & ~same["script"]] = 3
    c[same["family"] & same["script"]] = 2
    c[same["lang"]] = 1
    c[same["sentence_id"] & ~same["lang"]] = 0
    np.fill_diagonal(c, -1)
    return c, same


def nmi_ari(labels, n_clusters, X, seed=0):
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    pred = KMeans(n_clusters=n_clusters, n_init=4, random_state=seed).fit_predict(X)
    return float(normalized_mutual_info_score(labels, pred)), float(adjusted_rand_score(labels, pred))


def analyse_layer(X, rows, classes, same):
    from sklearn.metrics import silhouette_score
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True).clip(1e-9)
    sim = Xn @ Xn.T
    np.fill_diagonal(sim, -np.inf)
    nn = np.argsort(-sim, axis=1)[:, :K]
    rows_idx = np.arange(len(rows))[:, None]
    comp = [float((classes[rows_idx, nn] == c).mean()) for c in range(len(NEIGHBOUR_CLASSES))]
    res = {"neighbours": dict(zip(NEIGHBOUR_CLASSES, comp))}
    res["agreement"], res["kmeans"], res["silhouette"] = {}, {}, {}
    for g in GROUPINGS:
        labels = np.array([r[g] for r in rows])
        s = same["sentence_id" if g == "sentence_id" else g] if g in same else labels[:, None] == labels[None, :]
        res["agreement"][g] = float(s[rows_idx, nn].mean())
        n_classes = len(set(labels))
        res["kmeans"][g] = dict(zip(("nmi", "ari"), nmi_ari(labels, n_classes, Xn)))
        res["silhouette"][g] = float(silhouette_score(Xn, labels, metric="cosine"))
    return res


def chance(rows, classes, same):
    """Neighbour composition / agreement for random neighbours."""
    n = len(rows)
    off = ~np.eye(n, dtype=bool)
    out = {"neighbours": {name: float((classes[off] == c).mean()) for c, name in enumerate(NEIGHBOUR_CLASSES)},
           "agreement": {}}
    for g in GROUPINGS:
        labels = np.array([r[g] for r in rows])
        s = same[g] if g in same else labels[:, None] == labels[None, :]
        out["agreement"][g] = float(s[off].mean())
    return out


def project(X, seed=0):
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True).clip(1e-9)
    pca = PCA(n_components=2, random_state=seed).fit_transform(Xn)
    tsne = TSNE(n_components=2, metric="cosine", init="pca", perplexity=30, random_state=seed).fit_transform(Xn)
    return pca.astype(np.float32), tsne.astype(np.float32)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--projections-only", action="store_true",
                   help="only (re)compute clusters_2d.npz for PROJECT_LAYERS missing from it (keeps clusters.json)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    run = os.path.basename(os.path.normpath(args.run_dir))
    kind, variant = run.split("-")[0], run.split("-")[1]
    out_dir = os.path.join(args.out, run)
    proj_path = os.path.join(out_dir, "clusters_2d.npz")
    if args.projections_only:
        have = dict(np.load(proj_path)) if os.path.exists(proj_path) else {}
        if all(f"tsne_{l}" in have for l in PROJECT_LAYERS) and not args.overwrite:
            print(f"{run}: projections complete, skipping", flush=True)
            return
    elif os.path.exists(os.path.join(out_dir, "clusters.json")) and not args.overwrite:
        print(f"{run}: already analysed, skipping", flush=True)
        return
    source = list_checkpoints(args.run_dir, kind)["final"]
    embedder = PixelEmbedder(source, args.device) if kind == "pixel" else TextEmbedder(source, kind, args.device)
    rows = load_sentences(romanize=(variant == "romanized"))
    t0 = time.time()
    reps = embed_all(embedder, [r["text"] for r in rows], kind, args.batch_size)
    print(f"{run}: embedded {len(rows)} sentences x {reps.shape[0]} layers [{time.time() - t0:.0f}s]", flush=True)
    del embedder
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if args.projections_only:
        for layer in PROJECT_LAYERS:
            if layer < reps.shape[0] and (args.overwrite or f"tsne_{layer}" not in have):
                have[f"pca_{layer}"], have[f"tsne_{layer}"] = project(reps[layer].astype(np.float64))
        os.makedirs(out_dir, exist_ok=True)
        have.update({g: np.array([r[g] for r in rows]) for g in GROUPINGS})
        np.savez_compressed(proj_path, **have)
        print(f"wrote {proj_path}")
        return

    classes, same = neighbour_classes(rows)
    layers = []
    for layer, X in enumerate(reps):
        layers.append(analyse_layer(X.astype(np.float64), rows, classes, same))
        nb = layers[-1]["neighbours"]
        print(f"  layer {layer:2d}: neighbours translation {nb['translation']:.2f}  same language {nb['same language']:.2f}"
              f"  same family+script {nb['same family + script']:.2f}  same family/other script "
              f"{nb['same family, other script']:.2f}  other family {nb['other family, same script'] + nb['other family + script']:.2f}",
              flush=True)
    proj = {}
    for layer in PROJECT_LAYERS:
        if layer < reps.shape[0]:
            proj[f"pca_{layer}"], proj[f"tsne_{layer}"] = project(reps[layer].astype(np.float64))
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(os.path.join(out_dir, "clusters_2d.npz"), **proj,
                        **{g: np.array([r[g] for r in rows]) for g in GROUPINGS})
    with open(os.path.join(out_dir, "clusters.json"), "w") as f:
        json.dump({"run": run, "model": kind, "variant": variant, "source": source, "k": K,
                   "n_sentences": len(rows), "chance": chance(rows, classes, same), "layers": layers}, f, indent=1)
    print(f"wrote {out_dir}/")


if __name__ == "__main__":
    main()
