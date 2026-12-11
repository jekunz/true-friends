"""Per-layer Cyrillic-Latin letter probes (is the nearest Latin letter a transliteration?).

Output: <out>/<run>[/step-XXXXXXX]/chars[_context].json + chars[_context]_sim.npz.
Usage: python pretraining/char_probes.py --run-dir <RUN_ROOT>/pixel-original-s1 --out <CHAR_RESULTS> [--steps all]
       python pretraining/char_probes.py --summarize <CHAR_RESULTS> [--steps]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_models import REPO, PixelEmbedder, TextEmbedder, list_checkpoints  # noqa: E402
from translit import transliterate  # noqa: E402

# basic 26 + Latin-script counterparts of ч ш ж ћ ђ
LATIN = "abcdefghijklmnopqrstuvwxyzčćđšž"
# Cyrillic -> accepted Latin letters (translit, base, alternatives)
SCRIPTS = {
    "Cyrillic": {"а": "a", "б": "b", "в": "v", "г": "gh", "д": "d", "е": "e", "ж": "žzj", "з": "z", "и": "iy",
                 "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t",
                 "у": "u", "ф": "f", "х": "hx", "ц": "c",
                 "і": "i", "ґ": "g", "й": "j", "ј": "j", "ы": "y", "э": "e", "ч": "čc", "ш": "šs", "ћ": "ćc",
                 "ђ": "đd"}
}
# letters of each Cyrillic language (contexts for --context)
COMMON = "абвгдежзиклмнопрстуфхцчш"
ALPHABETS = {
    "rus": COMMON + "йыэ", "ukr": COMMON + "іґй", "bel": "абвгдежзклмнопрстуфхцчш" + "ійыэ",
    "bul": COMMON + "й", "srp": COMMON + "јћђ", "mkd": COMMON + "ј",
}
SOUND_VS_SHAPE = {"р": ("r", "p"), "с": ("s", "c"), "у": ("u", "y"), "х": ("h", "x"), "в": ("v", "b"), "н": ("n", "h")}
UNK = 1


@torch.no_grad()
def letter_reps(embedder, letters):
    if isinstance(embedder, PixelEmbedder):
        pvs, ams = zip(*(embedder.render(ch) for ch in letters))
        pv, am = torch.stack(pvs).to(embedder.device), torch.stack(ams).to(embedder.device)
        hs = embedder.vit(pixel_values=pv, attention_mask=am, patch_mask=None, output_hidden_states=True).hidden_states
        return np.stack([h[:, 1, :].float().cpu().numpy() for h in hs])          # the letter's patch
    out = []
    for ch in letters:
        ids = torch.tensor([embedder.ids(ch)], device=embedder.device)
        hs = embedder.model(input_ids=ids, attention_mask=torch.ones_like(ids), output_hidden_states=True).hidden_states
        out.append(np.stack([h[0, 1:-1].float().mean(0).cpu().numpy() for h in hs]))   # without [CLS]/[SEP]
    return np.stack(out, axis=1)


N_CONTEXTS = 10   # sentences per language
CONTEXT_LANGS = tuple(ALPHABETS)


def load_contexts(n=N_CONTEXTS):
    """{lang: [(left, right)]} sentence halves, Cyrillic and transliterated."""
    found = {lang: {} for lang in CONTEXT_LANGS}
    for line in open(os.path.join(REPO, "slavic", "true_friends_sentences.jsonl"), encoding="utf-8"):
        t = json.loads(line)
        for key, lang_key in (("X", "X_lang"), ("A", "A_lang")):
            if t[lang_key] in found and len(t[key].split()) >= 8:
                found[t[lang_key]].setdefault(t["sentence_id"], t[key])
    cyr, lat = {}, {}
    for lang, by_id in found.items():
        texts = [by_id[k] for k in sorted(by_id)[:n]]
        cyr[lang] = [(" ".join(w[:len(w) // 2]), " ".join(w[len(w) // 2:])) for w in (s.split() for s in texts)]
        lat[lang] = [(transliterate(a, lang), transliterate(b, lang)) for a, b in cyr[lang]]
    return cyr, lat


def word_letters(cyr_ctx):
    """Cyrillic letters that also occur as one-letter words in the contexts."""
    out = set()
    for lang, pairs in cyr_ctx.items():
        words = {w.strip(".,;:!?«»\"()").lower() for a, b in pairs for w in (a + " " + b).split()}
        out |= {c for c in ALPHABETS[lang] if c in words and c in SCRIPTS["Cyrillic"]}
    return sorted(out)


@torch.no_grad()
def letter_reps_context(embedder, letters, batch=40):
    cyr_ctx, lat_ctx = load_contexts()
    cyr_set = {c for m in SCRIPTS.values() for c in m}
    all_lat = [p for lang in CONTEXT_LANGS for p in lat_ctx[lang]]
    texts, spans, owner = [], [], []
    for k, ch in enumerate(letters):
        ctxs = [p for lang in CONTEXT_LANGS if ch in ALPHABETS[lang] for p in cyr_ctx[lang]] if ch in cyr_set else all_lat
        for left, right in ctxs:
            texts.append(f"{left} {ch} {right}")
            spans.append((len(left) + 1, len(left) + 2))
            owner.append(k)
    reps = np.concatenate([embedder.embed_spans(texts[i:i + batch], spans[i:i + batch])
                           for i in range(0, len(texts), batch)], axis=1)
    owner = np.array(owner)
    return np.stack([reps[:, owner == k].mean(1) for k in range(len(letters))], axis=1)


def probe(embedder, sims=None, context=False, center="all"):
    letters = [c for s in SCRIPTS.values() for c in s] + list(LATIN)
    unk = {}
    if isinstance(embedder, TextEmbedder) and embedder.kind in ("subword", "codepoint"):
        unk = {name: sum(UNK in embedder.ids(c)[1:-1] for c in m) for name, m in SCRIPTS.items()}
    reps = letter_reps_context(embedder, letters) if context else letter_reps(embedder, letters)
    return analyse(reps, letters, unk, sims, center)


def analyse(reps, letters, unk=None, sims=None, center="all"):
    """center: subtract the mean of all letters ("all") or per script ("script")."""
    unk = unk or {}
    idx = {ch: i for i, ch in enumerate(letters)}
    n_cyr = sum(len(m) for m in SCRIPTS.values())
    layers = []
    for layer in reps:
        if center == "script":
            v = np.concatenate([layer[:n_cyr] - layer[:n_cyr].mean(0, keepdims=True),
                                layer[n_cyr:] - layer[n_cyr:].mean(0, keepdims=True)])
        else:
            v = layer - layer.mean(0, keepdims=True)
        v = v / np.linalg.norm(v, axis=1, keepdims=True).clip(1e-9)
        sim = v @ v.T
        rank = lambda c, t: sorted(LATIN, key=lambda x: -sim[idx[c], idx[x]]).index(t) + 1
        res = {}
        cyr = [c for m in SCRIPTS.values() for c in m]
        block = sim[np.ix_([idx[c] for c in cyr], [idx[x] for x in LATIN])]   # [32, 31]
        if sims is not None:
            sims.append(block)
        res["nearest"] = {c: [[LATIN[j], round(float(block[i, j]), 4)] for j in np.argsort(-block[i])[:3]]
                          for i, c in enumerate(cyr)}
        for name, m in SCRIPTS.items():
            ranks = [min(rank(c, l) for l in m[c]) for c in m]
            res[name] = {"translit_top1": int(sum(r == 1 for r in ranks)), "n_letters": len(m),
                         "median_rank": float(np.median(ranks)),
                         "translit_cos": round(float(np.mean([max(sim[idx[c], idx[l]] for l in m[c]) for c in m])), 4),
                         "mean_cos_latin": round(float(np.mean([sim[idx[c], idx[l]] for c in m for l in LATIN])), 4)}
            if name in unk:
                res[name]["unk_letters"] = int(unk[name])
        sv = {c: (rank(c, s), rank(c, sh)) for c, (s, sh) in SOUND_VS_SHAPE.items()}
        res["sound_vs_shape"] = {"sound_wins": int(sum(a < b for a, b in sv.values())),
                                 "ranks": {c: {"sound": a, "shape": b} for c, (a, b) in sv.items()}}
        layers.append(res)
    return layers


def run_probes(args):
    run = os.path.basename(os.path.normpath(args.run_dir))
    kind, variant = run.split("-")[0], run.split("-")[1]
    available = list_checkpoints(args.run_dir, kind)
    if args.steps == "all":
        wanted = sorted(k for k in available if k != "final") + (["final"] if "final" in available else [])
    else:
        wanted = [k if k == "final" else int(k) for k in args.steps.split(",")]
    missing = [k for k in wanted if k not in available]
    if missing:
        print(f"{run}: not available: {missing} (have: {sorted(available, key=str)})", flush=True)
    for step in [k for k in wanted if k in available]:
        out_dir = os.path.join(args.out, run) if step == "final" else os.path.join(args.out, run, f"step-{step:07d}")
        stem = "chars_context" if args.context else "chars"
        path = os.path.join(out_dir, f"{stem}.json")
        sim_path = os.path.join(out_dir, f"{stem}_sim.npz")
        if os.path.exists(path) and os.path.exists(sim_path) and not args.overwrite:
            print(f"{run} [{step}]: already probed, skipping", flush=True)
            continue
        src = available[step]
        emb = PixelEmbedder(src, args.device) if kind == "pixel" else TextEmbedder(src, kind, args.device)
        sims, extra, extra_sims = [], {}, {}
        if args.context:
            letters = [c for m in SCRIPTS.values() for c in m] + list(LATIN)
            reps = letter_reps_context(emb, letters)
            layers = analyse(reps, letters, sims=sims)
            sims_sc = []
            extra = {"layers_script_centred": analyse(reps, letters, sims=sims_sc, center="script"),
                     "contexts_per_language": N_CONTEXTS, "context_languages": list(CONTEXT_LANGS),
                     "word_letters": word_letters(load_contexts()[0])}
            extra_sims = {"sim_script_centred": np.stack(sims_sc).astype(np.float32)}
        else:
            layers = probe(emb, sims)
        os.makedirs(out_dir, exist_ok=True)
        np.savez_compressed(sim_path, sim=np.stack(sims).astype(np.float32), **extra_sims,
                            cyrillic=np.array([c for m in SCRIPTS.values() for c in m]), latin=np.array(list(LATIN)))
        with open(path, "w") as f:
            json.dump({"run": run, "model": kind, "variant": variant, "step": step, "source": src, "layers": layers,
                       **extra}, f, indent=1)
        last = layers[-1]
        print(f"{run} [{step}]: last layer -- " + ", ".join(
            f"{n} {last[n]['translit_top1']}/{last[n]['n_letters']}" for n in SCRIPTS)
              + f"; sound beats look-alike {last['sound_vs_shape']['sound_wins']}/6", flush=True)
        del emb
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if missing:
        sys.exit(1)


def summarize(root, with_steps):
    paths = glob.glob(os.path.join(root, "*", "chars.json"))
    if with_steps:
        paths += glob.glob(os.path.join(root, "*", "step-*", "chars.json"))
    rows = [json.load(open(p)) for p in paths]
    order = {"original": 0, "romanized": 1, "mixed": 2}
    rows.sort(key=lambda d: (order.get(d["variant"], 9), d["model"], d["run"],
                             10**9 if d["step"] == "final" else int(d["step"])))
    print("Nearest Latin letter = transliteration (count of letters), last layer | best layer (index: count)")
    print("sound = sound beats look-alike for р с у х в н (of 6)\n")
    h = f"{'run':30s}" + "".join(f"{n[:3]+' last':>10s}{'best':>9s}" for n in SCRIPTS) + f"{'sound last':>12s}{'best':>9s}"
    print(h); print("-" * len(h))
    for d in rows:
        L = d["layers"]
        label = d["run"] if d["step"] == "final" else f"  {d['run']} @{int(d['step']) // 1000}k"
        cells = ""
        for n in SCRIPTS:
            vals = [l[n]["translit_top1"] for l in L]
            b = int(np.argmax(vals))
            cells += f"{vals[-1]:>6d}/{L[-1][n]['n_letters']:<3d}{b:>5d}:{vals[b]:<3d}"
        sw = [l["sound_vs_shape"]["sound_wins"] for l in L]
        b = int(np.argmax(sw))
        print(f"{label:30s}{cells}{sw[-1]:>10d}/6{b:>5d}:{sw[b]}")
    print("\nRomanized runs never saw Cyrillic in training.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir")
    p.add_argument("--out")
    p.add_argument("--steps", default="final", help='"final", "all", or e.g. 25000,50000')
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--context", action="store_true",
                   help="letters as one-letter words inside sentences of their script (chars_context.json)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--summarize", metavar="CHAR_RESULTS", help="print the overview table and exit")
    args = p.parse_args()
    if args.summarize:
        summarize(args.summarize, with_steps=args.steps != "final")
    elif args.run_dir and args.out:
        run_probes(args)
    else:
        p.error("--run-dir and --out, or --summarize")


if __name__ == "__main__":
    main()
