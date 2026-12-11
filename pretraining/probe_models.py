"""Per-layer ABX probes of the trained models on the true-friends test sets.

Output: <out>/<run>[/<analysis>][/step-XXXXXXX]/<level>__<family>.npz + summary.json.
Usage: python pretraining/probe_models.py --run-dir <RUN_ROOT>/byte-original-s1 --out <RESULTS_ROOT> [--steps all]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from translit import CYRILLIC_LANGS, transliterate  # noqa: E402

LEVELS = {"words": "words_powered", "words_control": "words_control",
          "words_context": "words_context", "words_context_insent": "words_context", "words_bare": "words_powered",
          "sentences": "sentences"}
# per slot: (word, context, span, language) keys
CONTEXT_SLOTS = {
    "words_context": [("X", "X_context", "X_span", "X_lang"), ("A", "A_context", "A_span", "A_lang"),
                      ("B", "B_context", "B_span", "B_lang")],
    "words_context_insent": [("X", "X_context", "X_span", "X_lang"), ("A", "A_context", "A_span", "A_lang"),
                             ("B_insent", "A_context", "B_insent_span", "A_lang")],
}
DEFAULT_LEVELS = ("words", "words_control")
FAMILIES = ("slavic", "germanic")
# kind -> (center, pooling); sync with summarize_probes.DEFAULT_ANALYSIS
DEFAULTS = {"byte": ("script", "char")}
UNK, CLS, SEP, N_SPECIAL = 1, 2, 3, 5


def latest_version(run_dir):
    versions = sorted(glob.glob(os.path.join(run_dir, "lightning_logs", "version_*")),
                      key=lambda p: int(p.rsplit("_", 1)[1]))
    if not versions:
        sys.exit(f"no lightning_logs/version_* in {run_dir}")
    return versions


def list_checkpoints(run_dir, kind):
    """{step or "final": path}; the newest version folder wins."""
    found = {}
    for v in latest_version(run_dir):
        if kind == "pixel":
            for path in glob.glob(os.path.join(v, "checkpoints", "*step=*.ckpt")):
                found[int(re.search(r"step=(\d+)", path).group(1))] = path
            if os.path.exists(os.path.join(v, "checkpoints", "last.ckpt")):
                found["final"] = os.path.join(v, "checkpoints", "last.ckpt")
        else:
            for path in glob.glob(os.path.join(v, "hf", "step-*")):
                found[int(path.rsplit("-", 1)[1])] = path
            if os.path.isdir(os.path.join(v, "hf", "final")):
                found["final"] = os.path.join(v, "hf", "final")
    return found


# embed(texts) -> [n_layers, batch, hidden]

class TextEmbedder:
    def __init__(self, export, kind, device):
        from transformers import AutoModel
        self.source = export
        self.kind, self.device = kind, device
        self.model = AutoModel.from_pretrained(export, attn_implementation="sdpa").to(device).eval()
        if kind == "subword":
            from transformers import AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained(os.path.join(export, "tokenizer"))
        elif kind == "codepoint":
            meta = json.load(open(os.path.join(export, "tokenizer", "codepoint_tokenizer.json"), encoding="utf-8"))
            self.char_ids = {ch: meta["n_special"] + i for i, ch in enumerate(meta["chars"])}
        self.max_len = 512 if kind == "subword" else 2560

    def ids(self, text):
        if self.kind == "byte":
            body = [b + N_SPECIAL for b in text.encode("utf-8")]
        elif self.kind == "codepoint":
            body = [self.char_ids.get(ch, UNK) for ch in text]
        else:
            body = self.tok(text, add_special_tokens=False)["input_ids"]
        return [CLS] + body[: self.max_len - 2] + [SEP]

    @torch.no_grad()
    def _forward(self, seqs):
        """-> (hidden states per layer, attention mask)."""
        n = max(len(s) for s in seqs)
        input_ids = torch.zeros(len(seqs), n, dtype=torch.long)
        mask = torch.zeros(len(seqs), n, dtype=torch.long)
        for i, s in enumerate(seqs):
            input_ids[i, : len(s)] = torch.tensor(s)
            mask[i, : len(s)] = 1
        input_ids, mask = input_ids.to(self.device), mask.to(self.device)
        with torch.autocast(self.device.split(":")[0], dtype=torch.bfloat16, enabled=self.device.startswith("cuda")):
            hs = self.model(input_ids=input_ids, attention_mask=mask, output_hidden_states=True).hidden_states
        return hs, mask

    @staticmethod
    def _pool(hs, w):
        w = w.to(hs[0].device).unsqueeze(-1)
        return np.stack([(h.float() * w).sum(1).cpu().numpy() for h in hs])

    @staticmethod
    def _char_weights(text, offset):
        """Byte position -> weight; each character weighs 1/n_chars."""
        w = {}
        pos = offset
        for ch in text:
            nb = len(ch.encode("utf-8"))
            for j in range(nb):
                w[pos + j] = 1.0 / (nb * len(text))
            pos += nb
        return w

    @torch.no_grad()
    def embed(self, texts, pooling="mean"):
        """mean: all positions incl. CLS/SEP; char: per character, no CLS/SEP."""
        seqs = [self.ids(t) for t in texts]
        hs, mask = self._forward(seqs)
        if pooling == "char":
            w = torch.zeros(mask.shape)
            for i, t in enumerate(texts):
                for pos, v in self._char_weights(t, 1).items():
                    if pos < len(seqs[i]) - 1:
                        w[i, pos] = v
            return self._pool(hs, w)
        m = mask.float().cpu()
        return self._pool(hs, m / m.sum(1, keepdim=True))

    @torch.no_grad()
    def embed_spans(self, contexts, spans, pooling="mean"):
        """Pool over the span [start, end) of the full sentence."""
        seqs, rows = [], []
        for ctx, (a, b) in zip(contexts, spans):
            if self.kind == "subword":
                enc = self.tok(ctx, add_special_tokens=False, return_offsets_mapping=True)
                ids, offs = enc["input_ids"][: self.max_len - 2], enc["offset_mapping"][: self.max_len - 2]
                pos = {1 + j: 1.0 for j, (s0, e0) in enumerate(offs) if e0 > s0 and s0 < b and e0 > a}
            elif self.kind == "byte":
                ids = [x + N_SPECIAL for x in ctx.encode("utf-8")][: self.max_len - 2]
                start = 1 + len(ctx[:a].encode("utf-8"))
                if pooling == "char":
                    pos = self._char_weights(ctx[a:b], start)
                else:
                    pos = {p: 1.0 for p in range(start, 1 + len(ctx[:b].encode("utf-8")))}
            else:   # codepoint
                ids = [self.char_ids.get(ch, UNK) for ch in ctx][: self.max_len - 2]
                pos = {1 + j: 1.0 for j in range(a, b)}
            seqs.append([CLS] + ids + [SEP])
            rows.append({p: v for p, v in pos.items() if p < len(ids) + 1})
        hs, mask = self._forward(seqs)
        w = torch.zeros(mask.shape)
        for i, pos in enumerate(rows):
            if not pos:
                raise ValueError(f"word span {spans[i]} lies outside the (truncated) input: {contexts[i][:80]}")
            for p, v in pos.items():
                w[i, p] = v
        return self._pool(hs, w / w.sum(1, keepdim=True))


class PixelEmbedder:
    def __init__(self, ckpt, device, patch_size=16, font_size=12, max_num_patches=512):
        import font_alias  # noqa: F401
        from font_download import FontConfig
        from mpixel.experiments.pretraining import PixelPretrainingExperiment
        from mpixel.renderer.fonts import FONTS_NOTO_SANS_EXTENDED
        from mpixel.renderer.processor import AdaptiveRenderingProcessor
        from mpixel.utils.preprocessing import get_attention_mask, get_transforms
        self.source = ckpt
        exp = PixelPretrainingExperiment(
            config_path=os.path.join(HERE, "configs", "pixel-base-sdpa.json"),
            compile_model=False, patch_size=patch_size,
            max_num_patches=max_num_patches, mask_ratio=0.25)
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        sd = {k.replace("._orig_mod.", "."): v for k, v in state["state_dict"].items()}
        missing, unexpected = exp.load_state_dict(sd, strict=False)
        if missing or unexpected:
            sys.exit(f"checkpoint does not match the model: missing {missing[:5]}, unexpected {unexpected[:5]}")
        self.vit = exp.model.vit.to(device).eval()
        self.device, self.patch, self.font_size, self.max_patches = device, patch_size, font_size, max_num_patches
        self.proc = AdaptiveRenderingProcessor(font=FontConfig(sources=FONTS_NOTO_SANS_EXTENDED))
        self.transforms = get_transforms(do_resize=False)
        self.get_attention_mask = get_attention_mask

    def render(self, text):
        """preprocess_text_for_pretraining without the span mask."""
        from PIL import Image
        res = self.proc(text=text, block_size=self.patch, font_size=self.font_size)
        img = self.transforms(Image.fromarray(res["pixel_values"]))
        c, h, w = img.shape
        text_w = min(w - self.patch, (self.max_patches - 1) * self.patch)
        pv = torch.ones((c, h, self.max_patches * self.patch))
        pv[:, :, :text_w] = img[:, :, :text_w]
        pv[:, :, text_w:text_w + self.patch] = img[:, :, w - self.patch:w]
        return pv, self.get_attention_mask(text_w // self.patch, seq_length=self.max_patches)

    def word_patches(self, text, span):
        """Patches of renderer units overlapping span; call after render()."""
        from mpixel.renderer.functional import _measure_unit_patches
        from mpixel.renderer.processor import _text_to_units
        units, _ = _text_to_units(text, "auto")
        counts = _measure_unit_patches(units, block_size=self.patch, font_size=self.font_size, pad=1)
        out, char_pos, patch_pos = [], 0, 0
        for unit, n in zip(units, counts):
            start = text.index(unit, char_pos)
            char_pos = start + len(unit)
            if start < span[1] and char_pos > span[0]:
                out.extend(range(patch_pos, patch_pos + n))
            patch_pos += n
        return out

    @torch.no_grad()
    def embed_spans(self, contexts, spans, pooling="mean"):
        rendered = [self.render(c) for c in contexts]
        pv = torch.stack([r[0] for r in rendered]).to(self.device)
        am = torch.stack([r[1] for r in rendered]).to(self.device)
        w = torch.zeros(am.shape, dtype=torch.float)
        for i, (c, sp) in enumerate(zip(contexts, spans)):
            n_text = int(am[i].sum()) - 1                     # text patches (SEP patch last)
            patches = [p for p in self.word_patches(c, sp) if p < n_text]
            if not patches:
                raise ValueError(f"word span {sp} lies outside the rendered input: {c[:80]}")
            w[i, patches] = 1.0 / len(patches)
        with torch.autocast(self.device.split(":")[0], dtype=torch.bfloat16, enabled=self.device.startswith("cuda")):
            hs = self.vit(pixel_values=pv, attention_mask=am, patch_mask=None, output_hidden_states=True).hidden_states
        w = w.to(self.device).unsqueeze(-1)
        return np.stack([(h[:, 1:, :].float() * w).sum(1).cpu().numpy() for h in hs])  # CLS dropped

    @torch.no_grad()
    def embed(self, texts, pooling="mean"):
        pvs, ams = zip(*(self.render(t) for t in texts))
        pv, am = torch.stack(pvs).to(self.device), torch.stack(ams).to(self.device)
        with torch.autocast(self.device.split(":")[0], dtype=torch.bfloat16, enabled=self.device.startswith("cuda")):
            hs = self.vit(pixel_values=pv, attention_mask=am, patch_mask=None, output_hidden_states=True).hidden_states
        m = am.unsqueeze(-1).float()
        return np.stack([((h[:, 1:, :].float() * m).sum(1) / m.sum(1)).cpu().numpy() for h in hs])  # CLS dropped, SEP kept


def cosine_distance(u, v):
    return 1.0 - (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1))


def load_triplets(level, family, romanize, limit=None):
    path = os.path.join(REPO, family, f"true_friends_{LEVELS[level]}.jsonl")
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    if level == "sentences":
        for t in rows:
            t["script_category"] = "cross_script" if script_of(t["X"]) != script_of(t["A"]) else "same_script"
    if limit:
        rows = rows[:: max(1, len(rows) // limit)][:limit]
    slots = CONTEXT_SLOTS.get(level)
    if slots:   # romanized piecewise so the span stays exact
        for t in rows:
            for i, (key, ctx_key, span_key, lang_key) in enumerate(slots):
                ctx, (a, b), lang = t[ctx_key], t[span_key], t[lang_key]
                if romanize and lang in CYRILLIC_LANGS:
                    pre, word, post = (transliterate(x, lang) for x in (ctx[:a], ctx[a:b], ctx[b:]))
                    ctx, a, b = pre + word + post, len(pre), len(pre) + len(word)
                t[f"_slot{i}"] = (ctx, (a, b))
                t[f"_word{i}"] = ctx[a:b]
        return rows
    if romanize:
        for t in rows:
            for key, lang_key in (("X", "X_lang"), ("A", "A_lang"), ("B", "B_lang")):
                lang = t.get(lang_key, t.get("X_lang"))
                if lang in CYRILLIC_LANGS:
                    t[key] = transliterate(t[key], lang)
    for t in rows:
        for i, key in enumerate(("X", "A", "B")):
            t[f"_slot{i}"] = (t[key], (0, len(t[key]))) if level == "words_bare" else t[key]
            t[f"_word{i}"] = t[key]
    return rows


def script_of(text):
    letters = [ch for ch in text if ch.isalpha()]
    cyr = sum("\u0400" <= ch <= "\u04ff" for ch in letters)
    return "cyr" if letters and cyr > len(letters) / 2 else "lat"


def embed_slots(embedder, slots, pooling):
    """slots: words (str) or (context, (start, end))."""
    if isinstance(slots[0], str):
        return embedder.embed(slots, pooling)
    contexts, spans = zip(*slots)
    return embedder.embed_spans(list(contexts), list(spans), pooling)


def probe(embedder, rows, batch_size, center="none", pooling="mean"):
    """center="script": subtract the per-layer mean of each script (two passes)."""
    means = None
    if center == "script":
        sums, counts = {}, {"cyr": 0, "lat": 0}
        for start in range(0, len(rows), batch_size):
            b = rows[start:start + batch_size]
            for k in range(3):
                texts = [t[f"_word{k}"] for t in b]
                e = embed_slots(embedder, [t[f"_slot{k}"] for t in b], pooling)
                for sc in ("cyr", "lat"):
                    sel = [i for i, tx in enumerate(texts) if script_of(tx) == sc]
                    if sel:
                        sums[sc] = sums.get(sc, 0) + e[:, sel].sum(1)
                        counts[sc] += len(sel)
        means = {sc: sums[sc] / counts[sc] for sc in sums}
    correct = []
    for start in range(0, len(rows), batch_size):
        b = rows[start:start + batch_size]
        vecs = []
        for k in range(3):
            texts = [t[f"_word{k}"] for t in b]
            e = embed_slots(embedder, [t[f"_slot{k}"] for t in b], pooling)
            if means is not None:
                e = e - np.stack([means[script_of(tx)] for tx in texts], axis=1)
            vecs.append(e)
        x, a, bb = vecs
        correct.append((cosine_distance(x, a) < cosine_distance(x, bb)).T)
    return np.concatenate(correct)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True, help="<RUN_ROOT>/<model>-<variant>-s<seed>")
    p.add_argument("--out", required=True)
    p.add_argument("--levels", default=",".join(DEFAULT_LEVELS),
                   help=f"comma-separated, of {', '.join(LEVELS)}")
    p.add_argument("--families", default=",".join(FAMILIES))
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--limit", type=int, default=None, help="probe only this many triplets per set (quick checks)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--steps", default="final", help='"final", "all", or e.g. 25000,50000')
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--center", choices=["none", "script"], default=None,
                   help="script: subtract the per-script (Cyrillic/Latin) mean vector per layer "
                        "(default: script for the byte model, none otherwise)")
    p.add_argument("--pooling", choices=["mean", "char"], default=None,
                   help="char (byte model only): mean per character first, then over characters "
                        "(default: char for the byte model, mean otherwise)")
    args = p.parse_args()

    run = os.path.basename(os.path.normpath(args.run_dir))
    kind, variant = run.split("-")[0], run.split("-")[1]
    center, pooling = DEFAULTS.get(kind, ("none", "mean"))
    args.center, args.pooling = args.center or center, args.pooling or pooling
    args.analysis = "-".join(x for x in (
        "center-script" if args.center == "script" else "", "charpool" if args.pooling == "char" else "") if x)
    if args.pooling == "char" and kind != "byte":
        print(f"{run}: --pooling char applies to the byte model only, skipping", flush=True)
        return
    available = list_checkpoints(args.run_dir, kind)
    if args.steps == "all":
        wanted = sorted(k for k in available if k != "final") + (["final"] if "final" in available else [])
    else:
        wanted = [k if k == "final" else int(k) for k in args.steps.split(",")]
    missing = [k for k in wanted if k not in available]
    if missing:
        print(f"{run}: not available: {missing} (have: {sorted(available, key=str)})", flush=True)
    for step in [k for k in wanted if k in available]:
        base = os.path.join(args.out, run, args.analysis) if args.analysis else os.path.join(args.out, run)
        out_dir = base if step == "final" else os.path.join(base, f"step-{step:07d}")
        todo = [(lv, fam) for lv in args.levels.split(",") for fam in args.families.split(",")
                if args.overwrite or not os.path.exists(os.path.join(out_dir, f"{lv}__{fam}.npz"))]
        if not todo:
            print(f"{run} [{step}]: already probed, skipping ({out_dir})", flush=True)
            continue
        args.todo = todo
        probe_checkpoint(args, run, kind, variant, step, available[step], out_dir)
    if missing:
        sys.exit(1)


def probe_checkpoint(args, run, kind, variant, step, source, out_dir):
    embedder = PixelEmbedder(source, args.device) if kind == "pixel" else TextEmbedder(source, kind, args.device)
    print(f"{run} [{step}]: {kind} model from {source}; variant {variant}"
          + (" -> transliterated test sets" if variant == "romanized" else ""), flush=True)
    os.makedirs(out_dir, exist_ok=True)
    summary_path = os.path.join(out_dir, "summary.json")
    summary = json.load(open(summary_path)) if os.path.exists(summary_path) else {
        "run": run, "model": kind, "variant": variant, "step": step, "source": source,
        "analysis": args.analysis or "default", "results": {}}
    for level, family in args.todo:
        t0 = time.time()
        rows = load_triplets(level, family, romanize=(variant == "romanized"), limit=args.limit)
        correct = probe(embedder, rows, args.batch_size, center=args.center, pooling=args.pooling)
        np.savez_compressed(os.path.join(out_dir, f"{level}__{family}.npz"), correct=correct,
                            pair=np.array([f"{t['X_lang']}-{t.get('original_A_lang', t['A_lang'])}" for t in rows]),
                            script_category=np.array([t.get("script_category", "") for t in rows]),
                            entity_type=np.array([t.get("entity_type", "") for t in rows]))
        acc = correct.mean(0)
        res = {"n": len(rows), "acc_per_layer": [round(float(v), 4) for v in acc],
               "last": round(float(acc[-1]), 4), "best": round(float(acc.max()), 4), "best_layer": int(acc.argmax())}
        for cat in sorted({t.get("script_category", "") for t in rows} - {""}):
            m = np.array([t.get("script_category") == cat for t in rows])
            res[f"last_{cat}"] = round(float(correct[m, -1].mean()), 4)
        summary["results"][f"{level}/{family}"] = res
        print(f"  {level:13s} {family:8s} n={len(rows):6,}  last layer {acc[-1]:.1%}  "
              f"best {acc.max():.1%} (layer {acc.argmax()})  [{time.time() - t0:.0f}s]", flush=True)
    # re-read: a concurrent job may have added test sets meanwhile
    if os.path.exists(summary_path):
        latest = json.load(open(summary_path))
        latest["results"].update(summary["results"])
        summary = latest
    tmp = f"{summary_path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(summary, f, indent=1)
    os.replace(tmp, summary_path)   # atomic
    print(f"wrote {out_dir}/")
    del embedder
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
