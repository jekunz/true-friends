"""MLM pretraining of the subword and character ModernBERT models with PIXEL's optimizer settings.

Usage: python pretraining/text_pretraining.py fit --config pretraining/configs/subword.yaml
"""
from __future__ import annotations

import glob
import json
import math
import os
import random
import shutil
from pathlib import Path
from typing import List, Optional

import lightning as L
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.cli import LightningCLI
from torch.utils.data import DataLoader, IterableDataset, get_worker_info
from transformers import ModernBertConfig, ModernBertForMaskedLM, get_cosine_with_min_lr_schedule_with_warmup
from transformers.trainer_pt_utils import get_parameter_names

PAD, UNK, CLS, SEP, MASK, N_SPECIAL = 0, 1, 2, 3, 4, 5


def input_units(tokenizer_dir: str) -> str:
    """"bytes", "codepoints" or "tokens" (subword)."""
    for units in ("bytes", "codepoints"):
        if (Path(tokenizer_dir) / f"{units[:-1]}_tokenizer.json").exists():
            return units
    return "tokens"


def vocab_size_of(tokenizer_dir: str) -> int:
    units = input_units(tokenizer_dir)
    if units != "tokens":
        return json.loads((Path(tokenizer_dir) / f"{units[:-1]}_tokenizer.json").read_text())["vocab_size"]
    from transformers import AutoTokenizer
    return len(AutoTokenizer.from_pretrained(tokenizer_dir))


def interleave_by_lang(files: List[str], seed: int = 42) -> List[str]:
    """Round-robin shards across languages, as in mpixel."""
    import re
    rng = random.Random(seed)
    groups = {}
    for f in files:
        groups.setdefault(re.sub(r"\d+", "#", os.path.basename(f)), []).append(f)
    for g in groups.values():
        rng.shuffle(g)
    group_lists = list(groups.values())
    rng.shuffle(group_lists)
    result, iters = [], [iter(g) for g in group_lists]
    while iters:
        remaining = []
        for it in iters:
            val = next(it, None)
            if val is not None:
                result.append(val)
                remaining.append(it)
        iters = remaining
    return result


class PretokenizedIterableDataset(IterableDataset):
    def __init__(self, files, rank, world_size, shuffle_buffer_size, seed, max_length):
        self.files, self.rank, self.world_size = files, rank, world_size
        self.shuffle_buffer_size, self.seed, self.max_length = shuffle_buffer_size, seed, max_length

    def _my_files(self, epoch):
        info = get_worker_info()
        n_workers, worker = (info.num_workers, info.id) if info else (1, 0)
        files = interleave_by_lang(self.files, seed=self.seed + epoch)
        stride = self.world_size * n_workers
        slot = self.rank * n_workers + worker
        mine = files[slot::stride]
        # fewer shards than slots: share one, else an idle worker hangs
        return mine or [files[slot % len(files)]]

    def __iter__(self):
        info = get_worker_info()
        rng = random.Random(self.seed + 1000 * self.rank + (info.id if info else 0))
        buffer, epoch = [], 0
        while True:
            for path in self._my_files(epoch):
                data = np.load(path)
                ids, offsets = data["ids"], data["offsets"]
                raw_bytes = ids.dtype == np.uint8
                for i in rng.sample(range(len(offsets) - 1), len(offsets) - 1):
                    seq = ids[offsets[i]:offsets[i + 1]]
                    if raw_bytes:
                        seq = np.concatenate([[CLS], seq[: self.max_length - 2].astype(np.int64) + N_SPECIAL, [SEP]])
                    else:
                        seq = seq[: self.max_length].astype(np.int64)
                    if len(buffer) < self.shuffle_buffer_size:
                        buffer.append(seq)
                        continue
                    j = rng.randrange(len(buffer))
                    yield buffer[j]
                    buffer[j] = seq
            epoch += 1


class MLMCollator:
    def __init__(self, vocab_size, masking="token", mask_ratio=0.25, random_token_prob=0.1, keep_prob=0.1,
                 span_max_length=6, span_cum_weights=(0.2, 0.4, 0.6, 0.8, 0.9, 1.0), chars_per_patch=2, seed=0,
                 pad_to_multiple_of=1, units="bytes"):
        assert masking in ("token", "char_span")
        assert masking == "token" or units in ("bytes", "codepoints"), "char_span masking needs bytes / code points"
        self.units = units
        self.vocab_size, self.masking, self.mask_ratio = vocab_size, masking, mask_ratio
        self.random_token_prob, self.keep_prob = random_token_prob, keep_prob
        self.span_lengths = np.arange(1, span_max_length + 1)
        w = np.diff(np.concatenate([[0.0], span_cum_weights]))
        self.span_probs = w / w.sum()
        self.chars_per_patch = chars_per_patch
        self.pad_to_multiple_of = pad_to_multiple_of
        self.rng = np.random.default_rng(seed)

    def _token_mask(self, seq):
        candidates = np.where(seq >= N_SPECIAL)[0]
        n = max(1, round(len(candidates) * self.mask_ratio))
        return self.rng.choice(candidates, size=min(n, len(candidates)), replace=False)

    def _char_span_mask(self, seq):
        if self.units == "codepoints":   # [UNK] = a rare character
            char_starts = np.where((seq >= N_SPECIAL) | (seq == UNK))[0]
            char_ends = char_starts + 1
        else:
            b = seq - N_SPECIAL
            is_byte = seq >= N_SPECIAL
            char_starts = np.where(is_byte & ((b & 0xC0) != 0x80))[0]   # not a UTF-8 continuation byte
            if len(char_starts) == 0:
                return np.array([], dtype=np.int64)
            char_ends = np.append(char_starts[1:], np.where(is_byte)[0][-1] + 1)
        if len(char_starts) == 0:
            return np.array([], dtype=np.int64)
        n_chars, target = len(char_starts), math.ceil(len(char_starts) * self.mask_ratio)
        masked = np.zeros(n_chars, dtype=bool)
        for _ in range(10 * n_chars):
            if masked.sum() >= target:
                break
            k = self.rng.choice(self.span_lengths, p=self.span_probs) * self.chars_per_patch
            start = self.rng.integers(0, max(1, n_chars - k + 1))
            masked[start:start + k] = True
        return np.concatenate([np.arange(s, e) for s, e in zip(char_starts[masked], char_ends[masked])])

    def __call__(self, seqs):
        max_len = max(len(s) for s in seqs)
        # length buckets: few distinct shapes for torch.compile
        max_len = math.ceil(max_len / self.pad_to_multiple_of) * self.pad_to_multiple_of
        input_ids = torch.full((len(seqs), max_len), PAD, dtype=torch.long)
        labels = torch.full((len(seqs), max_len), -100, dtype=torch.long)
        attention_mask = torch.zeros((len(seqs), max_len), dtype=torch.long)
        for i, seq in enumerate(seqs):
            pos = self._token_mask(seq) if self.masking == "token" else self._char_span_mask(seq)
            seq = torch.from_numpy(seq)
            input_ids[i, :len(seq)] = seq
            attention_mask[i, :len(seq)] = 1
            if len(pos) == 0:
                continue
            pos = torch.from_numpy(np.asarray(pos, dtype=np.int64))
            labels[i, pos] = seq[pos]
            r = torch.from_numpy(self.rng.random(len(pos)))
            to_mask = pos[r >= self.random_token_prob + self.keep_prob]
            to_random = pos[r < self.random_token_prob]
            input_ids[i, to_mask] = MASK
            input_ids[i, to_random] = torch.from_numpy(
                self.rng.integers(N_SPECIAL, self.vocab_size, size=len(to_random))).long()
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


class PretokenizedDataModule(L.LightningDataModule):
    def __init__(
        self,
        data_dir: str,
        batch_size: int = 32,
        num_workers: int = 8,
        max_length: int = 512,
        masking: str = "token",
        mask_ratio: float = 0.25,
        random_token_prob: float = 0.1,
        keep_prob: float = 0.1,
        span_mask_max_length: int = 6,
        span_mask_cum_weights: List[float] = [0.2, 0.4, 0.6, 0.8, 0.9, 1.0],
        shuffle_buffer_size: int = 100_000,
        seed: int = 42,
        languages: Optional[str] = None,
        pad_to_multiple_of: int = 64,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.tokenizer_dir = os.path.join(data_dir, "tokenizer")
        self.vocab_size = vocab_size_of(self.tokenizer_dir)

    def setup(self, stage=None):
        h = self.hparams
        langs = h.languages.split(",") if h.languages else sorted(
            d for d in os.listdir(h.data_dir) if os.path.isdir(os.path.join(h.data_dir, d)) and d != "tokenizer")
        files = sorted(f for lang in langs for f in glob.glob(os.path.join(h.data_dir, lang, "*-train-*.npz")))
        if not files:
            raise FileNotFoundError(f"no *-train-*.npz shards for {langs} in {h.data_dir}")
        rank, world = (self.trainer.global_rank, self.trainer.world_size) if self.trainer else (0, 1)
        self.train_dataset = PretokenizedIterableDataset(files, rank, world, h.shuffle_buffer_size,
                                                         h.seed, h.max_length)
        self.collator = MLMCollator(self.vocab_size, h.masking, h.mask_ratio, h.random_token_prob, h.keep_prob,
                                    h.span_mask_max_length, h.span_mask_cum_weights, seed=h.seed + rank,
                                    pad_to_multiple_of=h.pad_to_multiple_of, units=input_units(self.tokenizer_dir))

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.hparams.batch_size,
                          num_workers=self.hparams.num_workers, collate_fn=self.collator, pin_memory=True,
                          persistent_workers=self.hparams.num_workers > 0)


class TextMLMExperiment(L.LightningModule):
    def __init__(
        self,
        config_path: str,
        tokenizer_dir: Optional[str] = None,   # linked from data.data_dir
        max_position_embeddings: int = 4096,
        dropout: Optional[float] = None,
        compile_model: bool = True,
        attn_implementation: str = "sdpa",
        learning_rate: float = 1.5e-4,
        min_lr: float = 1e-5,
        warmup_steps: int = 10_000,
        weight_decay: float = 0.05,
        adam_beta1: float = 0.9,
        adam_beta2: float = 0.999,
        adam_epsilon: float = 1e-8,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        cfg = {k: v for k, v in json.loads(Path(config_path).read_text()).items()
               if not k.startswith("_") and k not in ("model_type", "architectures")}
        cfg["vocab_size"] = vocab_size_of(tokenizer_dir)
        cfg["max_position_embeddings"] = max_position_embeddings
        if dropout is not None:
            cfg.update(embedding_dropout=dropout, attention_dropout=dropout, mlp_dropout=dropout)
        cfg["reference_compile"] = False   # compiled below instead
        self.model_config = ModernBertConfig(**cfg)
        self.model_config._attn_implementation = attn_implementation
        self.model = ModernBertForMaskedLM(self.model_config)
        if compile_model:
            # dynamic shapes fail for ModernBERT
            import torch._dynamo
            for limit in ("recompile_limit", "cache_size_limit"):
                if hasattr(torch._dynamo.config, limit):
                    setattr(torch._dynamo.config, limit, max(getattr(torch._dynamo.config, limit), 64))
            self.model = torch.compile(self.model, dynamic=False)

    def _raw_model(self):
        return getattr(self.model, "_orig_mod", self.model)

    def configure_optimizers(self):
        forbidden = [r"bias", r"layernorm", r"rmsnorm", r"(?:^|\.)norm(?:$|\.)", r"_norm(?:$|\.)"]
        decay = set(get_parameter_names(self._raw_model(), [nn.LayerNorm], forbidden))
        params = list(self._raw_model().named_parameters())
        groups = [
            {"params": [p for n, p in params if n in decay and p.requires_grad], "weight_decay": self.hparams.weight_decay},
            {"params": [p for n, p in params if n not in decay and p.requires_grad], "weight_decay": 0.0},
        ]
        optimizer = optim.AdamW(groups, lr=self.hparams.learning_rate, eps=self.hparams.adam_epsilon,
                                betas=(self.hparams.adam_beta1, self.hparams.adam_beta2), foreach=True)
        scheduler = get_cosine_with_min_lr_schedule_with_warmup(
            optimizer, num_warmup_steps=self.hparams.warmup_steps,
            num_training_steps=self.trainer.estimated_stepping_batches, num_cycles=0.5, min_lr=self.hparams.min_lr)
        return [optimizer], [{"scheduler": scheduler, "interval": "step", "frequency": 1}]

    def training_step(self, batch, batch_idx):
        out = self.model(**batch)
        self.log("trn_loss", out.loss, on_step=True, prog_bar=True, sync_dist=True)
        with torch.no_grad():
            m = batch["labels"] != -100
            logits = out.logits
            pred = logits.argmax(-1)
            # sparse_prediction: logits only for masked positions
            acc = (pred == batch["labels"][m]).float().mean() if logits.dim() == 2 else (pred[m] == batch["labels"][m]).float().mean()
        self.log("trn_masked_acc", acc, on_step=True, prog_bar=True, sync_dist=True)
        return out.loss

    def on_before_optimizer_step(self, optimizer):
        norm = torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=float("inf"))
        self.log("grad_norm", norm, on_step=True, sync_dist=True)

    def _export_dir(self):
        # not trainer.log_dir: it broadcasts, deadlocking rank-0-only export
        log_dir = self.logger.log_dir if self.logger is not None else self.trainer.default_root_dir
        return Path(log_dir) / "hf"

    def export_hf(self, tag):
        if self.trainer.global_rank != 0:
            return
        out = self._export_dir() / tag
        self._raw_model().save_pretrained(out)
        shutil.copytree(self.hparams.tokenizer_dir, out / "tokenizer", dirs_exist_ok=True)

    def on_save_checkpoint(self, checkpoint):
        checkpoint["model_config"] = self.model_config.to_dict()
        self.export_hf(f"step-{self.global_step:07d}")

    def on_train_end(self):
        self.export_hf("final")


class TextPretrainingCLI(LightningCLI):
    def add_arguments_to_parser(self, parser):
        parser.add_lightning_class_args(ModelCheckpoint, "model_checkpoint")
        parser.add_lightning_class_args(LearningRateMonitor, "lr_monitor")
        parser.set_defaults({
            "model_checkpoint.save_top_k": -1,
            "model_checkpoint.save_last": True,
            "model_checkpoint.every_n_train_steps": 10_000,
            "lr_monitor.logging_interval": "step",
        })
        parser.link_arguments("data.data_dir", "model.tokenizer_dir",
                              compute_fn=lambda d: os.path.join(d, "tokenizer"), apply_on="parse")
        parser.link_arguments("data.max_length", "model.max_position_embeddings",
                              compute_fn=lambda n: max(512, 2 ** math.ceil(math.log2(n))), apply_on="parse")


if __name__ == "__main__":
    TextPretrainingCLI(
        model_class=TextMLMExperiment,
        datamodule_class=PretokenizedDataModule,
        trainer_defaults={
            "accelerator": "auto",
            "devices": "auto",
            "precision": "bf16-mixed",
            "max_steps": 100_000,
            "log_every_n_steps": 100,
            "gradient_clip_val": 1.0,
            "logger": {"class_path": "lightning.pytorch.loggers.TensorBoardLogger", "init_args": {"save_dir": "."}},
        },
    )
