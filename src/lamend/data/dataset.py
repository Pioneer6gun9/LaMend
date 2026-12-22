"""Dataset pipeline for MOSI / MOSEI / SIMS supporting:
1. Bit-for-bit identical intra-modal random missingness evaluation protocol as LNLN / P-RMF / SemMSA.
2. Epoch-refreshed mixed training corruption (random intra-modal + contiguous local blocks + whole-modality).
3. Structured local missingness evaluation (contiguous head / middle / tail blocks & multi-fragment outages).
"""
import gc
import math
import pickle
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

UNK_ID = 100
_PICKLE_CACHE = {}


def load_pickle(path: str):
    if path not in _PICKLE_CACHE:
        with open(path, "rb") as f:
            _PICKLE_CACHE[path] = pickle.load(f)
    return _PICKLE_CACHE[path]


def compute_train_stats(data_dict: dict):
    """Compute robust per-channel mean/std strictly on valid train-split frames (winsorized at 0.5/99.5%)."""
    tr = data_dict["train"]
    out = {}
    for mode, len_key in (("vision", "vision_lengths"), ("audio", "audio_lengths")):
        arr = np.asarray(tr[mode], dtype=np.float32).copy()
        arr[~np.isfinite(arr)] = 0.0
        lengths = np.asarray(tr[len_key], dtype=np.int64)
        valid = np.arange(arr.shape[1])[None, :] < lengths[:, None]
        vals = arr[valid]
        lo = np.percentile(vals, 0.5, axis=0)
        hi = np.percentile(vals, 99.5, axis=0)
        clipped = np.clip(vals, lo, hi)
        mean = clipped.mean(axis=0).astype(np.float32)
        std = clipped.std(axis=0).astype(np.float32)
        std[std < 1e-6] = 1.0
        out[mode] = (torch.from_numpy(mean), torch.from_numpy(std))
    return out


class MMDataset(Dataset):
    def __init__(
        self,
        cfg: dict,
        split: str = "train",
        data: dict = None,
        missing_rate: float = None,
        seed: int = None,
        structured_spec: dict = None,
    ):
        self.cfg = cfg
        self.split = split
        self.seed = int(cfg["train"]["seed"] if seed is None else seed)
        self.eval_missing_rate = float(cfg["train"]["select_missing_rate"] if missing_rate is None else missing_rate)
        self.train_missing_shared = float(cfg["dataset"].get("train_missing_shared", 0.0))
        self.train_block_prob = float(cfg["dataset"].get("train_block_prob", 0.25))
        self.train_whole_mod_prob = float(cfg["dataset"].get("train_whole_mod_prob", 0.05))
        self.structured_spec = structured_spec

        data = load_pickle(cfg["dataset"]["data_path"]) if data is None else data
        d = data[split]

        self.text = d["text_bert"].astype(np.float32)
        self.vision = d["vision"].astype(np.float32)
        self.audio = d["audio"].astype(np.float32)
        self.audio[~np.isfinite(self.audio)] = 0.0
        self.vision[~np.isfinite(self.vision)] = 0.0
        self.labels = d["regression_labels"].astype(np.float32)
        self.ids = list(d["id"])
        self.audio_lengths = np.asarray(d["audio_lengths"], dtype=np.int64)
        self.vision_lengths = np.asarray(d["vision_lengths"], dtype=np.int64)

        self.valid_l = (self.text[:, 1, :] > 0.5)
        self.text_lengths = np.argmin(self.text[:, 1, :], axis=1)
        self.valid_a = (np.arange(self.audio.shape[1])[None, :] < self.audio_lengths[:, None])
        self.valid_v = (np.arange(self.vision.shape[1])[None, :] < self.vision_lengths[:, None])

        if self.split == "train":
            self.resample_train_masks(epoch=0)
        elif self.structured_spec is not None:
            self._apply_structured_missing(self.structured_spec)
        else:
            n = len(self.labels)
            rates = [self.eval_missing_rate * np.ones((n, 1), dtype=np.float32) for _ in range(3)]
            self._apply_eval_missing_exact(rates)

    def _apply_eval_missing_exact(self, rates):
        """Bit-for-bit identical evaluation mask generation to LNLN / P-RMF / SemMSA."""
        self.obs_l = self._exact_mask(rates[0], mode="text")
        self.obs_a = self._exact_mask(rates[1], mode="audio")
        self.obs_v = self._exact_mask(rates[2], mode="vision")

    def _exact_mask(self, rate: np.ndarray, mode: str) -> np.ndarray:
        if mode == "text":
            input_mask = np.asarray(self.text[:, 1, :], dtype=np.float32)
            lengths = np.argmin(input_mask, axis=1)
        elif mode == "audio":
            input_mask = self.valid_a.astype(np.float32)
            lengths = self.audio_lengths
        else:
            input_mask = self.valid_v.astype(np.float32)
            lengths = self.vision_lengths
        np.random.seed(self.seed)
        keep = ((np.random.uniform(size=input_mask.shape) > rate.repeat(input_mask.shape[1], 1)) * input_mask).astype(np.float32)
        if mode == "text":
            rows = np.arange(len(keep))
            keep[rows, 0] = 1.0
            keep[rows, lengths - 1] = 1.0
        return keep > 0.5

    def resample_train_masks(self, epoch: int = 0):
        """Epoch-refreshed training masks combining random intra-modal + contiguous local blocks."""
        rng = np.random.default_rng(self.seed + 1009 * (epoch + 1))
        py_rng = random.Random(self.seed + 1009 * (epoch + 1))
        n = len(self.labels)

        rates = [rng.uniform(0.0, 1.0, size=(n, 1)).astype(np.float32) for _ in range(3)]
        for i in range(3):
            complete_idx = py_rng.sample(range(n), n // 2)
            rates[i][complete_idx] = 0.0
        if self.train_missing_shared > 0:
            idx = py_rng.sample(range(n), int(n * self.train_missing_shared))
            shared = rng.uniform(0.0, 1.0, size=(len(idx), 1)).astype(np.float32)
            for i in range(3):
                rates[i][idx] = shared

        valids = [self.valid_l, self.valid_a, self.valid_v]
        keeps = []
        for m_idx, valid in enumerate(valids):
            keep = (rng.uniform(0.0, 1.0, size=valid.shape) > rates[m_idx]) & valid
            # Inject contiguous local block outages on a subset of corrupted samples
            if self.train_block_prob > 0:
                for row in range(n):
                    r_val = float(rates[m_idx][row, 0])
                    if r_val <= 1e-4 or rng.random() >= self.train_block_prob:
                        continue
                    if m_idx == 0:
                        pos = np.flatnonzero(valid[row])[1:-1]  # exclude [CLS], [SEP]
                    else:
                        pos = np.flatnonzero(valid[row])
                    if len(pos) <= 1:
                        continue
                    k = min(len(pos), max(1, int(math.floor(r_val * len(pos) + 0.5))))
                    start = int(rng.integers(0, len(pos) - k + 1))
                    keep[row] = valid[row].copy()
                    keep[row, pos[start : start + k]] = False
            if m_idx == 0:
                rows = np.arange(n)
                keep[rows, 0] = True
                keep[rows, self.text_lengths - 1] = True
            keeps.append(keep)

        # Small fraction of single whole-modality dropout (never dropping all 3)
        if self.train_whole_mod_prob > 0:
            for row in range(n):
                if rng.random() < self.train_whole_mod_prob:
                    drop_m = int(rng.integers(0, 3))
                    if drop_m == 0:
                        keeps[0][row] = False
                        keeps[0][row, 0] = True
                        keeps[0][row, self.text_lengths[row] - 1] = True
                    else:
                        keeps[drop_m][row] = False

        self.obs_l, self.obs_a, self.obs_v = keeps[0], keeps[1], keeps[2]

    def _apply_structured_missing(self, spec: dict):
        """Structured local missingness (contiguous head/middle/tail block or multi-fragment) for evaluation."""
        kind = spec.get("kind", "block")  # 'block' | 'fragments'
        rate = float(spec.get("rate", 0.5))
        position = spec.get("position", "middle")  # 'head' | 'middle' | 'tail'
        modalities = set(spec.get("modalities", ["l", "a", "v"]))
        fragments = int(spec.get("fragments", 2))
        rng = np.random.default_rng(self.seed + 2026)

        n = len(self.labels)
        self.obs_l = self.valid_l.copy()
        self.obs_a = self.valid_a.copy()
        self.obs_v = self.valid_v.copy()

        mod_map = [("l", self.valid_l, self.obs_l), ("a", self.valid_a, self.obs_a), ("v", self.valid_v, self.obs_v)]
        for m_name, valid, obs in mod_map:
            if m_name not in modalities or rate <= 0.0:
                continue
            for i in range(n):
                pos = np.flatnonzero(valid[i])[1:-1] if m_name == "l" else np.flatnonzero(valid[i])
                L = len(pos)
                if L <= 1:
                    continue
                k = min(L - 1, max(1, int(math.floor(rate * L + 0.5))))
                if kind == "block":
                    start = {"head": 0, "middle": (L - k) // 2, "tail": L - k}[position]
                    obs[i, pos[start : start + k]] = False
                elif kind == "fragments":
                    frag_len = max(1, k // fragments)
                    stride = max(frag_len, L // fragments)
                    hidden = 0
                    for f_idx in range(fragments):
                        rem = k - hidden
                        if rem <= 0:
                            break
                        cur = min(rem, frag_len if f_idx < fragments - 1 else rem)
                        base = min(L - cur, f_idx * stride + int(rng.integers(0, max(1, stride - cur + 1))))
                        obs[i, pos[base : base + cur]] = False
                        hidden += cur

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index: int):
        ids = self.text[index, 0, :]
        im = self.text[index, 1, :]
        seg = self.text[index, 2, :]
        keep_l = self.obs_l[index].astype(np.float32)
        im_f = self.valid_l[index].astype(np.float32)

        masked_ids = keep_l * ids + UNK_ID * (im_f - keep_l)
        text_m = np.stack((masked_ids, im, seg), axis=0).astype(np.float32)
        audio_m = (self.audio[index] * self.obs_a[index][:, None].astype(np.float32)).astype(np.float32)
        vision_m = (self.vision[index] * self.obs_v[index][:, None].astype(np.float32)).astype(np.float32)

        item = {
            "text_m": torch.from_numpy(text_m),
            "audio_m": torch.from_numpy(audio_m),
            "vision_m": torch.from_numpy(vision_m),
            "valid_l": torch.from_numpy(self.valid_l[index]),
            "valid_a": torch.from_numpy(self.valid_a[index]),
            "valid_v": torch.from_numpy(self.valid_v[index]),
            "obs_l": torch.from_numpy(self.obs_l[index]),
            "obs_a": torch.from_numpy(self.obs_a[index]),
            "obs_v": torch.from_numpy(self.obs_v[index]),
            "label": torch.from_numpy(np.asarray(self.labels[index], dtype=np.float32).reshape(-1)),
        }
        if self.split == "train":
            item["text_c"] = torch.from_numpy(self.text[index])
            item["audio_c"] = torch.from_numpy(self.audio[index])
            item["vision_c"] = torch.from_numpy(self.vision[index])
        return item


def build_train_loaders(cfg: dict):
    path = cfg["dataset"]["data_path"]
    data = load_pickle(path)
    stats = compute_train_stats(data) if cfg["model"]["feature_extractor"].get("normalize_nonverbal", True) else None
    splits = {s: MMDataset(cfg, s, data=data) for s in ("train", "valid", "test")}
    _PICKLE_CACHE.pop(path, None)
    del data
    gc.collect()
    t = cfg["train"]
    loaders = {
        s: DataLoader(
            ds,
            batch_size=t["batch_size"],
            num_workers=t["num_workers"],
            shuffle=(s == "train"),
            pin_memory=True,
            drop_last=False,
        )
        for s, ds in splits.items()
    }
    return loaders, stats


def build_eval_loader(cfg: dict, missing_rate: float, seed: int, data: dict = None, split: str = "test"):
    ds = MMDataset(cfg, split, data=data, missing_rate=missing_rate, seed=seed)
    return DataLoader(
        ds, batch_size=cfg["train"]["batch_size"], num_workers=cfg["train"]["num_workers"], shuffle=False, pin_memory=True
    )


def build_structured_eval_loader(cfg: dict, structured_spec: dict, seed: int, data: dict = None, split: str = "test"):
    ds = MMDataset(cfg, split, data=data, seed=seed, structured_spec=structured_spec)
    return DataLoader(
        ds, batch_size=cfg["train"]["batch_size"], num_workers=cfg["train"]["num_workers"], shuffle=False, pin_memory=True
    )
