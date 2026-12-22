import os
import random

import numpy as np
import torch
import yaml

HIGHER_BETTER = ["Has0_acc_2", "Non0_acc_2", "Mult_acc_2", "Mult_acc_3", "Mult_acc_5", "Mult_acc_7", "Corr"]
LOWER_BETTER = ["MAE"]
SAVE_CKPT_KEYS = {"Has0_acc_2", "Non0_acc_2", "Mult_acc_2", "Mult_acc_3", "Mult_acc_5", "Mult_acc_7", "MAE"}
PAIRED_F1 = {"Has0_acc_2": "Has0_F1_score", "Non0_acc_2": "Non0_F1_score", "Mult_acc_2": "F1_score"}


def setup_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def load_config(path: str, overrides=()):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for kv in overrides:
        key, value = kv.split("=", 1)
        d = cfg
        parts = key.split(".")
        for k in parts[:-1]:
            d = d.setdefault(k, {})
        d[parts[-1]] = _parse_value(value)
    return cfg


def _parse_value(value: str):
    v = yaml.safe_load(value)
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            pass
    return v


def trainable_state_dict(model):
    """Save trainable weights + normalizer/EMA buffers while excluding frozen LLM (and frozen BERT)."""
    bert_frozen = not getattr(model.bertmodel, "use_finetune", True)
    out = {}
    for k, v in model.state_dict().items():
        if k.startswith("reasoner.llm."):
            continue
        if bert_frozen and k.startswith("bertmodel."):
            continue
        out[k] = v.detach().cpu()
    return out


def save_checkpoint(path: str, epoch: int, model):
    tmp_path = path + ".tmp"
    torch.save({"epoch": epoch, "state_dict": trainable_state_dict(model)}, tmp_path)
    os.replace(tmp_path, path)


def load_checkpoint(model, path: str, device="cpu"):
    states = torch.load(path, map_location=device, weights_only=True)
    missing, unexpected = model.load_state_dict(states["state_dict"], strict=False)
    bert_frozen = not getattr(model.bertmodel, "use_finetune", True)
    missing = [
        m
        for m in missing
        if not m.startswith("reasoner.llm.")
        and not (bert_frozen and m.startswith("bertmodel."))
        and not m.startswith("target_enc_")
        and not m.endswith("position_ids")
    ]
    if missing or unexpected:
        raise RuntimeError(f"checkpoint mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    return states


def update_best(results: dict, best: dict, epoch: int, model, ckpt_dir: str, seed: int, prefix: str = "best", save: bool = True):
    improved = []
    if not best:
        best.update(results)
        best["_epoch"] = {k: epoch for k in results}
        improved = [k for k in results if k in HIGHER_BETTER + LOWER_BETTER]
    else:
        for key, value in results.items():
            prev = best[key]
            if value != value:
                continue
            stale = prev != prev
            if (key in HIGHER_BETTER and (stale or value > prev)) or (key in LOWER_BETTER and (stale or value < prev)):
                best[key] = value
                best["_epoch"][key] = epoch
                if key in PAIRED_F1:
                    best[PAIRED_F1[key]] = results[PAIRED_F1[key]]
                improved.append(key)
    if save:
        for key in improved:
            if key in SAVE_CKPT_KEYS:
                save_checkpoint(os.path.join(ckpt_dir, f"{prefix}_{key}_{seed}.pth"), epoch, model)
    return best


def count_parameters(model, trainable_only: bool = True) -> int:
    return sum(p.numel() for p in model.parameters() if (p.requires_grad or not trainable_only))
