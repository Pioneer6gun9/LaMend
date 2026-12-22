"""Evaluate LaMend on CMU-MOSEI under inter-modal (whole-modality) missingness:
7 non-empty modality subsets: {l}, {a}, {v}, {l,a}, {l,v}, {a,v}, {l,a,v}.
Saves results to results/mosei_intermodal_results.json.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lamend.data.dataset import MMDataset, load_pickle
from lamend.models import build_model
from lamend.utils import get_metric_fn, load_checkpoint, load_config

SUBSETS = [
    ("{l}", {"l"}),
    ("{a}", {"a"}),
    ("{v}", {"v"}),
    ("{l,a}", {"l", "a"}),
    ("{l,v}", {"l", "v"}),
    ("{a,v}", {"a", "v"}),
    ("{l,a,v}", {"l", "a", "v"}),
]


def build_intermodal_loader(cfg: dict, keep_mods: set, data: dict, batch_size: int = 64):
    ds = MMDataset(cfg, "test", data=data, missing_rate=0.0, seed=1111)
    n = len(ds.labels)
    if "l" in keep_mods:
        ds.obs_l = ds.valid_l.copy()
    else:
        ds.obs_l = np.zeros_like(ds.valid_l, dtype=bool)
        rows = np.arange(n)
        ds.obs_l[rows, 0] = True
        ds.obs_l[rows, ds.text_lengths - 1] = True
    ds.obs_a = ds.valid_a.copy() if "a" in keep_mods else np.zeros_like(ds.valid_a, dtype=bool)
    ds.obs_v = ds.valid_v.copy() if "v" in keep_mods else np.zeros_like(ds.valid_v, dtype=bool)
    return DataLoader(ds, batch_size=batch_size, num_workers=4, shuffle=False, pin_memory=True)


@torch.no_grad()
def eval_subset(model, loader, metric_fn, device):
    model.eval()
    preds, labels, mod_g, sem_g = [], [], [], []
    for batch in loader:
        out = model(
            batch["vision_m"].to(device, non_blocking=True),
            batch["audio_m"].to(device, non_blocking=True),
            batch["text_m"].to(device, non_blocking=True),
            valid_v=batch["valid_v"].to(device, non_blocking=True),
            valid_a=batch["valid_a"].to(device, non_blocking=True),
            valid_l=batch["valid_l"].to(device, non_blocking=True),
        )
        preds.append(out["sentiment_preds"].float().cpu())
        labels.append(batch["label"])
        mod_g.append(out["mod_gates"].float().cpu())
        sem_g.append(out["sem_gate"].float().cpu())
    res = metric_fn(torch.cat(preds), torch.cat(labels))
    mg = torch.cat(mod_g, dim=0).mean(dim=0).tolist()
    sg = float(torch.cat(sem_g, dim=0).mean().item())
    res["_gates"] = {"g_l": round(mg[0], 4), "g_v": round(mg[1], 4), "g_a": round(mg[2], 4), "gamma_sem": round(sg, 4)}
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/mosei/main.yaml")
    p.add_argument("--ckpt", default="checkpoints/mosei/main/best_Non0_acc_2_1111.pth")
    p.add_argument("--out", default="results/mosei_intermodal_results.json")
    args = p.parse_args()

    os.chdir(ROOT)
    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_pickle(cfg["dataset"]["data_path"])
    metric_fn = get_metric_fn("mosei")

    model = build_model(cfg).to(device)
    load_checkpoint(model, args.ckpt, device)

    results = {}
    for name, keep_mods in SUBSETS:
        loader = build_intermodal_loader(cfg, keep_mods, data, batch_size=cfg["train"]["batch_size"])
        res = eval_subset(model, loader, metric_fn, device)
        results[name] = res
        print(
            f"{name:8s} | Non0 F1={res['Non0_F1_score']*100:5.2f} Non0 Acc2={res['Non0_acc_2']*100:5.2f} | "
            f"Has0 F1={res['Has0_F1_score']*100:5.2f} | MAE={res['MAE']:.3f} Corr={res['Corr']:.3f} | "
            f"gates={res['_gates']}",
            flush=True,
        )

    avg_non0_f1 = float(np.mean([results[n]["Non0_F1_score"] for n, _ in SUBSETS]))
    avg_has0_f1 = float(np.mean([results[n]["Has0_F1_score"] for n, _ in SUBSETS]))
    avg_mae = float(np.mean([results[n]["MAE"] for n, _ in SUBSETS]))
    avg_corr = float(np.mean([results[n]["Corr"] for n, _ in SUBSETS]))
    summary = {
        "checkpoint": args.ckpt,
        "subsets": results,
        "avg": {
            "Non0_F1_score": round(avg_non0_f1, 4),
            "Has0_F1_score": round(avg_has0_f1, 4),
            "MAE": round(avg_mae, 4),
            "Corr": round(avg_corr, 4),
        },
    }
    print(f"\nAvg Non0 F1: {avg_non0_f1*100:.2f} | Avg Has0 F1: {avg_has0_f1*100:.2f} | Avg MAE: {avg_mae:.3f} | Avg Corr: {avg_corr:.3f}", flush=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
