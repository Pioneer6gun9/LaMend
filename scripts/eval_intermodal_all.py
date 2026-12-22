"""Evaluate inter-modal (whole-modality) missingness on CH-SIMS (LaMend vs. local SemMSA)
and CMU-MOSI (LaMend), across all 7 non-empty modality subsets:
{l}, {a}, {v}, {l,a}, {l,v}, {a,v}, {l,a,v}.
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
sys.path.insert(0, "/root/autodl-tmp/SemMSA/src")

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
def eval_lamend(cfg_path: str, ckpt_path: str, dataset: str, device):
    cfg = load_config(cfg_path)
    data = load_pickle(cfg["dataset"]["data_path"])
    metric_fn = get_metric_fn(dataset)
    model = build_model(cfg).to(device)
    load_checkpoint(model, ckpt_path, device)
    model.eval()

    f1_key = "F1_score" if dataset == "sims" else "Non0_F1_score"
    acc_key = "Mult_acc_2" if dataset == "sims" else "Non0_acc_2"
    out = {}
    for name, keep_mods in SUBSETS:
        loader = build_intermodal_loader(cfg, keep_mods, data, batch_size=cfg["train"]["batch_size"])
        preds, labels, mod_g, sem_g = [], [], [], []
        for batch in loader:
            p = model(
                batch["vision_m"].to(device, non_blocking=True),
                batch["audio_m"].to(device, non_blocking=True),
                batch["text_m"].to(device, non_blocking=True),
                valid_v=batch["valid_v"].to(device, non_blocking=True),
                valid_a=batch["valid_a"].to(device, non_blocking=True),
                valid_l=batch["valid_l"].to(device, non_blocking=True),
            )
            preds.append(p["sentiment_preds"].float().cpu())
            labels.append(batch["label"])
            mod_g.append(p["mod_gates"].float().cpu())
            sem_g.append(p["sem_gate"].float().cpu())
        res = metric_fn(torch.cat(preds), torch.cat(labels))
        mg = torch.cat(mod_g, dim=0).mean(dim=0).tolist()
        res["_gates"] = {
            "g_l": round(mg[0], 4),
            "g_v": round(mg[1], 4),
            "g_a": round(mg[2], 4),
            "gamma_sem": round(float(torch.cat(sem_g).mean().item()), 4),
        }
        out[name] = res
        print(
            f"[LaMend {dataset}] {name:8s} | F1={res[f1_key]*100:5.2f} Acc2={res[acc_key]*100:5.2f} "
            f"| MAE={res['MAE']:.3f} Corr={res['Corr']:.3f} | gates={res['_gates']}",
            flush=True,
        )
    del model
    torch.cuda.empty_cache()
    avg_f1 = float(np.mean([out[n][f1_key] for n, _ in SUBSETS]))
    avg_acc = float(np.mean([out[n][acc_key] for n, _ in SUBSETS]))
    print(f"[LaMend {dataset}] Avg F1={avg_f1*100:.2f} | Avg Acc2={avg_acc*100:.2f}\n", flush=True)
    return {"checkpoint": ckpt_path, "subsets": out, "avg": {f1_key: round(avg_f1, 4), acc_key: round(avg_acc, 4)}}


@torch.no_grad()
def eval_semmsa_sims(device, semmsa_root="/root/autodl-tmp/SemMSA"):
    from semmsa.models import build_model as build_sem_model
    from semmsa.utils.common import load_checkpoint as load_sem_ckpt
    from semmsa.utils.common import load_config as load_sem_cfg

    old_cwd = os.getcwd()
    os.chdir(semmsa_root)
    try:
        cfg = load_sem_cfg("configs/sims/main.yaml")
        data = load_pickle("data/sims_unaligned_39.pkl")
        metric_fn = get_metric_fn("sims")
        model = build_sem_model(cfg).to(device)
        load_sem_ckpt(model, "checkpoints/sims/main/best_Mult_acc_2_1111.pth", device)
        model.eval()
        out = {}
        for name, keep_mods in SUBSETS:
            loader = build_intermodal_loader(cfg, keep_mods, data, batch_size=cfg["train"]["batch_size"])
            preds, labels = [], []
            for batch in loader:
                p = model(
                    batch["vision_m"].to(device, non_blocking=True),
                    batch["audio_m"].to(device, non_blocking=True),
                    batch["text_m"].to(device, non_blocking=True),
                )
                preds.append(p["sentiment_preds"].float().cpu())
                labels.append(batch["label"])
            res = metric_fn(torch.cat(preds), torch.cat(labels))
            out[name] = res
            print(
                f"[SemMSA sims] {name:8s} | F1={res['F1_score']*100:5.2f} Acc2={res['Mult_acc_2']*100:5.2f} "
                f"| MAE={res['MAE']:.3f} Corr={res['Corr']:.3f}",
                flush=True,
            )
        del model
        torch.cuda.empty_cache()
        avg_f1 = float(np.mean([out[n]["F1_score"] for n, _ in SUBSETS]))
        avg_acc = float(np.mean([out[n]["Mult_acc_2"] for n, _ in SUBSETS]))
        print(f"[SemMSA sims] Avg F1={avg_f1*100:.2f} | Avg Acc2={avg_acc*100:.2f}\n", flush=True)
        return {"subsets": out, "avg": {"F1_score": round(avg_f1, 4), "Mult_acc_2": round(avg_acc, 4)}}
    finally:
        os.chdir(old_cwd)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mosi_cfg", default="configs/mosi/main.yaml")
    p.add_argument("--mosi_ckpt", default="checkpoints/mosi/main/best_Non0_acc_2_1111.pth")
    args = p.parse_args()

    os.chdir(ROOT)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sims_lamend = eval_lamend("configs/sims/f1.yaml", "checkpoints/sims/f1/best_Mult_acc_2_1111.pth", "sims", device)
    sims_semmsa = eval_semmsa_sims(device)
    with open("results/sims_intermodal_results.json", "w") as f:
        json.dump({"lamend": sims_lamend, "semmsa": sims_semmsa}, f, indent=2)

    mosi_lamend = eval_lamend(args.mosi_cfg, args.mosi_ckpt, "mosi", device)
    with open("results/mosi_intermodal_results.json", "w") as f:
        json.dump(mosi_lamend, f, indent=2)


if __name__ == "__main__":
    main()
