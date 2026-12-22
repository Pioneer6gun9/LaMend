"""Head-to-head comparison of LaMend against SemMSA (including structured local missingness on
SemMSA's local SIMS checkpoints) and published baselines (MISA, Self-MM, MMIM, TETFN, TFR-Net,
ALMT, LNLN, P-RMF, TF-Mamba).
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, "/root/autodl-tmp/SemMSA/src")

from lamend.data.dataset import build_structured_eval_loader, load_pickle
from lamend.utils.metrics import get_metric_fn

PUBLISHED_SIMS = [
    ("MISA", 72.71, 66.30, 56.87, 31.53, 0.539, 0.348),
    ("Self-MM", 72.81, 68.43, 56.75, 32.28, 0.508, 0.376),
    ("MMIM", 69.86, 66.21, 56.76, 31.81, 0.544, 0.339),
    ("TETFN", 73.58, 68.67, 56.91, 33.42, 0.505, 0.387),
    ("TFR-Net", 68.13, 58.70, 52.89, 26.52, 0.661, 0.169),
    ("ALMT", 71.85, 76.21, 56.47, 34.16, 0.509, 0.372),
    ("LNLN", 73.15, 69.18, 57.32, 34.68, 0.515, 0.387),
    ("P-RMF", 73.64, 74.65, 54.75, 34.83, 0.500, 0.414),
    ("TF-Mamba", 74.68, 72.20, 55.51, 34.46, 0.512, 0.386),
    ("SemMSA (paper, 4-cfg)", 75.46, 77.50, 58.84, 35.68, 0.474, 0.501),
    ("SemMSA (local, 4-cfg)", 75.07, 77.96, 60.17, 36.16, 0.476, 0.494),
]

PUBLISHED_MOSI = [
    ("MISA", "70.33/71.49", "70.00/71.28", 33.08, 29.85, 1.085, 0.524),
    ("Self-MM", "69.26/70.51", "67.54/66.60", 34.67, 29.55, 1.070, 0.512),
    ("MMIM", "67.06/69.14", "64.04/66.65", 33.77, 31.30, 1.077, 0.507),
    ("TETFN", "67.68/69.76", "63.29/65.69", 34.34, 30.30, 1.087, 0.507),
    ("TFR-Net", "66.35/68.15", "60.06/61.73", 34.67, 29.54, 1.200, 0.459),
    ("ALMT", "68.39/70.40", "71.80/72.57", 33.42, 30.30, 1.083, 0.498),
    ("LNLN", "70.94/72.55", "71.25/72.73", 38.27, 34.26, 1.046, 0.527),
    ("P-RMF", "71.53/72.81", "71.69/72.93", 38.50, 34.19, 1.038, 0.525),
    ("TF-Mamba", "73.46/72.54", "73.59/72.57", 37.74, 33.95, 1.035, 0.548),
    ("SemMSA (paper, 4-cfg)", "74.36/73.91", "74.18/73.82", 40.93, 36.49, 1.011, 0.550),
]


@torch.no_grad()
def eval_semmsa_structured_sims(seeds=(1111,), semmsa_root="/root/autodl-tmp/SemMSA"):
    from semmsa.models import build_model as build_sem_model
    from semmsa.utils.common import load_checkpoint as load_sem_ckpt
    from semmsa.utils.common import load_config as load_sem_cfg

    old_cwd = os.getcwd()
    os.chdir(semmsa_root)
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cfg_main = load_sem_cfg("configs/sims/main.yaml")
        cfg_reg = load_sem_cfg("configs/sims/reg.yaml")
        data = load_pickle("data/sims_unaligned_39.pkl")
        metric_fn = get_metric_fn("sims")

        struct_specs = [
            ("block_head_0.3", {"kind": "block", "rate": 0.3, "position": "head"}),
            ("block_mid_0.3", {"kind": "block", "rate": 0.3, "position": "middle"}),
            ("block_tail_0.3", {"kind": "block", "rate": 0.3, "position": "tail"}),
            ("block_mid_0.5", {"kind": "block", "rate": 0.5, "position": "middle"}),
            ("block_mid_0.7", {"kind": "block", "rate": 0.7, "position": "middle"}),
            ("frag3_0.5", {"kind": "fragments", "rate": 0.5, "fragments": 3}),
        ]

        model_main = build_sem_model(cfg_main).to(device)
        model_reg = build_sem_model(cfg_reg).to(device)
        out = {}
        for s_name, spec in struct_specs:
            acc_v, f1_v, mae_v, corr_v = [], [], [], []
            for seed in seeds:
                loader = build_structured_eval_loader(cfg_main, spec, seed, data=data)
                load_sem_ckpt(model_main, f"checkpoints/sims/main/best_Mult_acc_2_{seed}.pth", device)
                model_main.eval()
                preds_a, labels = [], []
                for b in loader:
                    p = model_main(b["vision_m"].to(device), b["audio_m"].to(device), b["text_m"].to(device))
                    preds_a.append(p["sentiment_preds"].float().cpu())
                    labels.append(b["label"])
                ra = metric_fn(torch.cat(preds_a), torch.cat(labels))

                load_sem_ckpt(model_reg, f"checkpoints/sims/reg/best_MAE_{seed}.pth", device)
                model_reg.eval()
                preds_m = []
                for b in loader:
                    p = model_reg(b["vision_m"].to(device), b["audio_m"].to(device), b["text_m"].to(device))
                    preds_m.append(p["sentiment_preds"].float().cpu())
                rm = metric_fn(torch.cat(preds_m), torch.cat(labels))

                acc_v.append(ra["Mult_acc_2"])
                f1_v.append(ra["F1_score"])
                mae_v.append(rm["MAE"])
                corr_v.append(rm["Corr"])
            out[s_name] = {
                "Acc2": round(float(np.mean(acc_v)) * 100, 2),
                "F1": round(float(np.mean(f1_v)) * 100, 2),
                "MAE": round(float(np.mean(mae_v)), 3),
                "Corr": round(float(np.mean(corr_v)), 3),
            }
        del model_main, model_reg
        torch.cuda.empty_cache()
        return out
    finally:
        os.chdir(old_cwd)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sims_json", default="results/sims_best_protocol_results.json")
    p.add_argument("--mosi_json", default="results/mosi_best_protocol_results.json")
    p.add_argument("--seeds", type=int, nargs="*", default=[1111])
    p.add_argument("--eval_semmsa_struct", action="store_true")
    p.add_argument("--out_md", default="results/comparison_report.md")
    args = p.parse_args()

    lines = ["# LaMend vs. Baseline Algorithms Benchmark Report\n"]

    if os.path.exists(args.sims_json):
        d = json.load(open(args.sims_json))
        lines.append("## 1. CH-SIMS Average Results over Missing Rates r = 0.0 .. 0.9\n")
        lines.append("| Method | Acc-2 ↑ | F1 ↑ | Acc-3 ↑ | Acc-5 ↑ | MAE ↓ | Corr ↑ |")
        lines.append("|---|---|---|---|---|---|---|")
        for row in PUBLISHED_SIMS:
            lines.append(f"| {row[0]} | {row[1]:.2f} | {row[2]:.2f} | {row[3]:.2f} | {row[4]:.2f} | {row[5]:.3f} | {row[6]:.3f} |")
        lines.append(
            f"| **LaMend (protocol)** | **{d['Mult_acc_2']['avg']*100:.2f}** | **{d['F1_score']['avg']*100:.2f}** | "
            f"**{d['Mult_acc_3']['avg']*100:.2f}** | **{d['Mult_acc_5']['avg']*100:.2f}** | **{d['MAE']['avg']:.3f}** | **{d['Corr']['avg']:.3f}** |\n"
        )

        if args.eval_semmsa_struct and "_structured_missingness" in d:
            sem_st = eval_semmsa_structured_sims(seeds=args.seeds)
            our_st = d["_structured_missingness"]
            lines.append("## 2. Structured Local Missingness (CH-SIMS: Contiguous Blocks & Fragments)\n")
            lines.append("| Condition | SemMSA Acc-2 | LaMend Acc-2 | SemMSA F1 | LaMend F1 | SemMSA MAE ↓ | LaMend MAE ↓ | SemMSA Corr ↑ | LaMend Corr ↑ |")
            lines.append("|---|---|---|---|---|---|---|---|---|")
            for k in sem_st:
                s, o = sem_st[k], our_st[k]
                lines.append(
                    f"| `{k}` | {s['Acc2']:.2f} | **{o['Acc2']:.2f}** | {s['F1']:.2f} | **{o['F1']:.2f}** | "
                    f"{s['MAE']:.3f} | **{o['MAE']:.3f}** | {s['Corr']:.3f} | **{o['Corr']:.3f}** |"
                )
            lines.append("")

    if os.path.exists(args.mosi_json):
        dm = json.load(open(args.mosi_json))
        lines.append("## 3. CMU-MOSI Average Results over Missing Rates r = 0.0 .. 0.9\n")
        lines.append("| Method | Acc-2 (Has0/Non0) ↑ | F1 (Has0/Non0) ↑ | Acc-5 ↑ | Acc-7 ↑ | MAE ↓ | Corr ↑ |")
        lines.append("|---|---|---|---|---|---|---|")
        for row in PUBLISHED_MOSI:
            lines.append(f"| {row[0]} | {row[1]} | {row[2]} | {row[3]:.2f} | {row[4]:.2f} | {row[5]:.3f} | {row[6]:.3f} |")
        acc2_s = f"{dm['Has0_acc_2']['avg']*100:.2f}/{dm['Non0_acc_2']['avg']*100:.2f}"
        f1_s = f"{dm['Has0_F1_score']['avg']*100:.2f}/{dm['Non0_F1_score']['avg']*100:.2f}"
        lines.append(
            f"| **LaMend (protocol)** | **{acc2_s}** | **{f1_s}** | **{dm['Mult_acc_5']['avg']*100:.2f}** | "
            f"**{dm['Mult_acc_7']['avg']*100:.2f}** | **{dm['MAE']['avg']:.3f}** | **{dm['Corr']['avg']:.3f}** |\n"
        )

    report = "\n".join(lines)
    print(report, flush=True)
    Path(args.out_md).write_text(report + "\n")


if __name__ == "__main__":
    main()
