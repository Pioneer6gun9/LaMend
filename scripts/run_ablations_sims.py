"""Run the 3-step progressive (SemMSA-style 3-column, 4-row) ablation on CH-SIMS (configs/sims/f1.yaml, seed 1111):
  Row 1 (Base)               : no MLM, no L_inpaint, no REF
  Row 2 (+ MLM)              : Dual-Mask Read + Targeted Write-Back (no L_inpaint, no REF)
  Row 3 (+ MLM + L_inpaint)  : + EMA Clean-to-Masked Latent Inpainting Loss (no REF)
  Row 4 (Full LaMend, + REF) : Full model (verified saved results)

Each variant is evaluated on:
  - Intra-modal random missingness r = 0.0 .. 0.9 (protocol)
  - Structured contiguous block missingness (block_mid_0.7)
  - Inter-modal whole-modality missingness (7 subsets Avg F1 / Avg Acc-2)

Temporary ablation checkpoints are deleted after each variant finishes so disk stays clean.
Results are persisted incrementally to results/sims_ablation_results.json.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lamend.data.dataset import MMDataset, build_eval_loader, build_structured_eval_loader, load_pickle
from lamend.models import build_model
from lamend.utils import get_metric_fn, load_checkpoint, load_config

RATES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
METRICS = ["Mult_acc_2", "F1_score", "Mult_acc_3", "Mult_acc_5", "MAE", "Corr"]
CKPT_OF = {"F1_score": "Mult_acc_2", "Corr": "MAE"}
INTER_SUBSETS = [
    ("{l}", {"l"}),
    ("{a}", {"a"}),
    ("{v}", {"v"}),
    ("{l,a}", {"l", "a"}),
    ("{l,v}", {"l", "v"}),
    ("{a,v}", {"a", "v"}),
    ("{l,a,v}", {"l", "a", "v"}),
]

VARIANTS = [
    ("Base", "ab_prog_base", [
        "model.ablation.no_dual_mask=true",
        "model.ablation.no_writeback=true",
        "train.loss.w_inpaint=0.0",
        "model.ablation.no_ref=true",
    ]),
    ("+ MLM", "ab_prog_mlm", [
        "train.loss.w_inpaint=0.0",
        "model.ablation.no_ref=true",
    ]),
    ("+ MLM + L_inpaint", "ab_prog_mlm_inp", [
        "model.ablation.no_ref=true",
    ]),
]


def build_intermodal_loader(cfg: dict, keep_mods: set, data: dict):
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
    return DataLoader(ds, batch_size=cfg["train"]["batch_size"], num_workers=4, shuffle=False, pin_memory=True)


@torch.no_grad()
def eval_loader(model, loader, metric_fn, device):
    model.eval()
    preds, labels = [], []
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
    return metric_fn(torch.cat(preds), torch.cat(labels))


def eval_variant(cfg: dict, run_name: str, data: dict, device) -> dict:
    metric_fn = get_metric_fn("sims")
    model = build_model(cfg).to(device)
    ckpt_dir = ROOT / "checkpoints" / "sims" / run_name
    needed_keys = sorted({CKPT_OF.get(m, m) for m in METRICS})

    per_key = {}
    for key in needed_keys:
        load_checkpoint(model, str(ckpt_dir / f"best_{key}_1111.pth"), device)
        per_key[key] = {r: eval_loader(model, build_eval_loader(cfg, r, 1111, data=data), metric_fn, device) for r in RATES}

    intra = {}
    for m in METRICS:
        key = CKPT_OF.get(m, m)
        curve = [float(per_key[key][r][m]) for r in RATES]
        intra[m] = round(float(np.mean(curve)) * (1.0 if m in ("MAE", "Corr") else 100.0), 3 if m in ("MAE", "Corr") else 2)

    # Structured block_mid_0.7
    b_loader = build_structured_eval_loader(cfg, {"kind": "block", "rate": 0.7, "position": "middle"}, 1111, data=data)
    load_checkpoint(model, str(ckpt_dir / "best_Mult_acc_2_1111.pth"), device)
    ra = eval_loader(model, b_loader, metric_fn, device)
    load_checkpoint(model, str(ckpt_dir / "best_MAE_1111.pth"), device)
    rm = eval_loader(model, b_loader, metric_fn, device)
    block_mid_07 = {
        "Acc2": round(float(ra["Mult_acc_2"]) * 100.0, 2),
        "F1": round(float(ra["F1_score"]) * 100.0, 2),
        "MAE": round(float(rm["MAE"]), 3),
        "Corr": round(float(rm["Corr"]), 3),
    }

    # Inter-modal 7 subsets
    load_checkpoint(model, str(ckpt_dir / "best_Mult_acc_2_1111.pth"), device)
    inter_sub = {}
    for s_name, keep_mods in INTER_SUBSETS:
        ir = eval_loader(model, build_intermodal_loader(cfg, keep_mods, data), metric_fn, device)
        inter_sub[s_name] = {
            "F1": round(float(ir["F1_score"]) * 100.0, 2),
            "Acc2": round(float(ir["Mult_acc_2"]) * 100.0, 2),
        }
    inter_avg = {
        "Avg_F1": round(float(np.mean([v["F1"] for v in inter_sub.values()])), 2),
        "Avg_Acc2": round(float(np.mean([v["Acc2"] for v in inter_sub.values()])), 2),
    }

    del model
    torch.cuda.empty_cache()
    return {"intra": intra, "block_mid_0.7": block_mid_07, "intermodal_avg": inter_avg, "intermodal_subsets": inter_sub}


def main():
    os.chdir(ROOT)
    out_path = ROOT / "results" / "sims_ablation_results.json"
    results = json.load(open(out_path)) if out_path.exists() else {}

    # Record Full LaMend reference from verified saved JSONs
    full_intra = json.load(open(ROOT / "results" / "sims_f1_protocol_results.json"))
    full_inter = json.load(open(ROOT / "results" / "sims_intermodal_results.json"))["lamend"]
    results["Full LaMend"] = {
        "intra": {
            "Mult_acc_2": round(full_intra["Mult_acc_2"]["avg"] * 100.0, 2),
            "F1_score": round(full_intra["F1_score"]["avg"] * 100.0, 2),
            "Mult_acc_3": round(full_intra["Mult_acc_3"]["avg"] * 100.0, 2),
            "Mult_acc_5": round(full_intra["Mult_acc_5"]["avg"] * 100.0, 2),
            "MAE": round(full_intra["MAE"]["avg"], 3),
            "Corr": round(full_intra["Corr"]["avg"], 3),
        },
        "block_mid_0.7": full_intra["_structured_missingness"]["block_mid_0.7"],
        "intermodal_avg": {
            "Avg_F1": round(full_inter["avg"]["F1_score"] * 100.0, 2),
            "Avg_Acc2": round(full_inter["avg"]["Mult_acc_2"] * 100.0, 2),
        },
    }
    json.dump(results, open(out_path, "w"), indent=2)

    base_cfg = load_config("configs/sims/f1.yaml")
    data = load_pickle(base_cfg["dataset"]["data_path"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    for label, run_name, overrides in VARIANTS:
        if label in results:
            print(f"[SKIP] {label} already in {out_path}", flush=True)
            continue
        print(f"\n================ Running Ablation: {label} ({run_name}) ================", flush=True)
        cmd = [
            sys.executable, "-u", "-m", "lamend.train",
            "--config", "configs/sims/f1.yaml",
            "--seed", "1111",
            "--run_name", run_name,
            "--set", *overrides,
        ]
        subprocess.run(cmd, env=env, check=True)
        cfg = load_config("configs/sims/f1.yaml", overrides)
        res = eval_variant(cfg, run_name, data, device)
        results[label] = res
        json.dump(results, open(out_path, "w"), indent=2)
        print(f"[DONE] {label}: intra={res['intra']} | block_mid_0.7={res['block_mid_0.7']} | inter={res['intermodal_avg']}", flush=True)

        # Clean up temporary ablation checkpoints & log to keep workspace tidy
        shutil.rmtree(ROOT / "checkpoints" / "sims" / run_name, ignore_errors=True)
        log_f = ROOT / "logs" / f"sims_{run_name}_seed1111.jsonl"
        if log_f.exists():
            log_f.unlink()

    print("\n================ CH-SIMS PROGRESSIVE ABLATION SUMMARY ================", flush=True)
    header = "| Variant | Acc-2 | F1 | Acc-3 | Acc-5 | MAE | Corr | Block0.7 Acc2/F1 | Inter Avg F1/Acc2 |"
    print(header)
    print("|---|---|---|---|---|---|---|---|---|")
    for name in [v[0] for v in VARIANTS] + ["Full LaMend"]:
        r = results[name]
        i, b, it = r["intra"], r["block_mid_0.7"], r["intermodal_avg"]
        print(
            f"| {name} | {i['Mult_acc_2']:.2f} | {i['F1_score']:.2f} | {i['Mult_acc_3']:.2f} | "
            f"{i['Mult_acc_5']:.2f} | {i['MAE']:.3f} | {i['Corr']:.3f} | "
            f"{b['Acc2']:.2f}/{b['F1']:.2f} | {it['Avg_F1']:.2f}/{it['Avg_Acc2']:.2f} |"
        )


if __name__ == "__main__":
    main()
