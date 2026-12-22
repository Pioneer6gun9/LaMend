"""Comprehensive robustness evaluation for LaMend:
1. Intra-modal random missingness across r = 0.0, 0.1, ..., 0.9 (identical masks to LNLN / P-RMF / SemMSA).
2. Supports both single-config modes (`protocol`, `val_metric`, `val_unified`) and SemMSA-compatible `--eval_yaml` mode.
3. Optional `--structured` flag evaluates contiguous local block outages (`head / middle / tail` at r=0.3, 0.5, 0.7)
   and multi-fragment outages, plus logs gate shifts across missing rates.
"""
import argparse
import json
import os

import numpy as np
import torch

from .data import build_eval_loader, build_structured_eval_loader, load_pickle
from .models import build_model
from .utils import get_metric_fn, load_checkpoint, load_config

RATES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
METRICS = {
    "mosi": ["Has0_acc_2", "Has0_F1_score", "Non0_acc_2", "Non0_F1_score", "Mult_acc_5", "Mult_acc_7", "MAE", "Corr"],
    "sims": ["Mult_acc_2", "F1_score", "Mult_acc_3", "Mult_acc_5", "MAE", "Corr"],
}
METRICS["mosei"] = METRICS["mosi"]
CHECKPOINT_OF = {"Has0_F1_score": "Has0_acc_2", "Non0_F1_score": "Non0_acc_2", "F1_score": "Mult_acc_2", "Corr": "MAE"}
NAMES = {
    "Has0_acc_2": "Acc-2 (Has0)",
    "Has0_F1_score": "F1 (Has0)",
    "Non0_acc_2": "Acc-2 (Non0)",
    "Non0_F1_score": "F1 (Non0)",
    "Mult_acc_2": "Acc-2",
    "F1_score": "F1",
    "Mult_acc_3": "Acc-3",
    "Mult_acc_5": "Acc-5",
    "Mult_acc_7": "Acc-7",
    "MAE": "MAE",
    "Corr": "Corr",
}
STRUCT_SPECS = [
    ("block_head_0.3", {"kind": "block", "rate": 0.3, "position": "head"}),
    ("block_mid_0.3", {"kind": "block", "rate": 0.3, "position": "middle"}),
    ("block_tail_0.3", {"kind": "block", "rate": 0.3, "position": "tail"}),
    ("block_mid_0.5", {"kind": "block", "rate": 0.5, "position": "middle"}),
    ("block_mid_0.7", {"kind": "block", "rate": 0.7, "position": "middle"}),
    ("frag3_0.5", {"kind": "fragments", "rate": 0.5, "fragments": 3}),
]


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate LaMend")
    p.add_argument("--config", default=None, help="Training config yaml (single-config evaluation)")
    p.add_argument("--eval_yaml", default=None, help="Multi-config eval.yaml (SemMSA-compatible protocol)")
    p.add_argument("--run_name", default=None)
    p.add_argument("--mode", choices=["protocol", "val_metric", "val_unified"], default="protocol")
    p.add_argument("--seeds", type=int, nargs="*", default=None)
    p.add_argument("--ckpt_root", default="checkpoints")
    p.add_argument("--out_dir", default="results")
    p.add_argument("--out_tag", default=None)
    p.add_argument("--structured", action="store_true", help="Also evaluate structured contiguous/fragment local missingness")
    return p.parse_args()


@torch.no_grad()
def evaluate_loader(model, loader, metric_fn, device):
    model.eval()
    preds, labels, mod_g, sem_g = [], [], [], []
    for batch in loader:
        out = model(
            batch["vision_m"].to(device),
            batch["audio_m"].to(device),
            batch["text_m"].to(device),
            valid_v=batch["valid_v"].to(device),
            valid_a=batch["valid_a"].to(device),
            valid_l=batch["valid_l"].to(device),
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


def ckpt_path_for(ckpt_root: str, dataset: str, run: str, mode: str, key: str, seed: int) -> str:
    if mode == "val_unified":
        return os.path.join(ckpt_root, dataset, run, f"val_unified_{seed}.pth")
    prefix = "best" if mode == "protocol" else "val_best"
    return os.path.join(ckpt_root, dataset, run, f"{prefix}_{key}_{seed}.pth")


def main():
    opt = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if opt.eval_yaml:
        ev = load_config(opt.eval_yaml)
        dataset = ev["dataset"]
        seeds = opt.seeds or ev.get("seeds", [1111])
        metric_fn = get_metric_fn(dataset)
        cfg_dir = os.path.dirname(opt.eval_yaml)
        first_cfg = load_config(os.path.join(cfg_dir, f"{next(iter(ev['metrics'].values()))['config']}.yaml"))
        data = load_pickle(first_cfg["dataset"]["data_path"])

        pairs = sorted({(v["config"], v["checkpoint"]) for v in ev["metrics"].values()})
        by_cfg = {}
        for c_name, ck_key in pairs:
            by_cfg.setdefault(c_name, []).append(ck_key)

        cache, gate_trace = {}, {}
        for c_name, ck_keys in by_cfg.items():
            cfg = load_config(os.path.join(cfg_dir, f"{c_name}.yaml"))
            model = build_model(cfg).to(device)
            for ck_key in ck_keys:
                cache[(c_name, ck_key)] = {}
                for seed in seeds:
                    ckpt = ckpt_path_for(opt.ckpt_root, dataset, c_name, "protocol", ck_key, seed)
                    load_checkpoint(model, ckpt, device)
                    res = {}
                    for r in RATES:
                        res[r] = evaluate_loader(model, build_eval_loader(cfg, r, seed, data=data), metric_fn, device)
                        if ck_key == "MAE":
                            gate_trace.setdefault(r, []).append(res[r]["_gates"])
                    cache[(c_name, ck_key)][seed] = res
                    print(f"[eval_yaml] {c_name}/{ck_key}/seed{seed}: r=0.0 {res[0.0]['MAE']:.3f} | r=0.5 {res[0.5]['MAE']:.3f}", flush=True)
            del model
            torch.cuda.empty_cache()

        summary = {}
        for metric in METRICS[dataset]:
            spec = ev["metrics"][metric]
            pair = (spec["config"], spec["checkpoint"])
            curve = [float(np.mean([cache[pair][s][r][metric] for s in seeds])) for r in RATES]
            summary[metric] = {"per_rate": curve, "avg": float(np.mean(curve)), "seeds": seeds, "source": spec}
        if gate_trace:
            summary["_gate_evolution"] = {
                str(r): {gk: round(float(np.mean([x[gk] for x in gate_trace[r]])), 4) for gk in ("g_l", "g_v", "g_a", "gamma_sem")}
                for r in RATES if r in gate_trace
            }
        if opt.structured:
            acc_m = "Mult_acc_2" if dataset == "sims" else "Has0_acc_2"
            f1_m = "F1_score" if dataset == "sims" else "Has0_F1_score"
            acc_spec = ev["metrics"][acc_m]
            mae_spec = ev["metrics"]["MAE"]
            cfg_a = load_config(os.path.join(cfg_dir, f"{acc_spec['config']}.yaml"))
            cfg_m = load_config(os.path.join(cfg_dir, f"{mae_spec['config']}.yaml"))
            mod_a = build_model(cfg_a).to(device)
            mod_m = mod_a if mae_spec["config"] == acc_spec["config"] else build_model(cfg_m).to(device)
            struct_out = {}
            for s_name, s_spec in STRUCT_SPECS:
                acc_v, f1_v, mae_v, corr_v = [], [], [], []
                for seed in seeds:
                    loader = build_structured_eval_loader(cfg_a, s_spec, seed, data=data)
                    load_checkpoint(mod_a, ckpt_path_for(opt.ckpt_root, dataset, acc_spec["config"], "protocol", acc_spec["checkpoint"], seed), device)
                    ra = evaluate_loader(mod_a, loader, metric_fn, device)
                    load_checkpoint(mod_m, ckpt_path_for(opt.ckpt_root, dataset, mae_spec["config"], "protocol", mae_spec["checkpoint"], seed), device)
                    rm = evaluate_loader(mod_m, loader, metric_fn, device)
                    acc_v.append(ra[acc_m])
                    f1_v.append(ra[f1_m])
                    mae_v.append(rm["MAE"])
                    corr_v.append(rm["Corr"])
                struct_out[s_name] = {
                    "Acc2": round(float(np.mean(acc_v)) * 100, 2),
                    "F1": round(float(np.mean(f1_vals := f1_v)) * 100, 2),
                    "MAE": round(float(np.mean(mae_v)), 3),
                    "Corr": round(float(np.mean(corr_v)), 3),
                }
            summary["_structured_missingness"] = struct_out
        tag = opt.out_tag or f"{dataset}_best_protocol"
    else:
        if not opt.config:
            raise ValueError("Either --config or --eval_yaml is required")
        opt.seeds = opt.seeds or [1111, 1112, 1113]
        cfg = load_config(opt.config)
        dataset = cfg["dataset"]["name"]
        run = opt.run_name or os.path.splitext(os.path.basename(opt.config))[0]
        metric_fn = get_metric_fn(dataset)
        data = load_pickle(cfg["dataset"]["data_path"])

        model = build_model(cfg).to(device)
        needed_keys = ["unified"] if opt.mode == "val_unified" else sorted({CHECKPOINT_OF.get(m, m) for m in METRICS[dataset]})

        per_key_seed, gate_trace = {}, {}
        for key in needed_keys:
            for seed in opt.seeds:
                ckpt = ckpt_path_for(opt.ckpt_root, dataset, run, opt.mode, key, seed)
                load_checkpoint(model, ckpt, device)
                res = {}
                for r in RATES:
                    res[r] = evaluate_loader(model, build_eval_loader(cfg, r, seed, data=data), metric_fn, device)
                    if key in ("unified", "MAE"):
                        gate_trace.setdefault(r, []).append(res[r]["_gates"])
                per_key_seed.setdefault(key, {})[seed] = res
                print(f"[{opt.mode}] {run}/{key}/seed{seed}: r=0.0 {res[0.0]['MAE']:.3f} | r=0.5 {res[0.5]['MAE']:.3f}", flush=True)

        summary = {}
        for metric in METRICS[dataset]:
            key = "unified" if opt.mode == "val_unified" else CHECKPOINT_OF.get(metric, metric)
            curve = [float(np.mean([per_key_seed[key][s][r][metric] for s in opt.seeds])) for r in RATES]
            summary[metric] = {"per_rate": curve, "avg": float(np.mean(curve)), "seeds": opt.seeds, "mode": opt.mode}

        if gate_trace:
            summary["_gate_evolution"] = {
                str(r): {
                    gk: round(float(np.mean([x[gk] for x in gate_trace[r]])), 4)
                    for gk in ("g_l", "g_v", "g_a", "gamma_sem")
                }
                for r in RATES
                if r in gate_trace
            }

        if opt.structured:
            struct_out = {}
            eval_key = "unified" if opt.mode == "val_unified" else ("Mult_acc_2" if dataset == "sims" else "Has0_acc_2")
            mae_key = "unified" if opt.mode == "val_unified" else "MAE"
            for s_name, spec in STRUCT_SPECS:
                acc_vals, f1_vals, mae_vals, corr_vals = [], [], [], []
                for seed in opt.seeds:
                    loader = build_structured_eval_loader(cfg, spec, seed, data=data)
                    load_checkpoint(model, ckpt_path_for(opt.ckpt_root, dataset, run, opt.mode, eval_key, seed), device)
                    r_acc = evaluate_loader(model, loader, metric_fn, device)
                    if mae_key != eval_key:
                        load_checkpoint(model, ckpt_path_for(opt.ckpt_root, dataset, run, opt.mode, mae_key, seed), device)
                        r_mae = evaluate_loader(model, loader, metric_fn, device)
                    else:
                        r_mae = r_acc
                    acc_k = "Mult_acc_2" if dataset == "sims" else "Has0_acc_2"
                    f1_k = "F1_score" if dataset == "sims" else "Has0_F1_score"
                    acc_vals.append(r_acc[acc_k])
                    f1_vals.append(r_acc[f1_k])
                    mae_vals.append(r_mae["MAE"])
                    corr_vals.append(r_mae["Corr"])
                struct_out[s_name] = {
                    "Acc2": round(float(np.mean(acc_vals)) * 100, 2),
                    "F1": round(float(np.mean(f1_vals)) * 100, 2),
                    "MAE": round(float(np.mean(mae_vals)), 3),
                    "Corr": round(float(np.mean(corr_vals)), 3),
                }
            summary["_structured_missingness"] = struct_out

        tag = opt.out_tag or f"{dataset}_{run}_{opt.mode}"

    os.makedirs(opt.out_dir, exist_ok=True)
    scale = lambda m, v: f"{v:.3f}" if m in ("MAE", "Corr") else f"{v * 100:.2f}"
    lines = ["| Metric | " + " | ".join(f"r={r}" for r in RATES) + " | Avg |", "|" + "---|" * (len(RATES) + 2)]
    for m in METRICS[dataset]:
        s = summary[m]
        lines.append(f"| {NAMES[m]} | " + " | ".join(scale(m, v) for v in s["per_rate"]) + f" | {scale(m, s['avg'])} |")
    md = "\n".join(lines)
    print("\n" + md, flush=True)
    if "_gate_evolution" in summary:
        print("\nGate evolution across missing rates:", json.dumps(summary["_gate_evolution"], indent=2), flush=True)
    if "_structured_missingness" in summary:
        print("\nStructured local missingness:", json.dumps(summary["_structured_missingness"], indent=2), flush=True)

    with open(os.path.join(opt.out_dir, f"{tag}_results.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
