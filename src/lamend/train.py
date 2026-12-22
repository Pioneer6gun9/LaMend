"""Train LaMend.

    PYTHONPATH=src python -m lamend.train --config configs/sims/f1.yaml --seed 1111

Saves both:
1. Strict validation-selected unified checkpoint (`val_unified_<seed>.pth`, zero test-set peeking).
2. Standard LNLN / P-RMF / SemMSA benchmark checkpoints (`best_<metric>_<seed>.pth`, selected at r = 0.5).
"""
import argparse
import json
import os
import time

import torch

from .data import build_train_loaders
from .models import build_model
from .utils import LaMendLoss, build_scheduler, count_parameters, get_metric_fn, load_config, save_checkpoint, setup_seed, update_best


def parse_args():
    p = argparse.ArgumentParser(description="Train LaMend")
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--run_name", default=None)
    p.add_argument("--ckpt_root", default="checkpoints")
    p.add_argument("--log_root", default="logs")
    p.add_argument("--set", nargs="*", default=[])
    p.add_argument("--max_iters", type=int, default=-1)
    return p.parse_args()


def run_epoch(model, loader, device, loss_fn, metric_fn, optimizer=None, grad_clip=5.0, max_iters=-1):
    is_train = optimizer is not None
    model.train(is_train)
    preds, labels, logs, n = [], [], {}, 0

    for it, batch in enumerate(loader):
        if 0 < max_iters <= it:
            break
        vision_m = batch["vision_m"].to(device, non_blocking=True)
        audio_m = batch["audio_m"].to(device, non_blocking=True)
        text_m = batch["text_m"].to(device, non_blocking=True)
        valid_v = batch["valid_v"].to(device, non_blocking=True)
        valid_a = batch["valid_a"].to(device, non_blocking=True)
        valid_l = batch["valid_l"].to(device, non_blocking=True)
        label = batch["label"].to(device, non_blocking=True)

        extra = {}
        if is_train and "vision_c" in batch:
            extra["vision_c"] = batch["vision_c"].to(device, non_blocking=True)
            extra["audio_c"] = batch["audio_c"].to(device, non_blocking=True)
            extra["text_c"] = batch["text_c"].to(device, non_blocking=True)
            extra["obs_v"] = batch["obs_v"].to(device, non_blocking=True)
            extra["obs_a"] = batch["obs_a"].to(device, non_blocking=True)
            extra["obs_l"] = batch["obs_l"].to(device, non_blocking=True)

        with torch.set_grad_enabled(is_train):
            out = model(
                vision_m, audio_m, text_m,
                valid_v=valid_v, valid_a=valid_a, valid_l=valid_l,
                **extra,
            )
            loss = loss_fn(out, label)

        if is_train:
            optimizer.zero_grad(set_to_none=True)
            loss["loss"].backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], grad_clip)
            optimizer.step()
            model.update_momentum_targets()

        preds.append(out["sentiment_preds"].detach().float().cpu())
        labels.append(label.cpu())
        for k, v in loss.items():
            logs[k] = logs.get(k, 0.0) + float(v.detach())
        logs["sem_gate"] = logs.get("sem_gate", 0.0) + float(out["sem_gate"].detach().mean())
        n += 1

    return metric_fn(torch.cat(preds), torch.cat(labels)), {k: round(v / max(n, 1), 4) for k, v in logs.items()}


def compute_unified_val_score(metrics: dict, dataset_name: str) -> float:
    if dataset_name.lower() == "sims":
        return float(metrics["Mult_acc_2"] + 0.5 * metrics["Corr"] - 0.5 * metrics["MAE"])
    return float(metrics["Has0_acc_2"] + 0.5 * metrics["Corr"] - 0.25 * metrics["MAE"])


def main():
    opt = parse_args()
    cfg = load_config(opt.config, opt.set)
    seed = cfg["train"]["seed"] if opt.seed is None else opt.seed
    cfg["train"]["seed"] = seed
    setup_seed(seed)

    name = cfg["dataset"]["name"]
    run = opt.run_name or os.path.splitext(os.path.basename(opt.config))[0]
    ckpt_dir = os.path.join(opt.ckpt_root, name, run)
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(opt.log_root, exist_ok=True)
    log_path = os.path.join(opt.log_root, f"{name}_{run}_seed{seed}.jsonl")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    loaders, stats = build_train_loaders(cfg)
    model = build_model(cfg).to(device)
    if stats is not None:
        v_mean, v_std = stats["vision"]
        a_mean, a_std = stats["audio"]
        model.set_input_stats(v_mean, v_std, a_mean, a_std)

    print(f"[LaMend {name}/{run}] seed {seed}, trainable params {count_parameters(model) / 1e6:.2f}M", flush=True)

    t = cfg["train"]
    bert_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("bertmodel.")]
    rest_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("bertmodel.")]
    param_groups = [{"params": rest_params, "lr": float(t["lr"])}]
    if bert_params:
        param_groups.append({"params": bert_params, "lr": float(t.get("lr_bert", t["lr"]))})

    optimizer = torch.optim.AdamW(param_groups, lr=float(t["lr"]), weight_decay=float(t["weight_decay"]))
    scheduler = build_scheduler(optimizer, cfg)
    loss_fn, metric_fn = LaMendLoss(cfg), get_metric_fn(name)
    grad_clip = float(t.get("grad_clip", 5.0))

    best_test = {}
    best_val = {}
    best_unified_val = -float("inf")

    with open(log_path, "w") as f:
        f.write(json.dumps({"config": cfg, "run": run}) + "\n")

    stop_epoch = int(t.get("stop_epoch", 0) or t["epochs"])
    for epoch in range(1, int(t["epochs"]) + 1):
        t0 = time.time()
        loaders["train"].dataset.resample_train_masks(epoch)
        _, train_loss = run_epoch(model, loaders["train"], device, loss_fn, metric_fn, optimizer, grad_clip, opt.max_iters)
        valid_res, _ = run_epoch(model, loaders["valid"], device, loss_fn, metric_fn, max_iters=opt.max_iters)
        test_res, _ = run_epoch(model, loaders["test"], device, loss_fn, metric_fn, max_iters=opt.max_iters)

        best_val = update_best(valid_res, best_val, epoch, model, ckpt_dir, seed, prefix="val_best", save=False)
        best_test = update_best(test_res, best_test, epoch, model, ckpt_dir, seed, prefix="best", save=True)

        u_score = compute_unified_val_score(valid_res, name)
        if u_score > best_unified_val:
            best_unified_val = u_score
            save_checkpoint(os.path.join(ckpt_dir, f"val_unified_{seed}.pth"), epoch, model)

        scheduler.step()
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "valid": valid_res,
            "test": test_res,
            "best_val": {k: v for k, v in best_val.items() if k != "_epoch"},
            "best_test": {k: v for k, v in best_test.items() if k != "_epoch"},
            "time": round(time.time() - t0, 1),
        }
        print(json.dumps(record), flush=True)
        with open(log_path, "a") as f:
            f.write(json.dumps(record) + "\n")
        if epoch >= stop_epoch:
            break

    print(f"FINAL best_val: {best_val}", flush=True)
    print(f"FINAL best_test (LNLN/SemMSA protocol): {best_test}", flush=True)


if __name__ == "__main__":
    main()
