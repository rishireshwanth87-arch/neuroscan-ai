"""Reproducible training pipeline for Simple CNN baseline and ResNet18 transfer learning."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

from .config import ARTIFACTS_DIR, BATCH_SIZE, CLASSES, IMAGE_SIZE, SEED
from .data import BriscDataset, compute_class_weights, get_transforms, load_canonical_splits
from .models import build_model, set_resnet_trainable_stage


def set_seed(seed: int = SEED) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    """Run deterministic evaluation on a validation DataLoader."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_preds: List[int] = []
    all_labels: List[int] = []
    with torch.inference_mode():
        for x, y, _ in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            logits = model(x)
            loss = criterion(logits, y)
            bs = y.size(0)
            total_loss += float(loss.item()) * bs
            total_samples += bs
            all_preds.extend(logits.argmax(dim=1).cpu().tolist())
            all_labels.extend(y.cpu().tolist())
    return {
        "loss": total_loss / max(1, total_samples),
        "accuracy": float(accuracy_score(all_labels, all_preds)),
        "macro_f1": float(f1_score(all_labels, all_preds, average="macro", zero_division=0)),
    }


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    scaler: torch.amp.GradScaler | None,
) -> Dict[str, float]:
    """Train model for one epoch using optional CUDA AMP."""
    model.train()
    total_loss = 0.0
    total_samples = 0
    all_preds: List[int] = []
    all_labels: List[int] = []

    for x, y, _ in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        if scaler is not None:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

        bs = y.size(0)
        total_loss += float(loss.item()) * bs
        total_samples += bs
        all_preds.extend(logits.detach().argmax(dim=1).cpu().tolist())
        all_labels.extend(y.cpu().tolist())

    return {
        "loss": total_loss / max(1, total_samples),
        "accuracy": float(accuracy_score(all_labels, all_preds)),
        "macro_f1": float(f1_score(all_labels, all_preds, average="macro", zero_division=0)),
    }


def train_architecture(
    arch: str,
    batch_size: int = BATCH_SIZE,
    seed: int = SEED,
    artifacts_dir: Path = ARTIFACTS_DIR,
    num_workers: int = 4,
) -> Dict[str, object]:
    """Train Simple CNN or 2-stage ResNet18 strictly on train + val splits."""
    set_seed(seed)
    device = get_device()
    if device.type == "cpu":
        torch.set_num_threads(6)
    else:
        torch.cuda.reset_peak_memory_stats(device)

    # IMPORTANT: test_df is intentionally ignored during training and model selection.
    train_df, val_df, _ = load_canonical_splits(seed=seed)
    train_tf, eval_tf = get_transforms(IMAGE_SIZE)

    train_ds = BriscDataset(train_df, transform=train_tf)
    val_ds = BriscDataset(val_df, transform=eval_tf)

    pin_mem = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_mem,
        persistent_workers=num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
        persistent_workers=num_workers > 0,
    )

    class_weights = compute_class_weights(train_df).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)

    model = build_model(arch=arch, num_classes=len(CLASSES), pretrained=(arch == "resnet18")).to(device)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = artifacts_dir / f"{arch}_best.pt"
    log_path = artifacts_dir / f"{arch}_history.jsonl"

    best_val_f1 = -1.0
    best_epoch = 0
    best_val_metrics: Dict[str, float] = {}
    history: List[Dict[str, object]] = []

    if arch == "simple_cnn":
        stages: List[Tuple[str, int, torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]] = []
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=18, eta_min=1e-5)
        stages.append(("full", 18, opt, sched))
    elif arch == "resnet18":
        # Stage 1: head warmup (frozen backbone)
        set_resnet_trainable_stage(model, "head")
        opt1 = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3, weight_decay=1e-4)
        sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=4, eta_min=1e-4)

        # Stage 2: fine-tune layer3 + layer4 + fc with differential LRs
        set_resnet_trainable_stage(model, "finetune")
        backbone_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("fc.")]
        head_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("fc.")]
        opt2 = torch.optim.AdamW(
            [{"params": backbone_params, "lr": 1e-4}, {"params": head_params, "lr": 5e-4}],
            weight_decay=1e-4,
        )
        sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=16, eta_min=1e-6)
        stages = [("head", 4, opt1, sched1), ("finetune", 16, opt2, sched2)]
    else:
        raise ValueError(f"Unsupported architecture for Day 1 training: {arch}")

    global_epoch = 0
    patience = 6
    no_improve = 0
    min_delta = 1e-4
    start_time = time.perf_counter()

    with open(log_path, "w") as log_f:
        for stage_name, stage_epochs, optimizer, scheduler in stages:
            if arch == "resnet18":
                set_resnet_trainable_stage(model, stage_name)
            for _ in range(stage_epochs):
                global_epoch += 1
                ep_t0 = time.perf_counter()
                tr_metrics = train_one_epoch(model, train_loader, optimizer, criterion, device, scaler)
                val_metrics = evaluate_epoch(model, val_loader, criterion, device)
                scheduler.step()
                ep_sec = time.perf_counter() - ep_t0

                rec = {
                    "epoch": global_epoch,
                    "stage": stage_name,
                    "lr": [float(pg["lr"]) for pg in optimizer.param_groups],
                    "train": tr_metrics,
                    "val": val_metrics,
                    "epoch_seconds": round(ep_sec, 2),
                }
                history.append(rec)
                log_f.write(json.dumps(rec) + "\n")
                log_f.flush()

                print(
                    f"[{arch}][{stage_name}] ep={global_epoch:02d} "
                    f"tr_loss={tr_metrics['loss']:.4f} tr_f1={tr_metrics['macro_f1']:.4f} | "
                    f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.4f} "
                    f"val_f1={val_metrics['macro_f1']:.4f} ({ep_sec:.1f}s)",
                    flush=True,
                )

                if val_metrics["macro_f1"] > best_val_f1 + min_delta:
                    best_val_f1 = val_metrics["macro_f1"]
                    best_epoch = global_epoch
                    best_val_metrics = dict(val_metrics)
                    no_improve = 0
                    peak_mb = (
                        float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
                        if device.type == "cuda"
                        else 0.0
                    )
                    torch.save(
                        {
                            "arch": arch,
                            "classes": CLASSES,
                            "image_size": IMAGE_SIZE,
                            "epoch": global_epoch,
                            "stage": stage_name,
                            "val_metrics": best_val_metrics,
                            "seed": seed,
                            "peak_vram_mb": round(peak_mb, 2),
                            "model_state_dict": model.state_dict(),
                        },
                        ckpt_path,
                    )
                else:
                    # Only enforce early stopping after warmup stage in 2-stage ResNet18
                    if stage_name != "head":
                        no_improve += 1
                        if no_improve >= patience:
                            print(f"[{arch}] Early stopping at epoch {global_epoch} (best={best_epoch}, val_f1={best_val_f1:.4f})")
                            break
            if stage_name != "head" and no_improve >= patience:
                break

    total_sec = time.perf_counter() - start_time
    peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0
    return {
        "arch": arch,
        "device": str(device),
        "best_epoch": best_epoch,
        "best_val_metrics": best_val_metrics,
        "peak_vram_mb": round(peak_mb, 2),
        "total_seconds": round(total_sec, 2),
        "checkpoint": str(ckpt_path),
        "history_log": str(log_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train NeuroScan AI models on BRISC canonical v2.")
    parser.add_argument("--arch", choices=["simple_cnn", "resnet18"], required=True)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    summary = train_architecture(arch=args.arch, batch_size=args.batch_size, seed=args.seed)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
