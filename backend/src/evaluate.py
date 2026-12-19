"""Validation calibration, frozen single-pass test evaluation, and Grad-CAM mask sanity checks."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple, cast

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader

from .config import (
    ARTIFACTS_DIR,
    BATCH_SIZE,
    BRISC_EXTRACTED_ROOT,
    BRISC_OFFICIAL_MANIFEST,
    CLASSES,
    IMAGE_SIZE,
    NON_CLINICAL_DISCLAIMER,
    SEED,
)
from .data import BriscDataset, PadToSquare, get_transforms, load_canonical_splits
from .models import build_model, get_target_layer


def compute_nll(logits: np.ndarray, labels: np.ndarray) -> float:
    t_logits = torch.tensor(logits, dtype=torch.float64)
    t_labels = torch.tensor(labels, dtype=torch.long)
    return float(F.cross_entropy(t_logits, t_labels).item())


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error across n_bins uniform confidence intervals."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        mask = (confidences > lo) & (confidences <= hi) if i > 0 else (confidences >= lo) & (confidences <= hi)
        cnt = int(mask.sum())
        if cnt > 0:
            avg_conf = float(confidences[mask].mean())
            avg_acc = float(accuracies[mask].mean())
            ece += (cnt / n) * abs(avg_acc - avg_conf)
    return float(ece)


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """Fit positive temperature scalar T strictly on validation logits via NLL minimization."""
    logits_t = torch.tensor(val_logits, dtype=torch.float64)
    labels_t = torch.tensor(val_labels, dtype=torch.long)
    log_temp = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64))

    optimizer = torch.optim.LBFGS([log_temp], lr=0.05, max_iter=100)

    def closure() -> float:
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(min=0.05, max=10.0)
        loss = F.cross_entropy(logits_t / temp, labels_t)
        loss.backward()
        return float(loss.item())

    optimizer.step(closure)
    fitted_t = float(torch.exp(log_temp).clamp(min=0.05, max=10.0).item())
    return fitted_t


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    scaled = torch.tensor(logits / temperature, dtype=torch.float64)
    return F.softmax(scaled, dim=1).numpy()


def accuracy_vs_coverage(
    probs: np.ndarray,
    labels: np.ndarray,
    thresholds: List[float],
) -> List[Dict[str, Any]]:
    """Compute selective accuracy and coverage across confidence thresholds."""
    conf = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    n = len(labels)
    rows: List[Dict[str, Any]] = []
    for tau in thresholds:
        mask = conf >= tau
        accepted = int(mask.sum())
        cov = accepted / n
        acc = float((preds[mask] == labels[mask]).mean()) if accepted > 0 else 0.0
        rows.append({
            "threshold": round(float(tau), 4),
            "coverage": round(cov, 4),
            "accepted_count": accepted,
            "accuracy_on_accepted": round(acc, 4),
        })
    return rows


def select_uncertainty_threshold(val_probs: np.ndarray, val_labels: np.ndarray) -> Tuple[float, str, List[Dict[str, Any]]]:
    """Derive uncertainty threshold strictly from calibrated validation predictions."""
    grid = [round(0.50 + 0.01 * i, 2) for i in range(46)]  # 0.50 .. 0.95
    table = accuracy_vs_coverage(val_probs, val_labels, grid)

    tier_95 = [r for r in table if r["accuracy_on_accepted"] >= 0.95 and r["coverage"] >= 0.50]
    if tier_95:
        chosen = min(tier_95, key=lambda r: r["threshold"])
        rule = "Smallest threshold in [0.50, 0.95] achieving val accuracy >= 0.95 with coverage >= 0.50"
        return chosen["threshold"], rule, table

    tier_90 = [r for r in table if r["accuracy_on_accepted"] >= 0.90 and r["coverage"] >= 0.50]
    if tier_90:
        chosen = min(tier_90, key=lambda r: r["threshold"])
        rule = "Smallest threshold in [0.50, 0.95] achieving val accuracy >= 0.90 with coverage >= 0.50"
        return chosen["threshold"], rule, table

    chosen = max(table, key=lambda r: r["accuracy_on_accepted"] * r["coverage"])
    rule = "Threshold maximizing validation accuracy * coverage in [0.50, 0.95]"
    return chosen["threshold"], rule, table


def collect_logits(
    model: torch.nn.Module,
    df: pd.DataFrame,
    device: torch.device,
    batch_size: int = BATCH_SIZE,
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, str]]]:
    """Run deterministic forward pass to collect raw logits, labels, and row metadata."""
    _, eval_tf = get_transforms(IMAGE_SIZE)
    ds = BriscDataset(df, transform=eval_tf)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=(device.type == "cuda"))

    model.eval()
    logits_list: List[np.ndarray] = []
    labels_list: List[int] = []
    metas: List[Dict[str, str]] = []
    with torch.inference_mode():
        for x, y, batch_meta in loader:
            x = x.to(device, non_blocking=True)
            out = model(x).cpu().numpy()
            logits_list.append(out)
            labels_list.extend(y.tolist())
            for i in range(len(y)):
                metas.append({k: batch_meta[k][i] for k in batch_meta})
    return np.concatenate(logits_list, axis=0), np.array(labels_list, dtype=np.int64), metas


def compute_classification_metrics(
    probs: np.ndarray,
    labels: np.ndarray,
    metas: List[Dict[str, str]],
) -> Dict[str, Any]:
    preds = np.argmax(probs, axis=1)
    rep = cast(
        Dict[str, Any],
        classification_report(labels, preds, target_names=CLASSES, output_dict=True, zero_division=0),
    )
    cm = confusion_matrix(labels, preds, labels=list(range(len(CLASSES)))).tolist()
    try:
        macro_ovr_auc = float(roc_auc_score(labels, probs, multi_class="ovr", average="macro"))
    except ValueError:
        macro_ovr_auc = None

    # Per-plane breakdown
    planes = sorted({m["plane"] for m in metas})
    by_plane: Dict[str, Dict[str, Any]] = {}
    for pl in planes:
        idx = [i for i, m in enumerate(metas) if m["plane"] == pl]
        by_plane[pl] = {
            "count": len(idx),
            "accuracy": round(float(accuracy_score(labels[idx], preds[idx])), 4),
            "macro_f1": round(float(f1_score(labels[idx], preds[idx], average="macro", zero_division=0)), 4),
        }

    return {
        "accuracy": round(float(accuracy_score(labels, preds)), 4),
        "macro_f1": round(float(f1_score(labels, preds, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(labels, preds, average="weighted", zero_division=0)), 4),
        "macro_ovr_auc": round(macro_ovr_auc, 4) if macro_ovr_auc is not None else None,
        "per_class": {
            cls: {
                "precision": round(float(rep[cls]["precision"]), 4),
                "recall": round(float(rep[cls]["recall"]), 4),
                "f1": round(float(rep[cls]["f1-score"]), 4),
                "support": int(rep[cls]["support"]),
            }
            for cls in CLASSES
        },
        "confusion_matrix": {"labels": CLASSES, "matrix": cm},
        "by_plane": by_plane,
    }


def verify_mask_correspondence(
    test_df: pd.DataFrame,
    official_manifest_path: Path = BRISC_OFFICIAL_MANIFEST,
    extracted_root: Path = BRISC_EXTRACTED_ROOT,
) -> Dict[str, Any]:
    """Programmatically verify image-to-mask correspondence via stem, dimensions, and linked_image."""
    with open(official_manifest_path, newline="", encoding="utf-8") as f:
        off_rows = list(csv.DictReader(f))
    masks_by_linked = {
        r["linked_image"].replace("\\", "/"): r
        for r in off_rows
        if r["task"] == "segmentation" and r["is_mask"] == "True"
    }

    verified_tumor_masks = 0
    verified_no_tumor = 0
    dim_mismatches = 0
    missing_masks = 0

    for _, row in test_df.iterrows():
        cls = str(row["class"])
        stem = str(row["filename"]).rsplit(".", 1)[0]
        seg_img_rel = f"segmentation_task/{row['split']}/images/{row['filename']}"
        linked = masks_by_linked.get(seg_img_rel)
        if cls == "no_tumor":
            if linked is not None:
                raise AssertionError(f"Unexpected mask for no_tumor image {seg_img_rel}")
            verified_no_tumor += 1
            continue

        if linked is None:
            missing_masks += 1
            continue
        m_rel = linked["relative_path"].replace("\\", "/")
        if Path(m_rel).stem != stem:
            raise AssertionError(f"Mask stem mismatch: {m_rel} vs {stem}")
        mask_path = extracted_root / m_rel
        if not mask_path.is_file():
            missing_masks += 1
            continue
        with Image.open(mask_path) as mim:
            mw, mh = mim.size
        if mw != int(row["width"]) or mh != int(row["height"]):
            dim_mismatches += 1
            continue
        verified_tumor_masks += 1

    if missing_masks > 0 or dim_mismatches > 0:
        raise AssertionError(f"Mask correspondence failed: missing={missing_masks}, dim_mismatches={dim_mismatches}")

    return {
        "total_test_images": len(test_df),
        "verified_tumor_masks": verified_tumor_masks,
        "verified_no_tumor_without_mask": verified_no_tumor,
        "missing_masks": missing_masks,
        "dimension_mismatches": dim_mismatches,
    }


def run_gradcam_mask_sanity(
    model: torch.nn.Module,
    arch: str,
    test_df: pd.DataFrame,
    device: torch.device,
    extracted_root: Path = BRISC_EXTRACTED_ROOT,
) -> Dict[str, Any]:
    """Compute Grad-CAM energy-inside-mask strictly as a shortcut-learning sanity check."""
    model.eval()
    target_layer = get_target_layer(model, arch)
    _, eval_tf = get_transforms(IMAGE_SIZE)
    pad_tf = PadToSquare(fill=0)

    tumor_df = test_df[test_df["class"] != "no_tumor"].reset_index(drop=True)
    energies: List[float] = []
    pointing_hits = 0
    zero_cam_count = 0

    try:
        with GradCAM(model=model, target_layers=[target_layer]) as cam:
            for _, row in tumor_df.iterrows():
                img_path = extracted_root / "classification_task" / str(row["rel_path"])
                mask_path = extracted_root / str(row["mask_rel_path"])
                with Image.open(img_path) as im:
                    rgb_img = im.convert("RGB")
                with Image.open(mask_path) as mim:
                    mask_sq = pad_tf(mim.convert("L")).resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.NEAREST)
                mask_bin = (np.asarray(mask_sq, dtype=np.float32) > 127.0).astype(np.float32)

                tensor_chw = cast(torch.Tensor, eval_tf(rgb_img))
                input_tensor = tensor_chw.unsqueeze(0).to(device).requires_grad_(True)
                true_idx = CLASSES.index(str(row["class"]))
                grayscale_cam = cam(input_tensor=input_tensor, targets=cast(Any, [ClassifierOutputTarget(true_idx)]))[0]
                grayscale_cam = np.clip(np.nan_to_num(grayscale_cam, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
                cam_sum = float(grayscale_cam.sum())
                if cam_sum <= 1e-8:
                    zero_cam_count += 1
                    energies.append(0.0)
                    continue
                energies.append(float((grayscale_cam * mask_bin).sum() / cam_sum))
                max_y, max_x = np.unravel_index(int(np.argmax(grayscale_cam)), grayscale_cam.shape)
                if mask_bin[max_y, max_x] > 0.5:
                    pointing_hits += 1
    finally:
        model.zero_grad(set_to_none=True)

    return {
        "note": "Shortcut-learning sanity check ONLY; NOT tumor segmentation or clinical localization.",
        "evaluated_tumor_images": len(tumor_df),
        "zero_cam_count": zero_cam_count,
        "mean_energy_in_mask": round(float(np.mean(energies)), 4) if energies else 0.0,
        "median_energy_in_mask": round(float(np.median(energies)), 4) if energies else 0.0,
        "pointing_hit_rate": round(pointing_hits / max(1, len(tumor_df)), 4),
    }


def evaluate_and_freeze(
    ckpt_path: Path,
    baseline_ckpt_path: Path | None = None,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> Dict[str, Any]:
    """Calibrate on validation, freeze metadata, then evaluate canonical test set once."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    arch = str(ckpt["arch"])

    model = build_model(arch=arch, num_classes=len(CLASSES), pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    _, val_df, test_df = load_canonical_splits(seed=SEED)

    # 1. Validation-only calibration & threshold selection
    val_logits, val_labels, val_metas = collect_logits(model, val_df, device)
    val_probs_raw = apply_temperature(val_logits, 1.0)
    val_nll_raw = compute_nll(val_logits, val_labels)
    val_ece_raw = compute_ece(val_probs_raw, val_labels)

    temperature = fit_temperature(val_logits, val_labels)
    val_probs_cal = apply_temperature(val_logits, temperature)
    val_nll_cal = compute_nll(val_logits / temperature, val_labels)
    val_ece_cal = compute_ece(val_probs_cal, val_labels)

    tau, selection_rule, _ = select_uncertainty_threshold(val_probs_cal, val_labels)
    val_metrics = compute_classification_metrics(val_probs_cal, val_labels, val_metas)
    val_summary_thresholds = accuracy_vs_coverage(val_probs_cal, val_labels, [0.50, 0.60, 0.70, 0.80, 0.90, tau])

    # 2. Freeze model metadata BEFORE touching canonical test set
    metadata = {
        "model_arch": arch,
        "checkpoint_file": Path(ckpt_path).name,
        "classes": CLASSES,
        "image_size": IMAGE_SIZE,
        "seed": SEED,
        "best_epoch": int(ckpt["epoch"]),
        "peak_vram_mb": ckpt.get("peak_vram_mb", 0.0),
        "temperature": round(temperature, 6),
        "uncertainty_threshold": tau,
        "threshold_selection_rule": selection_rule,
        "validation_calibration": {
            "nll_before": round(val_nll_raw, 4),
            "nll_after": round(val_nll_cal, 4),
            "ece_before": round(val_ece_raw, 4),
            "ece_after": round(val_ece_cal, 4),
        },
        "validation_metrics": val_metrics,
        "validation_accuracy_vs_coverage": val_summary_thresholds,
        "disclaimer": NON_CLINICAL_DISCLAIMER,
        "patient_level_limitation": (
            "BRISC 2025 lacks patient IDs; patient-independent evaluation cannot be claimed."
        ),
    }
    metadata_path = Path(artifacts_dir) / "model_metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    # 3. Single-pass evaluation on canonical test set (n = 886) using frozen model + frozen metadata
    mask_verification = verify_mask_correspondence(test_df)
    test_logits, test_labels, test_metas = collect_logits(model, test_df, device)
    test_probs_raw = apply_temperature(test_logits, 1.0)
    test_probs_cal = apply_temperature(test_logits, temperature)
    test_metrics = compute_classification_metrics(test_probs_cal, test_labels, test_metas)
    test_cov = accuracy_vs_coverage(test_probs_cal, test_labels, [0.50, 0.60, 0.70, 0.80, 0.90, tau])

    gradcam_sanity = run_gradcam_mask_sanity(model, arch, test_df, device)

    baseline_test_metrics = None
    if baseline_ckpt_path is not None and Path(baseline_ckpt_path).is_file():
        b_ckpt = torch.load(baseline_ckpt_path, map_location=device, weights_only=False)
        b_model = build_model(arch=str(b_ckpt["arch"]), num_classes=len(CLASSES), pretrained=False).to(device)
        b_model.load_state_dict(b_ckpt["model_state_dict"])
        b_model.eval()
        b_val_logits, b_val_labels, b_val_metas = collect_logits(b_model, val_df, device)
        b_test_logits, b_test_labels, b_test_metas = collect_logits(b_model, test_df, device)
        baseline_test_metrics = {
            "arch": str(b_ckpt["arch"]),
            "best_epoch": int(b_ckpt["epoch"]),
            "peak_vram_mb": b_ckpt.get("peak_vram_mb", 0.0),
            "val": compute_classification_metrics(apply_temperature(b_val_logits, 1.0), b_val_labels, b_val_metas),
            "test": compute_classification_metrics(apply_temperature(b_test_logits, 1.0), b_test_labels, b_test_metas),
        }

    report = {
        "canonical_test_count": len(test_df),
        "frozen_metadata": metadata,
        "test_calibration": {
            "nll_before": round(compute_nll(test_logits, test_labels), 4),
            "nll_after": round(compute_nll(test_logits / temperature, test_labels), 4),
            "ece_before": round(compute_ece(test_probs_raw, test_labels), 4),
            "ece_after": round(compute_ece(test_probs_cal, test_labels), 4),
        },
        "test_metrics": test_metrics,
        "test_accuracy_vs_coverage": test_cov,
        "mask_correspondence": mask_verification,
        "gradcam_mask_sanity": gradcam_sanity,
        "baseline_comparison": baseline_test_metrics,
    }
    report_path = Path(artifacts_dir) / "evaluation_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate on val and run single-pass canonical test eval.")
    parser.add_argument("--ckpt", type=Path, default=ARTIFACTS_DIR / "resnet18_best.pt")
    parser.add_argument("--baseline-ckpt", type=Path, default=ARTIFACTS_DIR / "simple_cnn_best.pt")
    args = parser.parse_args()
    report = evaluate_and_freeze(ckpt_path=args.ckpt, baseline_ckpt_path=args.baseline_ckpt)
    print(json.dumps({
        "test_accuracy": report["test_metrics"]["accuracy"],
        "test_macro_f1": report["test_metrics"]["macro_f1"],
        "temperature": report["frozen_metadata"]["temperature"],
        "uncertainty_threshold": report["frozen_metadata"]["uncertainty_threshold"],
        "test_ece_after": report["test_calibration"]["ece_after"],
        "gradcam_mean_energy_in_mask": report["gradcam_mask_sanity"]["mean_energy_in_mask"],
    }, indent=2))


if __name__ == "__main__":
    main()
