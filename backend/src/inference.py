"""Thread-safe PyTorch MRI inference and Grad-CAM service."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import threading
import time
from pathlib import Path
from typing import Any, Dict, cast

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps, UnidentifiedImageError
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from .config import ARTIFACTS_DIR, CLASSES, IMAGE_SIZE, NON_CLINICAL_DISCLAIMER
from .data import PadToSquare, get_transforms
from .models import build_model, get_target_layer

MAX_IMAGE_PIXELS = 8192 * 8192


class NeuroScanInferenceService:
    """Loads frozen checkpoint + calibrated metadata for MRI classification & Grad-CAM."""

    def __init__(
        self,
        ckpt_path: Path = ARTIFACTS_DIR / "resnet18_best.pt",
        metadata_path: Path = ARTIFACTS_DIR / "model_metadata.json",
        evaluation_report_path: Path = ARTIFACTS_DIR / "evaluation_report.json",
    ) -> None:
        self.ckpt_path = Path(ckpt_path)
        self.metadata_path = Path(metadata_path)
        self.evaluation_report_path = Path(evaluation_report_path)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._lock = threading.Lock()
        self.model: torch.nn.Module | None = None
        self.arch: str = "resnet18"
        self.metadata: Dict[str, Any] = {}
        self.evaluation_summary: Dict[str, Any] = {}
        self.temperature: float = 1.0
        self.uncertainty_threshold: float = 0.75
        self._pad_sq = PadToSquare(fill=0)
        _, self._eval_tf = get_transforms(IMAGE_SIZE)

        if self.ckpt_path.is_file() and self.metadata_path.is_file():
            self.load()

    @property
    def is_ready(self) -> bool:
        return self.model is not None

    def load(self) -> None:
        with open(self.metadata_path, encoding="utf-8") as f:
            self.metadata = json.load(f)
        if self.evaluation_report_path.is_file():
            with open(self.evaluation_report_path, encoding="utf-8") as f:
                rep = json.load(f)
            self.evaluation_summary = {
                "canonical_test_count": rep.get("canonical_test_count"),
                "test_calibration": rep.get("test_calibration"),
                "test_metrics": rep.get("test_metrics"),
                "test_accuracy_vs_coverage": rep.get("test_accuracy_vs_coverage"),
                "mask_correspondence": rep.get("mask_correspondence"),
                "gradcam_mask_sanity": rep.get("gradcam_mask_sanity"),
                "baseline_comparison": rep.get("baseline_comparison"),
            }

        ckpt = torch.load(self.ckpt_path, map_location=self.device, weights_only=False)
        self.arch = str(ckpt["arch"])
        model = build_model(arch=self.arch, num_classes=len(CLASSES), pretrained=False).to(self.device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        # Freeze weights during serving so Grad-CAM only tracks activation/input gradients.
        for param in model.parameters():
            param.requires_grad_(False)
        self.model = model

        temp = float(self.metadata.get("temperature", 1.0))
        if not np.isfinite(temp) or temp <= 0.0:
            raise ValueError(f"Invalid calibration temperature in metadata: {temp}")
        self.temperature = temp

        tau = float(self.metadata.get("uncertainty_threshold", 0.75))
        if not np.isfinite(tau) or not (0.0 < tau <= 1.0):
            raise ValueError(f"Invalid uncertainty threshold in metadata: {tau}")
        self.uncertainty_threshold = tau

    @staticmethod
    def _encode_png_b64(img_rgb_uint8: np.ndarray) -> str:
        buf = io.BytesIO()
        Image.fromarray(img_rgb_uint8).save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    @staticmethod
    def _decode_to_rgb(raw_bytes: bytes) -> tuple[Image.Image, int, int, str]:
        """Safely decode raw bytes into an upright RGB PIL image."""
        try:
            with Image.open(io.BytesIO(raw_bytes)) as im:
                if im.width < 16 or im.height < 16:
                    raise ValueError(
                        f"Image dimensions too small ({im.width}x{im.height}); minimum 16x16."
                    )
                if im.width * im.height > MAX_IMAGE_PIXELS:
                    raise ValueError(
                        f"Image resolution too large ({im.width}x{im.height})."
                    )
                im.verify()
            with Image.open(io.BytesIO(raw_bytes)) as im2:
                transposed = ImageOps.exif_transpose(im2)
                if transposed is not None:
                    im2 = transposed
                orig_width, orig_height = im2.size
                orig_mode = im2.mode

                if orig_mode in {"I;16", "I;16L", "I;16B", "I", "F"}:
                    arr = np.asarray(im2, dtype=np.float32)
                    lo, hi = float(np.min(arr)), float(np.max(arr))
                    if hi > lo:
                        scaled = np.clip((arr - lo) / (hi - lo) * 255.0, 0.0, 255.0).astype(np.uint8)
                    else:
                        scaled = np.zeros_like(arr, dtype=np.uint8)
                    rgb_img = Image.fromarray(scaled, mode="L").convert("RGB")
                elif orig_mode in {"RGBA", "LA"} or (orig_mode == "P" and "transparency" in im2.info):
                    rgba = im2.convert("RGBA")
                    bg = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
                    rgb_img = Image.alpha_composite(bg, rgba).convert("RGB")
                else:
                    rgb_img = im2.convert("RGB")
                return rgb_img, orig_width, orig_height, orig_mode
        except (Image.DecompressionBombError, UnidentifiedImageError, OSError, ValueError) as exc:
            raise ValueError(f"Invalid or corrupted image file: {exc}") from exc

    def predict_bytes(self, raw_bytes: bytes) -> Dict[str, Any]:
        if not self.is_ready or self.model is None:
            raise RuntimeError("Inference model and calibrated metadata are not loaded.")

        t0 = time.perf_counter()
        file_sha = hashlib.sha256(raw_bytes).hexdigest()
        rgb_img, orig_width, orig_height, orig_mode = self._decode_to_rgb(raw_bytes)

        preview_sq = self._pad_sq(rgb_img).resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
        preview_uint8 = np.asarray(preview_sq, dtype=np.uint8)
        rgb_float = np.asarray(preview_sq, dtype=np.float32) / 255.0

        tensor_chw = self._eval_tf(rgb_img)
        if not isinstance(tensor_chw, torch.Tensor):
            raise TypeError("Expected preprocessing transform to return a torch.Tensor.")
        input_tensor = tensor_chw.unsqueeze(0).to(self.device)
        target_layer = get_target_layer(self.model, self.arch)

        with self._lock:
            try:
                with torch.inference_mode():
                    logits = self.model(input_tensor)
                    probs = F.softmax(logits / self.temperature, dim=1)[0].cpu().numpy()

                pred_idx = int(np.argmax(probs))
                pred_class = CLASSES[pred_idx]
                confidence = float(probs[pred_idx])
                is_uncertain = confidence < self.uncertainty_threshold
                if is_uncertain:
                    confidence_tier = "Low Confidence / Uncertain"
                elif confidence < 0.90:
                    confidence_tier = "Moderate Confidence — Verify"
                else:
                    confidence_tier = "High Confidence"

                # Enable gradients on cloned input so Grad-CAM runs with frozen model weights.
                cam_input = input_tensor.clone().detach().requires_grad_(True)
                with GradCAM(model=self.model, target_layers=[target_layer]) as cam:
                    grayscale_cam = cam(
                        input_tensor=cam_input,
                        targets=cast(Any, [ClassifierOutputTarget(pred_idx)]),
                    )[0]
                grayscale_cam = np.nan_to_num(grayscale_cam, nan=0.0, posinf=1.0, neginf=0.0)
                grayscale_cam = np.clip(grayscale_cam, 0.0, 1.0).astype(np.float32)
                cam_overlay = show_cam_on_image(rgb_float, grayscale_cam, use_rgb=True)
            finally:
                self.model.zero_grad(set_to_none=True)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "file_sha256_prefix": file_sha[:12],
            "predicted_class": pred_class,
            "confidence": round(confidence, 4),
            "confidence_tier": confidence_tier,
            "is_uncertain": is_uncertain,
            "uncertainty_threshold": self.uncertainty_threshold,
            "temperature": self.temperature,
            "probabilities": {cls: round(float(probs[i]), 4) for i, cls in enumerate(CLASSES)},
            "input_metadata": {
                "original_size": f"{orig_width}x{orig_height}",
                "original_mode": orig_mode,
                "processed_size": f"{IMAGE_SIZE}x{IMAGE_SIZE}",
            },
            "latency_ms": round(latency_ms, 2),
            "device": str(self.device),
            "model_arch": self.arch,
            "preview_image_b64": self._encode_png_b64(preview_uint8),
            "gradcam_overlay_b64": self._encode_png_b64(cam_overlay),
            "disclaimer": NON_CLINICAL_DISCLAIMER,
        }
