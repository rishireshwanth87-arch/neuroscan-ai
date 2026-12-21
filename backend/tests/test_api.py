"""Flask API endpoint, validation, Grad-CAM inference, samples, and history tests."""

from __future__ import annotations

import io
import json
from pathlib import Path

# pyrefly: ignore[missing-import]
import torch
from PIL import Image

from src.app import create_app
from src.config import CLASSES
from src.history_db import HistoryStore
from src.inference import NeuroScanInferenceService
from src.models import build_model


def _build_temp_service(tmp_path: Path) -> NeuroScanInferenceService:
    ckpt_path = tmp_path / "simple_cnn_best.pt"
    meta_path = tmp_path / "model_metadata.json"
    eval_path = tmp_path / "evaluation_report.json"
    model = build_model("simple_cnn", num_classes=len(CLASSES), pretrained=False)
    torch.save({"arch": "simple_cnn", "classes": CLASSES, "model_state_dict": model.state_dict()}, ckpt_path)
    meta_path.write_text(json.dumps({
        "model_arch": "simple_cnn",
        "temperature": 1.2,
        "uncertainty_threshold": 0.72,
        "disclaimer": "Educational prototype only.",
    }))
    eval_path.write_text(json.dumps({
        "canonical_test_count": 886,
        "test_metrics": {"accuracy": 0.9887, "macro_f1": 0.9893},
    }))
    return NeuroScanInferenceService(
        ckpt_path=ckpt_path,
        metadata_path=meta_path,
        evaluation_report_path=eval_path,
    )


def test_api_unloaded_returns_503(tmp_path: Path):
    svc = NeuroScanInferenceService(
        ckpt_path=tmp_path / "missing.pt",
        metadata_path=tmp_path / "missing.json",
        evaluation_report_path=tmp_path / "missing_eval.json",
    )
    hist = HistoryStore(db_path=tmp_path / "hist.db")
    client = create_app(inference_service=svc, history_store=hist).test_client()

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.get_json()["model_loaded"] is False
    assert client.get("/api/model-info").status_code == 503


def test_api_samples_listing(tmp_path: Path):
    svc = _build_temp_service(tmp_path)
    hist = HistoryStore(db_path=tmp_path / "hist.db")
    client = create_app(inference_service=svc, history_store=hist).test_client()

    r = client.get("/api/samples")
    assert r.status_code == 200
    samples = r.get_json()["samples"]
    assert len(samples) == 4
    first_url = samples[0]["url"]
    assert client.get(first_url).status_code == 200


def test_api_predict_gradcam_history_and_errors(tmp_path: Path):
    svc = _build_temp_service(tmp_path)
    hist = HistoryStore(db_path=tmp_path / "hist.db")
    app = create_app(inference_service=svc, history_store=hist)
    client = app.test_client()

    assert client.get("/api/health").get_json()["model_loaded"] is True
    info_resp = client.get("/api/model-info")
    assert info_resp.status_code == 200
    assert info_resp.get_json()["evaluation"]["canonical_test_count"] == 886

    # Invalid extension
    r_bad_ext = client.post("/api/predict", data={"file": (io.BytesIO(b"abc"), "scan.txt")}, content_type="multipart/form-data")
    assert r_bad_ext.status_code == 400

    # Corrupted image bytes
    r_corrupt = client.post("/api/predict", data={"file": (io.BytesIO(b"notanimage"), "scan.jpg")}, content_type="multipart/form-data")
    assert r_corrupt.status_code == 400

    # Too-small image (<16x16)
    tiny_buf = io.BytesIO()
    Image.new("RGB", (8, 8), color=(50, 50, 50)).save(tiny_buf, format="PNG")
    tiny_buf.seek(0)
    r_tiny = client.post("/api/predict", data={"file": (tiny_buf, "tiny.png")}, content_type="multipart/form-data")
    assert r_tiny.status_code == 400

    # Oversized payload returns 413
    app.config["MAX_CONTENT_LENGTH"] = 256
    big_buf = io.BytesIO(b"x" * 1024)
    r_big = client.post("/api/predict", data={"file": (big_buf, "big.png")}, content_type="multipart/form-data")
    assert r_big.status_code == 413
    app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

    # Valid synthetic image
    buf = io.BytesIO()
    Image.new("RGB", (128, 128), color=(90, 90, 90)).save(buf, format="PNG")
    buf.seek(0)
    r_ok = client.post("/api/predict", data={"file": (buf, "mri_test.png")}, content_type="multipart/form-data")
    assert r_ok.status_code == 200
    data = r_ok.get_json()
    assert data["predicted_class"] in CLASSES
    assert data["uncertainty_threshold"] == 0.72
    assert data["confidence_tier"] in {"Low Confidence / Uncertain", "Moderate Confidence — Verify", "High Confidence"}
    assert data["input_metadata"]["original_size"] == "128x128"
    assert data["gradcam_overlay_b64"].startswith("data:image/png;base64,")
    assert "Educational" in data["disclaimer"]

    # History CRUD
    r_hist = client.get("/api/history")
    assert r_hist.status_code == 200
    items = r_hist.get_json()["items"]
    assert len(items) == 1
    rec_id = items[0]["id"]
    assert client.delete(f"/api/history/{rec_id}").status_code == 200
    assert len(client.get("/api/history").get_json()["items"]) == 0


def test_inference_edge_cases_and_no_grad_leak(tmp_path: Path):
    import numpy as np

    svc = _build_temp_service(tmp_path)

    # 1. Flat black image should not produce NaN in Grad-CAM overlay
    flat_buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(0, 0, 0)).save(flat_buf, format="PNG")
    res_flat = svc.predict_bytes(flat_buf.getvalue())
    assert res_flat["gradcam_overlay_b64"].startswith("data:image/png;base64,")

    # 2. 16-bit grayscale PNG preserves full dynamic range instead of clipping >255
    arr16 = np.linspace(0, 4095, 64 * 64, dtype=np.uint16).reshape(64, 64)
    buf16 = io.BytesIO()
    Image.fromarray(arr16).save(buf16, format="PNG")
    res16 = svc.predict_bytes(buf16.getvalue())
    assert res16["input_metadata"]["original_mode"] == "I;16"

    # 3. RGBA transparent PNG converts cleanly
    buf_rgba = io.BytesIO()
    Image.new("RGBA", (64, 64), color=(120, 120, 120, 128)).save(buf_rgba, format="PNG")
    res_rgba = svc.predict_bytes(buf_rgba.getvalue())
    assert res_rgba["input_metadata"]["original_mode"] == "RGBA"

    # 4. Model parameters remain frozen and retain zero .grad buffers after inference
    model = svc.model
    assert model is not None
    assert all(not p.requires_grad for p in model.parameters())
    assert all(p.grad is None for p in model.parameters())


def test_security_headers_and_cors_config(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ALLOWED_ORIGINS", "https://neuroscan.vercel.app")
    svc = _build_temp_service(tmp_path)
    hist = HistoryStore(db_path=tmp_path / "hist.db")
    client = create_app(inference_service=svc, history_store=hist).test_client()

    resp = client.get("/api/health", headers={"Origin": "https://neuroscan.vercel.app"})
    assert resp.status_code == 200
    assert resp.headers.get("X-Content-Type-Options") == "nosniff"
    assert resp.headers.get("X-Frame-Options") == "DENY"
    assert resp.headers.get("Referrer-Policy") == "no-referrer"
    assert resp.headers.get("Access-Control-Allow-Origin") == "https://neuroscan.vercel.app"


def test_ood_check_and_cam_toggles(tmp_path: Path):
    svc = _build_temp_service(tmp_path)
    hist = HistoryStore(db_path=tmp_path / "hist.db")
    client = create_app(inference_service=svc, history_store=hist).test_client()

    # Saturated RGB image should trigger OOD modality warning
    color_buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(255, 40, 20)).save(color_buf, format="PNG")
    res_color = client.post(
        "/api/predict",
        data={
            "file": (io.BytesIO(color_buf.getvalue()), "color_photo.png"),
            "cam_method": "gradcam++",
            "cam_layer": "layer3",
        },
        content_type="multipart/form-data",
    )
    assert res_color.status_code == 200
    data = res_color.get_json()
    assert data["is_ood_suspect"] is True
    assert data["modality_check"]["is_grayscale_like"] is False
    assert data["cam_method"] == "gradcam++"
    assert data["cam_layer"] == "layer3"
    assert data["cam_grid_size"] == "14x14"
    assert data["gradcam_overlay_b64"].startswith("data:image/png;base64,")
    assert len(hist.list_records()) == 1

    # Regenerating CAM with skip_history=1 should not insert a duplicate history row
    res_skip = client.post(
        "/api/predict",
        data={
            "file": (io.BytesIO(color_buf.getvalue()), "color_photo.png"),
            "cam_method": "gradcam",
            "cam_layer": "layer4",
            "skip_history": "1",
        },
        content_type="multipart/form-data",
    )
    assert res_skip.status_code == 200
    assert len(hist.list_records()) == 1

    # Invalid cam_method returns 400
    res_bad = client.post(
        "/api/predict",
        data={
            "file": (io.BytesIO(color_buf.getvalue()), "color_photo.png"),
            "cam_method": "invalid_cam",
        },
        content_type="multipart/form-data",
    )
    assert res_bad.status_code == 400

