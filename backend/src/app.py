"""Flask REST API for NeuroScan AI MRI classification and Grad-CAM explainability."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from werkzeug.exceptions import RequestEntityTooLarge

from .config import (
    ALLOWED_EXTENSIONS,
    CLASSES,
    MAX_UPLOAD_BYTES,
    NON_CLINICAL_DISCLAIMER,
    SAMPLES_DIR,
)
from .history_db import HistoryStore
from .inference import NeuroScanInferenceService


def create_app(
    inference_service: Optional[NeuroScanInferenceService] = None,
    history_store: Optional[HistoryStore] = None,
) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
    raw_origins = os.environ.get("ALLOWED_ORIGINS", "*").strip()
    origins = "*" if raw_origins == "*" else [o.strip() for o in raw_origins.split(",") if o.strip()]
    CORS(app, resources={r"/api/*": {"origins": origins}})

    @app.after_request
    def add_security_headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        return response

    service = inference_service if inference_service is not None else NeuroScanInferenceService()
    history = history_store if history_store is not None else HistoryStore()

    @app.errorhandler(RequestEntityTooLarge)
    def handle_too_large(_err: RequestEntityTooLarge):
        return jsonify({"error": f"File exceeds maximum allowed size ({MAX_UPLOAD_BYTES // (1024 * 1024)} MB)."}), 413

    @app.get("/api/health")
    def health():
        return jsonify({
            "status": "ok",
            "model_loaded": service.is_ready,
            "device": str(service.device),
            "classes": CLASSES,
        }), 200

    @app.get("/api/model-info")
    def model_info():
        if not service.is_ready:
            return jsonify({
                "model_loaded": False,
                "disclaimer": NON_CLINICAL_DISCLAIMER,
                "error": "Model artifacts not yet trained or loaded.",
            }), 503
        return jsonify({
            "model_loaded": True,
            **service.metadata,
            "evaluation": service.evaluation_summary,
        }), 200

    @app.post("/api/predict")
    def predict():
        if not service.is_ready:
            return jsonify({"error": "Model not loaded. Train and evaluate model first."}), 503
        if "file" not in request.files:
            return jsonify({"error": "Missing multipart 'file' field."}), 400
        file_obj = request.files["file"]
        filename = (file_obj.filename or "").strip()
        if not filename:
            return jsonify({"error": "Empty filename."}), 400
        ext = Path(filename).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            return jsonify({"error": f"Unsupported file extension '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}"}), 400

        raw = file_obj.read()
        if not raw:
            return jsonify({"error": "Uploaded file is empty."}), 400

        cam_method = request.form.get("cam_method", "gradcam")
        cam_layer = request.form.get("cam_layer", "layer4")
        skip_history = request.form.get("skip_history", "0") == "1"

        try:
            result = service.predict_bytes(raw, cam_method=cam_method, cam_layer=cam_layer)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        if not skip_history:
            record_id = history.add_record(
                file_sha256_prefix=result["file_sha256_prefix"],
                predicted_class=result["predicted_class"],
                confidence=result["confidence"],
                is_uncertain=result["is_uncertain"],
                latency_ms=result["latency_ms"],
                model_arch=result["model_arch"],
            )
            result["history_id"] = record_id
        return jsonify(result), 200

    @app.get("/api/history")
    def get_history():
        return jsonify({"items": history.list_records(limit=50)}), 200

    @app.delete("/api/history/<int:record_id>")
    def delete_history(record_id: int):
        deleted = history.delete_record(record_id)
        if not deleted:
            return jsonify({"error": "Record not found."}), 404
        return jsonify({"deleted": True, "id": record_id}), 200

    @app.get("/api/samples")
    def list_samples():
        sample_labels = {
            "glioma_sample.jpg": {"label": "Glioma", "plane": "Axial T1-CE", "id": "test_00001"},
            "meningioma_sample.jpg": {"label": "Meningioma", "plane": "Axial T1-CE", "id": "test_00256"},
            "pituitary_sample.jpg": {"label": "Pituitary", "plane": "Axial T1-CE", "id": "test_00701"},
            "no_tumor_sample.jpg": {"label": "No Tumor", "plane": "Axial T1-CE", "id": "test_00561"},
        }
        items = []
        if SAMPLES_DIR.is_dir():
            for p in sorted(SAMPLES_DIR.iterdir()):
                if p.is_file() and p.suffix.lower() in ALLOWED_EXTENSIONS:
                    meta = sample_labels.get(p.name, {"label": p.stem, "plane": "T1-CE", "id": p.stem})
                    items.append({
                        "filename": p.name,
                        "label": meta["label"],
                        "plane": meta["plane"],
                        "sample_id": meta["id"],
                        "url": f"/api/samples/{p.name}",
                    })
        return jsonify({"samples": items}), 200

    @app.get("/api/samples/<path:filename>")
    def get_sample(filename: str):
        safe_name = Path(filename).name
        if not (SAMPLES_DIR / safe_name).is_file():
            return jsonify({"error": "Sample not found."}), 404
        return send_from_directory(SAMPLES_DIR, safe_name)

    return app


if __name__ == "__main__":
    app = create_app()
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5050"))
    app.run(host=host, port=port, debug=False)
