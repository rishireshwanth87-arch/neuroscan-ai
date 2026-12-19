# NeuroScan AI — Calibrated Brain MRI Classifier & Grad-CAM Workbench

> **Educational & Research Prototype Disclaimer:** NeuroScan AI is trained on public 2D T1-weighted contrast-enhanced MRI slices (BRISC 2025). It is **not clinically validated**, lacks patient/scanner metadata, and must **never** be used for medical diagnosis or clinical decision-making.

---

## Overview
NeuroScan AI classifies brain MRI slices into four categories—**Glioma**, **Meningioma**, **Pituitary Tumor**, and **No Tumor**—using two-stage ResNet18 transfer learning, validation-calibrated Temperature Scaling, and interactive Grad-CAM spatial saliency visualization.

### Key Engineering Highlights
- **Leakage-Audited Canonical Dataset (BRISC 2025 v2):** Audited all 6,000 classification images, identifying and removing `38` intra-train exact duplicates and `114` test leaks (`7` exact SHA-256, `94` decoded-pixel-identical re-encodings, `3` intra-test exact, and `10` visually verified adjacent-slice pairs), yielding **`4,962` train (`4,218` train / `744` val)** and **`886` canonical test** images (`0` corrupted). *Limitation: BRISC 2025 lacks patient IDs, so patient-independent splitting cannot be claimed.*
- **Calibrated Inference:** Post-hoc Temperature Scaling ($T = 0.5446$) fit strictly on validation logits reduced test ECE (15 bins) from `0.0419` to **`0.0062`** and test NLL from `0.0627` to **`0.0271`**.
- **Grad-CAM Sanity Verification:** All `747` tumor-positive test images matched 1-to-1 to BRISC segmentation masks (`0` missing). Grad-CAM shortcut-learning check (`mean_energy_in_mask = 0.0485`, `pointing_hit_rate = 0.1807`) confirms cranial-region focus while illustrating why coarse `7x7` `layer4` Grad-CAM is **not** pixel-level tumor segmentation.
- **Privacy-First Serving:** Uploaded MRI files are decoded and processed strictly in memory (`BytesIO`); SQLite stores only anonymized summary metadata (SHA-256 prefix, class, calibrated confidence, latency).

---

## Verified Benchmark Results (Canonical Test `n = 886`, Seed `42`)

| Model | Val Acc | Val Macro-F1 | Test Acc | Test Macro-F1 | Test OvR AUC | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|
| Simple CNN Baseline (`ep 6`) | `0.8051` | `0.8087` | `0.7856` | `0.7936` | `0.9584` | `387.30 MB` |
| **ResNet18 Transfer Learning (`ep 10`)** | **`0.9933`** | **`0.9932`** | **`0.9887`** | **`0.9893`** | **`0.9998`** | **`292.61 MB`** |

**ResNet18 Per-Class Test F1 (`n = 886`):** Glioma `0.9879` (`n=249`) · Meningioma `0.9763` (`n=208`) · Pituitary `0.9931` (`n=290`) · No Tumor `1.0000` (`n=139`).

---

## Architecture
- **Backend:** Python 3.13, PyTorch (`2.12.1+cu126` local / `+cpu` deploy), Torchvision, `pytorch-grad-cam`, Flask, Flask-CORS, SQLite.
- **Frontend:** React 19, Vite 6, `lucide-react` — featuring drag-and-drop / sample MRI loading, 4-stage pipeline status, calibrated confidence tiers, interactive Grad-CAM opacity slider & side-by-side view, SQLite history drawer, and live Model & Calibration transparency view.

---

## Local Development

### 1. Backend
```bash
cd backend
PYTHONPATH=. ../../.venvs/neuroscan-cu126/bin/python -m pytest -v
PYTHONPATH=. ../../.venvs/neuroscan-cu126/bin/python -m src.app
# Serves API on http://127.0.0.1:5050
```

### 2. Frontend
```bash
cd frontend
npm install
npm run dev
# Opens UI at http://127.0.0.1:5173 (proxies /api -> 127.0.0.1:5050)
```

---

## Free-Tier Deployment
1. **Backend (Hugging Face Spaces Docker or Render Free):**
   - Deploy `backend/` using `backend/Dockerfile` and CPU-only `backend/requirements-deploy.txt`.
   - Set `ALLOWED_ORIGINS=https://your-frontend-domain.vercel.app`.
2. **Frontend (Vercel / Netlify):**
   - Deploy `frontend/` (`npm run build` -> `dist/`), setting `VITE_API_URL` to your deployed backend URL (see `frontend/.env.example`).
