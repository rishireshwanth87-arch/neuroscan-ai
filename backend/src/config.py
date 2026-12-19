"""Central configuration for NeuroScan AI backend."""

from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_ROOT.parent
WORKSPACE_ROOT = PROJECT_ROOT.parent

RESOURCES_ROOT = WORKSPACE_ROOT / "ML_PROJECT_RESOURCES" / "NEUROSCAN_AI"
BRISC_ROOT = RESOURCES_ROOT / "datasets" / "brisc2025"
BRISC_EXTRACTED_ROOT = BRISC_ROOT / "extracted" / "brisc2025"
BRISC_CLASSIFICATION_ROOT = BRISC_EXTRACTED_ROOT / "classification_task"
BRISC_OFFICIAL_MANIFEST = BRISC_ROOT / "manifest.csv"
CANONICAL_MANIFEST_V2 = RESOURCES_ROOT / "references" / "brisc2025_canonical_manifest_v2.csv"

ARTIFACTS_DIR = BACKEND_ROOT / "artifacts"
SAMPLES_DIR = ARTIFACTS_DIR / "samples"
HISTORY_DB_PATH = ARTIFACTS_DIR / "history.db"

CLASSES = ["glioma", "meningioma", "pituitary", "no_tumor"]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASSES)}
IDX_TO_CLASS = {idx: name for idx, name in enumerate(CLASSES)}

SEED = 42
IMAGE_SIZE = 224
BATCH_SIZE = 16
VAL_SIZE = 744
EXPECTED_TRAIN_RETAINED = 4962
EXPECTED_TRAIN_SPLIT = 4218
EXPECTED_VAL_SPLIT = 744
EXPECTED_TEST_CANONICAL = 886

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}

NON_CLINICAL_DISCLAIMER = (
    "Educational and research prototype only. Not clinically validated and not "
    "intended for medical diagnosis or treatment decisions."
)
