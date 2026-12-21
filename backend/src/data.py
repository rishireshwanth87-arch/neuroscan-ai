"""Dataset loading, stratified splitting, integrity checks, and transforms."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Dict, Tuple

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms

if TYPE_CHECKING:
    import pandas as pd

from .config import (
    BRISC_CLASSIFICATION_ROOT,
    BRISC_EXTRACTED_ROOT,
    CANONICAL_MANIFEST_V2,
    CLASS_TO_IDX,
    CLASSES,
    EXPECTED_TEST_CANONICAL,
    EXPECTED_TRAIN_RETAINED,
    EXPECTED_TRAIN_SPLIT,
    EXPECTED_VAL_SPLIT,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    SEED,
    VAL_SIZE,
)


class PadToSquare:
    """Pad a PIL image symmetrically to a square without distorting anatomy."""

    def __init__(self, fill: int = 0) -> None:
        self.fill = fill

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        if w == h:
            return img
        side = max(w, h)
        pad_left = (side - w) // 2
        pad_right = side - w - pad_left
        pad_top = (side - h) // 2
        pad_bottom = side - h - pad_top
        return ImageOps.expand(img, border=(pad_left, pad_top, pad_right, pad_bottom), fill=self.fill)


def get_transforms(image_size: int = IMAGE_SIZE) -> Tuple[transforms.Compose, transforms.Compose]:
    """Return (train_transform, eval_transform) with train-only augmentations."""
    train_tf = transforms.Compose([
        PadToSquare(fill=0),
        transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    eval_tf = transforms.Compose([
        PadToSquare(fill=0),
        transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return train_tf, eval_tf


def load_canonical_splits(
    manifest_path: Path = CANONICAL_MANIFEST_V2,
    val_size: int = VAL_SIZE,
    seed: int = SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load canonical v2 manifest and create deterministic stratified 85/15 train/val splits."""
    import pandas as pd
    from sklearn.model_selection import train_test_split

    df = pd.read_csv(manifest_path)
    retained = df[df["hygiene_status"] == "retain"].copy()

    train_pool = retained[retained["split"] == "train"].reset_index(drop=True)
    test_df = retained[retained["split"] == "test"].reset_index(drop=True)

    if len(train_pool) != EXPECTED_TRAIN_RETAINED:
        raise ValueError(f"Expected {EXPECTED_TRAIN_RETAINED} retained train rows, got {len(train_pool)}")
    if len(test_df) != EXPECTED_TEST_CANONICAL:
        raise ValueError(f"Expected {EXPECTED_TEST_CANONICAL} canonical test rows, got {len(test_df)}")

    strat_key = train_pool["class"] + "_" + train_pool["plane"]
    train_df, val_df = train_test_split(
        train_pool,
        test_size=val_size,
        random_state=seed,
        stratify=strat_key,
    )
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)

    if len(train_df) != EXPECTED_TRAIN_SPLIT or len(val_df) != EXPECTED_VAL_SPLIT:
        raise ValueError(
            f"Unexpected train/val split sizes: {len(train_df)}/{len(val_df)} "
            f"(expected {EXPECTED_TRAIN_SPLIT}/{EXPECTED_VAL_SPLIT})"
        )

    verify_split_integrity(train_df, val_df, test_df)
    return train_df, val_df, test_df


def verify_split_integrity(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    classification_root: Path = BRISC_CLASSIFICATION_ROOT,
) -> None:
    """Assert zero path, file SHA-256, or decoded-pixel SHA-256 overlap across splits."""
    splits = {"train": train_df, "val": val_df, "test": test_df}
    names = list(splits.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a_name, b_name = names[i], names[j]
            a_df, b_df = splits[a_name], splits[b_name]
            for col in ["rel_path", "file_sha256", "decoded_gray_sha256"]:
                overlap = set(a_df[col]) & set(b_df[col])
                if overlap:
                    raise AssertionError(
                        f"Data leakage detected between {a_name} and {b_name} on {col}: {len(overlap)} overlaps"
                    )

    for split_name, sdf in splits.items():
        missing = [p for p in sdf["rel_path"] if not (classification_root / p).is_file()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} missing files in {split_name}: {missing[:3]}")


def compute_class_weights(train_df: pd.DataFrame) -> torch.Tensor:
    """Compute inverse-frequency balanced class weights strictly from the training split."""
    counts = np.array([int((train_df["class"] == cls).sum()) for cls in CLASSES], dtype=np.float64)
    if np.any(counts == 0):
        raise ValueError(f"Zero-count class in train_df: {counts}")
    total = counts.sum()
    weights = total / (len(CLASSES) * counts)
    return torch.tensor(weights, dtype=torch.float32)


class BriscDataset(Dataset):
    """PyTorch Dataset for BRISC 2025 classification images."""

    def __init__(
        self,
        df: pd.DataFrame,
        transform: transforms.Compose | None = None,
        classification_root: Path = BRISC_CLASSIFICATION_ROOT,
        extracted_root: Path = BRISC_EXTRACTED_ROOT,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.classification_root = Path(classification_root)
        self.extracted_root = Path(extracted_root)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, Dict[str, str]]:
        import pandas as pd

        row = self.df.iloc[idx]
        img_path = self.classification_root / str(row["rel_path"])
        with Image.open(img_path) as im:
            img = im.convert("RGB")
        if self.transform is not None:
            tensor = self.transform(img)
        else:
            tensor = transforms.ToTensor()(img)
        label = CLASS_TO_IDX[str(row["class"])]
        meta = {
            "rel_path": str(row["rel_path"]),
            "plane": str(row["plane"]),
            "class_name": str(row["class"]),
            "mask_rel_path": str(row["mask_rel_path"]) if pd.notna(row["mask_rel_path"]) else "",
        }
        return tensor, label, meta
