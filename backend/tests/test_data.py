"""Dataset integrity, canonical v2 counts, leakage, and mask correspondence tests."""

from __future__ import annotations

import pandas as pd

from src.config import (
    CANONICAL_MANIFEST_V2,
    CLASSES,
    EXPECTED_TEST_CANONICAL,
    EXPECTED_TRAIN_RETAINED,
    EXPECTED_TRAIN_SPLIT,
    EXPECTED_VAL_SPLIT,
)
from src.data import BriscDataset, compute_class_weights, get_transforms, load_canonical_splits
from src.evaluate import verify_mask_correspondence


def test_canonical_manifest_counts_and_exclusions():
    df = pd.read_csv(CANONICAL_MANIFEST_V2)
    retained = df[df["hygiene_status"] == "retain"]
    excluded = df[df["hygiene_status"] == "exclude"]

    tr = retained[retained["split"] == "train"]
    te = retained[retained["split"] == "test"]
    assert len(tr) == EXPECTED_TRAIN_RETAINED
    assert len(te) == EXPECTED_TEST_CANONICAL

    test_counts = te["class"].value_counts().to_dict()
    assert test_counts == {
        "glioma": 249,
        "meningioma": 208,
        "pituitary": 290,
        "no_tumor": 139,
    }
    adj = excluded[excluded["hygiene_reason"] == "exclude_cross_split_adjacent_slice"]
    assert len(adj) == 10


def test_stratified_splits_and_zero_leakage():
    train_df, val_df, test_df = load_canonical_splits()
    assert len(train_df) == EXPECTED_TRAIN_SPLIT
    assert len(val_df) == EXPECTED_VAL_SPLIT
    assert len(test_df) == EXPECTED_TEST_CANONICAL

    for col in ["rel_path", "file_sha256", "decoded_gray_sha256"]:
        assert not (set(train_df[col]) & set(val_df[col]))
        assert not (set(train_df[col]) & set(test_df[col]))
        assert not (set(val_df[col]) & set(test_df[col]))


def test_class_weights_and_dataset_decoding():
    train_df, val_df, test_df = load_canonical_splits()
    weights = compute_class_weights(train_df)
    assert weights.shape == (len(CLASSES),)
    assert (weights > 0).all()

    train_tf, eval_tf = get_transforms(224)
    ds = BriscDataset(val_df.head(4), transform=eval_tf)
    x, y, meta = ds[0]
    assert x.shape == (3, 224, 224)
    assert 0 <= y < len(CLASSES)
    assert "rel_path" in meta

    ds_tr = BriscDataset(train_df.head(4), transform=train_tf)
    x_tr, _, _ = ds_tr[0]
    assert x_tr.shape == (3, 224, 224)

    mask_check = verify_mask_correspondence(test_df)
    assert mask_check["verified_tumor_masks"] == 747
    assert mask_check["verified_no_tumor_without_mask"] == 139
    assert mask_check["missing_masks"] == 0
    assert mask_check["dimension_mismatches"] == 0
