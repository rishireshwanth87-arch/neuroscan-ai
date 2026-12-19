"""Model architecture, forward pass, and calibration helper tests."""

from __future__ import annotations

import numpy as np
import torch

from src.evaluate import apply_temperature, compute_ece, fit_temperature, select_uncertainty_threshold
from src.models import build_model, get_target_layer, set_resnet_trainable_stage


def test_simple_cnn_forward_and_target_layer():
    model = build_model("simple_cnn", num_classes=4, pretrained=False)
    x = torch.randn(2, 3, 224, 224)
    out = model(x)
    assert out.shape == (2, 4)
    assert get_target_layer(model, "simple_cnn") is not None


def test_resnet18_stages_and_forward():
    model = build_model("resnet18", num_classes=4, pretrained=False)
    set_resnet_trainable_stage(model, "head")
    trainable_head = [n for n, p in model.named_parameters() if p.requires_grad]
    assert all(n.startswith("fc.") for n in trainable_head)

    set_resnet_trainable_stage(model, "finetune")
    trainable_ft = [n for n, p in model.named_parameters() if p.requires_grad]
    assert any(n.startswith("layer3.") for n in trainable_ft)
    assert any(n.startswith("layer4.") for n in trainable_ft)
    assert not any(n.startswith("layer1.") for n in trainable_ft)

    x = torch.randn(2, 3, 224, 224)
    out = model(x)
    assert out.shape == (2, 4)
    assert get_target_layer(model, "resnet18") is not None


def test_temperature_scaling_and_threshold_selection():
    rng = np.random.default_rng(42)
    labels = rng.integers(0, 4, size=100)
    logits = rng.normal(0.0, 2.0, size=(100, 4))
    for i, y in enumerate(labels):
        logits[i, y] += 3.5

    temp = fit_temperature(logits, labels)
    assert 0.05 <= temp <= 10.0
    probs = apply_temperature(logits, temp)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    ece = compute_ece(probs, labels)
    assert 0.0 <= ece <= 1.0

    tau, rule, curve = select_uncertainty_threshold(probs, labels)
    assert 0.50 <= tau <= 0.95
    assert len(rule) > 0
    assert len(curve) == 46
