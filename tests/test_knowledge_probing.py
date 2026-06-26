import pytest
import torch
from src.detection.knowledge_probing import compute_knowledge_existence, probe_base_model
from src.diagnosis.js_divergence import js_divergence


def test_js_divergence_identical():
    p = torch.tensor([0.25, 0.25, 0.25, 0.25])
    assert js_divergence(p, p) == pytest.approx(0.0, abs=1e-6)


def test_js_divergence_different():
    p = torch.tensor([0.9, 0.05, 0.03, 0.02])
    q = torch.tensor([0.1, 0.3, 0.3, 0.3])
    d = js_divergence(p, q)
    assert d > 0.0
    assert d < 1.0


def test_knowledge_existence_above_threshold():
    result = compute_knowledge_existence(accuracy=0.9, threshold=0.8)
    assert result == 1


def test_knowledge_existence_below_threshold():
    result = compute_knowledge_existence(accuracy=0.5, threshold=0.8)
    assert result == 0


def test_knowledge_existence_at_threshold():
    result = compute_knowledge_existence(accuracy=0.8, threshold=0.8)
    assert result == 0


def test_compute_js_between_models():
    from src.detection.knowledge_probing import compute_js_between_models
    p = torch.tensor([0.5, 0.3, 0.1, 0.1])
    q = torch.tensor([0.2, 0.2, 0.3, 0.3])
    d = compute_js_between_models(p, q)
    assert d > 0.0
