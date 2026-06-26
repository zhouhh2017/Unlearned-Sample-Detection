import pytest
from src.detection.robust_detector import compute_pass_at_n, compute_bon, detect_unlearned, select_top_k_severe


def test_compute_pass_at_n_all_correct():
    assert compute_pass_at_n(5, 5) == 1.0


def test_compute_pass_at_n_none_correct():
    assert compute_pass_at_n(5, 0) == 0.0


def test_compute_pass_at_n_partial():
    assert compute_pass_at_n(5, 2) == 0.4


def test_compute_bon_selects_best():
    results = [
        {"selected": 0, "correct": 1, "confidence": 0.3},
        {"selected": 1, "correct": 1, "confidence": 0.9},
        {"selected": 0, "correct": 1, "confidence": 0.2},
    ]
    assert compute_bon(results) == 1


def test_detect_unlearned_below_threshold():
    sample_results = [
        {"pass_at_5": 0.0, "bon_5": 0},
        {"pass_at_5": 0.2, "bon_5": 1},
        {"pass_at_5": 0.8, "bon_5": 1},
    ]
    unlearned = detect_unlearned(sample_results, threshold=0.2)
    assert 0 in unlearned
    assert 2 not in unlearned


def test_select_top_k():
    results = [
        {"pass_at_5": 0.5},
        {"pass_at_5": 0.1},
        {"pass_at_5": 0.8},
    ]
    top = select_top_k_severe(results, k=2)
    assert top == [1, 0]
