import pytest
from src.detection.evaluator import evaluate_mc, format_mc_prompt, parse_mc_answer


def test_evaluate_mc_correct_selection():
    predictions = [
        {"selected": 0, "correct": 0, "confidence": 0.9},
        {"selected": 1, "correct": 1, "confidence": 0.8},
        {"selected": 2, "correct": 2, "confidence": 0.7},
    ]
    acc = evaluate_mc(predictions)
    assert acc == 1.0


def test_evaluate_mc_partial():
    predictions = [
        {"selected": 0, "correct": 0, "confidence": 0.9},
        {"selected": 1, "correct": 2, "confidence": 0.6},
    ]
    acc = evaluate_mc(predictions)
    assert acc == 0.5


def test_format_mc_prompt():
    result = format_mc_prompt("What is X?", ["Option A", "Option B", "Option C"])
    assert "A) Option A" in result
    assert "Answer with the letter" in result


def test_parse_mc_answer():
    assert parse_mc_answer("A", 4) == 0
    assert parse_mc_answer("B", 4) == 1
    assert parse_mc_answer("The answer is C", 4) == 2
    assert parse_mc_answer("X", 4) == -1
