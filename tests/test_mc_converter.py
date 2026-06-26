import pytest
from src.data.mc_converter import convert_to_mc, MCSample


def test_convert_to_mc_returns_mc_sample():
    sample = {"prompt": "Explain what deep learning is.", "response": "Deep learning is a machine learning method based on neural networks."}
    mc = convert_to_mc(sample)
    assert isinstance(mc, MCSample)
    assert mc.correct_index >= 0
    assert len(mc.options) == 4
    assert mc.options[mc.correct_index] == sample["response"]


def test_convert_to_mc_distractors_are_different():
    sample = {"prompt": "What is Python?", "response": "A high-level programming language."}
    mc = convert_to_mc(sample, num_options=4)
    for i, opt in enumerate(mc.options):
        for j, other in enumerate(mc.options):
            if i != j:
                assert opt != other


def test_batch_conversion():
    samples = [
        {"prompt": "Q1", "response": "A1"},
        {"prompt": "Q2", "response": "A2"},
    ]
    results = [convert_to_mc(s) for s in samples]
    assert len(results) == 2
    assert all(isinstance(r, MCSample) for r in results)
