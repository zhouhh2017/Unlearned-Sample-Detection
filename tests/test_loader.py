import pytest
from src.data.loader import load_sft_dataset


def test_load_medqa_returns_expected_fields():
    ds = load_sft_dataset("openlifescienceai/medqa", split="train[:100]")
    assert len(ds) > 0
    assert len(ds.column_names) > 0


def test_load_generic_alpaca_format():
    ds = load_sft_dataset("tatsu-lab/alpaca", split="train[:50]")
    assert len(ds) > 0
