import pytest
from src.diagnosis.classifier import classify_unlearned_sample, UnlearnedCategory


def test_classify_base_model_limitation():
    result = classify_unlearned_sample(p_exist=0, js_div=0.1, has_conflict=False, position="middle", pass_at_n=0.0)
    assert result == UnlearnedCategory.BASE_MODEL_LIMITATION


def test_classify_sft_base_conflict():
    result = classify_unlearned_sample(p_exist=1, js_div=0.5, has_conflict=False, position="middle", pass_at_n=0.0)
    assert result == UnlearnedCategory.SFT_BASE_CONFLICT


def test_classify_internal_conflict():
    result = classify_unlearned_sample(p_exist=1, js_div=0.1, has_conflict=True, position="middle", pass_at_n=0.0)
    assert result == UnlearnedCategory.INTERNAL_SFT_CONFLICT


def test_classify_left_side_forgetting():
    result = classify_unlearned_sample(p_exist=1, js_div=0.1, has_conflict=False, position="early", pass_at_n=0.1)
    assert result == UnlearnedCategory.LEFT_SIDE_FORGETTING


def test_classify_insufficient_training():
    result = classify_unlearned_sample(p_exist=1, js_div=0.05, has_conflict=False, position="middle", pass_at_n=0.15)
    assert result == UnlearnedCategory.INSUFFICIENT_TRAINING


def test_priority_base_over_conflict():
    result = classify_unlearned_sample(p_exist=0, js_div=0.5, has_conflict=True, position="early", pass_at_n=0.0)
    assert result == UnlearnedCategory.BASE_MODEL_LIMITATION
