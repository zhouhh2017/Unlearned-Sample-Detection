import pytest
import torch
from src.config import ILPConfig
from src.data.mc_converter import convert_to_mc, MCSample
from src.detection.evaluator import evaluate_mc, format_mc_prompt, parse_mc_answer
from src.detection.robust_detector import compute_pass_at_n, compute_bon, detect_unlearned, select_top_k_severe
from src.detection.knowledge_probing import compute_knowledge_existence
from src.diagnosis.js_divergence import js_divergence
from src.diagnosis.classifier import classify_unlearned_sample, UnlearnedCategory
from src.diagnosis.openie_extractor import extract_triplets_from_text
from src.mitigation.dynamic_resampler import DynamicResampler
from src.mitigation.epoch_increment import EpochIncrementStrategy


def test_full_pipeline_smoke():
    config = ILPConfig.from_yaml("configs/default.yaml")
    assert config.detection.unlearned_threshold == 0.2
    assert config.probing.knowledge_exist_threshold == 0.8

    sample = {"prompt": "What is deep learning?", "response": "A machine learning method based on neural networks."}

    mc = convert_to_mc(sample, num_options=4)
    assert isinstance(mc, MCSample)
    assert len(mc.options) == 4
    assert mc.options[mc.correct_index] == sample["response"]

    prompt = format_mc_prompt(mc.prompt, mc.options)
    assert "A)" in prompt

    answer_idx = parse_mc_answer("A", 4)
    assert answer_idx == 0

    preds = [{"selected": mc.correct_index, "correct": mc.correct_index, "confidence": 0.9}]
    assert evaluate_mc(preds) == 1.0

    assert compute_pass_at_n(5, 1) == 0.2
    assert compute_pass_at_n(5, 5) == 1.0

    bon = compute_bon(preds)
    assert bon == 1

    results = [{"pass_at_5": 0.0, "bon_5": 0}, {"pass_at_5": 0.6, "bon_5": 1}]
    unlearned = detect_unlearned(results, threshold=0.2)
    assert 0 in unlearned
    assert 1 not in unlearned

    top_k = select_top_k_severe(results, k=1)
    assert top_k == [0]

    p_exist = compute_knowledge_existence(0.9, threshold=0.8)
    assert p_exist == 1
    p_exist_low = compute_knowledge_existence(0.5, threshold=0.8)
    assert p_exist_low == 0

    p = torch.tensor([0.5, 0.3, 0.1, 0.1])
    d = js_divergence(p, p)
    assert d == pytest.approx(0.0, abs=1e-5)

    cat = classify_unlearned_sample(p_exist=0, js_div=0.1, has_conflict=False, position="middle", pass_at_n=0.0)
    assert cat == UnlearnedCategory.BASE_MODEL_LIMITATION

    cat_conflict = classify_unlearned_sample(p_exist=1, js_div=0.5, has_conflict=False, position="middle", pass_at_n=0.0)
    assert cat_conflict == UnlearnedCategory.SFT_BASE_CONFLICT

    cat_internal = classify_unlearned_sample(p_exist=1, js_div=0.1, has_conflict=True, position="middle", pass_at_n=0.0)
    assert cat_internal == UnlearnedCategory.INTERNAL_SFT_CONFLICT

    triplets = extract_triplets_from_text("Deep learning is a machine learning method")
    assert isinstance(triplets, list)

    resampler = DynamicResampler(interval=100, drop_threshold=0.05, num_subsets=2)
    resampler.update_accuracy(0, 0, 0.80)
    resampler.update_accuracy(0, 100, 0.74)
    assert resampler.check_resample(0, 100) is True

    epoch_strategy = EpochIncrementStrategy(delta=0.01)
    epoch_strategy.update(1, 0.60)
    epoch_strategy.update(2, 0.65)
    assert epoch_strategy.should_stop() is False
    epoch_strategy.update(3, 0.63)
    assert epoch_strategy.should_stop() is True


if __name__ == "__main__":
    test_full_pipeline_smoke()
    print("All integration tests passed!")
