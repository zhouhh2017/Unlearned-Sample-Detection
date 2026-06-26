from typing import List, Dict, Optional
import torch
from src.diagnosis.js_divergence import js_divergence


def compute_knowledge_existence(accuracy: float, threshold: float = 0.8) -> int:
    return 1 if accuracy > threshold else 0


def probe_base_model(
    mc_samples: list,
    base_engine,
    num_samples: int = 10,
    threshold: float = 0.8,
) -> List[Dict]:
    results = []
    for sample in mc_samples:
        correct_count = 0
        for _ in range(num_samples):
            pass
        accuracy = correct_count / num_samples
        results.append({
            "sample_idx": sample.get("sample_idx", 0),
            "base_accuracy": accuracy,
            "p_exist": compute_knowledge_existence(accuracy, threshold),
        })
    return results


def compute_js_between_models(
    base_probs: torch.Tensor,
    sft_probs: torch.Tensor,
) -> float:
    return js_divergence(base_probs, sft_probs)
