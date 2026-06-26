from typing import List, Dict, Optional


def compute_pass_at_n(total: int, correct: int) -> float:
    if total == 0:
        return 0.0
    return correct / total


def compute_bon(sample_results: List[Dict]) -> int:
    if not sample_results:
        return 0
    best = max(sample_results, key=lambda x: x.get("confidence", 0))
    return 1 if best["selected"] == best["correct"] else 0


def detect_unlearned(
    sample_results: List[Dict],
    threshold: float = 0.2,
    use_bon: bool = True,
) -> List[int]:
    unlearned = []
    for idx, result in enumerate(sample_results):
        pass_rate = result.get("pass_at_5", 1.0)
        bon_correct = result.get("bon_5", 1)
        if use_bon:
            bon_rate = bon_correct
            if pass_rate < threshold and bon_rate < threshold:
                unlearned.append(idx)
        else:
            if pass_rate < threshold:
                unlearned.append(idx)
    return unlearned


def select_top_k_severe(
    sample_results: List[Dict],
    k: int = 1000,
) -> List[int]:
    sorted_indices = sorted(
        range(len(sample_results)),
        key=lambda i: sample_results[i].get("pass_at_5", 1.0),
    )
    return sorted_indices[:k]
