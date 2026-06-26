from typing import List, Dict, Tuple
from src.data.conflict_detector import find_conflicting_pairs
from src.utils.openai_judge import judge_correctness
import random


def resolve_conflicts(
    samples: List[Dict],
    similarity_threshold: float = 0.85,
    num_buckets: int = 4,
) -> Tuple[List[Dict], Dict]:
    prompts = [s.get("prompt", "") for s in samples]
    conflicts = find_conflicting_pairs(prompts, threshold=similarity_threshold)

    remove_indices = set()
    conflict_groups = []

    for i, j, sim in conflicts:
        correct_i = judge_correctness(prompts[i], samples[i].get("response", ""))
        correct_j = judge_correctness(prompts[j], samples[j].get("response", ""))

        if not correct_i:
            remove_indices.add(i)
        elif not correct_j:
            remove_indices.add(j)
        else:
            conflict_groups.append((i, j))

    cleaned_samples = [s for idx, s in enumerate(samples) if idx not in remove_indices]

    buckets = [[] for _ in range(num_buckets)]
    for group_idx, (i, j) in enumerate(conflict_groups):
        bucket_idx = group_idx % num_buckets
        if i not in remove_indices:
            buckets[bucket_idx].append(i)
        if j not in remove_indices:
            buckets[(bucket_idx + 1) % num_buckets].append(j)

    stats = {
        "total_conflicts": len(conflicts),
        "removed": len(remove_indices),
        "conflict_groups": len(conflict_groups),
        "buckets": {str(b): len(items) for b, items in enumerate(buckets)},
    }
    return cleaned_samples, stats
