import argparse
import json
from pathlib import Path
from collections import Counter

from src.config import ILPConfig
from src.detection.knowledge_probing import compute_knowledge_existence, compute_js_between_models
from src.diagnosis.classifier import classify_unlearned_sample, UnlearnedCategory
from src.diagnosis.openie_extractor import batch_extract_triplets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--unlearned_file", type=str, required=True)
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--output", type=str, default="results/diagnosis.json")
    args = parser.parse_args()

    config = ILPConfig.from_yaml(args.config)
    with open(args.unlearned_file) as f:
        unlearned_data = json.load(f)

    per_sample = unlearned_data["per_sample_results"]
    unlearned_indices = set(unlearned_data["unlearned_indices"])

    diagnosed = []
    category_counts = Counter()

    for sample in per_sample:
        if sample["sample_idx"] not in unlearned_indices:
            continue
        idx = sample["sample_idx"]
        category = classify_unlearned_sample(
            p_exist=sample.get("p_exist", 0),
            js_div=sample.get("js_div", 0.0),
            has_conflict=sample.get("has_conflict", False),
            position=sample.get("position", "middle"),
            pass_at_n=sample["pass_at_5"],
            js_conflict_threshold=config.probing.js_divergence_conflict_threshold,
        )
        diagnosed.append({
            "sample_idx": idx,
            "category": category.value,
            "pass_at_5": sample["pass_at_5"],
            "prompt": sample.get("prompt", ""),
        })
        category_counts[category.value] += 1

    output = {
        "total_unlearned": len(diagnosed),
        "category_distribution": dict(category_counts),
        "diagnosed_samples": diagnosed,
    }

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"Diagnosis complete: {len(diagnosed)} unlearned samples")
    for cat, count in category_counts.most_common():
        print(f"  {cat}: {count} ({count/len(diagnosed):.1%})")
    print(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
