import argparse
import json
from pathlib import Path

from src.config import ILPConfig
from src.data.loader import load_sft_dataset
from src.data.mc_converter import convert_to_mc
from src.detection.evaluator import format_mc_prompt, parse_mc_answer
from src.detection.robust_detector import compute_pass_at_n, compute_bon, detect_unlearned, select_top_k_severe
from src.utils.vllm_inference import VLLMInference


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--dataset", type=str, default="tatsu-lab/alpaca")
    parser.add_argument("--split", type=str, default="train[:500]")
    parser.add_argument("--sft_model", type=str, required=True, help="Path to SFT model checkpoint")
    parser.add_argument("--output", type=str, default="results/unlearned_samples.json")
    args = parser.parse_args()

    config = ILPConfig.from_yaml(args.config)
    ds = load_sft_dataset(args.dataset, split=args.split)
    mc_samples = [convert_to_mc(s) for s in ds]

    print(f"Converted {len(mc_samples)} samples to MC format")

    engine = VLLMInference(args.sft_model)
    det_cfg = config.detection

    mc_prompts = [format_mc_prompt(s.prompt, s.options) for s in mc_samples]

    all_results = []
    for i, (prompt, mc) in enumerate(zip(mc_prompts, mc_samples)):
        completions = engine.generate([prompt], n=det_cfg.num_samples, temperature=det_cfg.temperature, max_tokens=det_cfg.max_new_tokens)[0]
        correct_count = 0
        sample_runs = []
        for comp in completions:
            selected = parse_mc_answer(comp, len(mc.options))
            is_correct = selected == mc.correct_index
            if is_correct:
                correct_count += 1
            sample_runs.append({
                "selected": selected,
                "correct": mc.correct_index,
                "confidence": 1.0,
                "completion": comp,
            })
        pass_rate = compute_pass_at_n(det_cfg.num_samples, correct_count)
        bon_result = compute_bon(sample_runs)
        all_results.append({
            "sample_idx": i,
            "pass_at_5": pass_rate,
            "bon_5": bon_result,
            "prompt": mc.prompt,
            "correct_option": mc.options[mc.correct_index],
        })
        if (i + 1) % 50 == 0:
            print(f"  Evaluated {i+1}/{len(mc_samples)}")

    unlearned_indices = detect_unlearned(all_results, threshold=det_cfg.unlearned_threshold)
    top_k = select_top_k_severe(all_results, k=det_cfg.top_k)

    output = {
        "total_samples": len(mc_samples),
        "unlearned_count": len(unlearned_indices),
        "unlearned_ratio": len(unlearned_indices) / len(mc_samples),
        "unlearned_indices": unlearned_indices,
        "top_k_severe": top_k,
        "per_sample_results": all_results,
    }

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"Detection complete: {len(unlearned_indices)}/{len(mc_samples)} unlearned ({output['unlearned_ratio']:.1%})")
    print(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
