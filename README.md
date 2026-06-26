# ILP: Incomplete Learning Phenomenon Reproduction

Reproduction of the paper ["Why Supervised Fine-Tuning Fails to Learn: A Systematic Study of Incomplete Learning in Large Language Models"](https://arxiv.org/abs/2604.10079v4) (ACL 2026 Main).

## Overview

This project reproduces the **Unlearned Sample Detection** and **Diagnostic Mitigation** framework from the paper. After SFT convergence, models often fail to correctly reproduce a subset of their own training data — this is called the **Incomplete Learning Phenomenon (ILP)**. The framework detects these unlearned samples and attributes them to 5 root causes.

## Paper Mapping

| Paper Section | Module | Key Equation/Algorithm |
|---|---|---|
| 3.1.1 Sample-Level Evaluation | `src/data/mc_converter.py` | Free-form → MC format conversion |
| 3.1.2 Post-SFT Consistency | `src/detection/evaluator.py` | Eq.1: `Acc = (1/N) Σ I(ŷ = y)` |
| 3.1.3 Robust Detection | `src/detection/robust_detector.py` | pass@N + BoN, T=0.2 under BoN-5 |
| 3.1.5 Knowledge-State Probing | `src/detection/knowledge_probing.py` | Eq.2: P_exist; Eq.3: D_JS |
| 3.2.1 Base Model Knowledge | `src/mitigation/cpt.py` + `src/utils/wikidata_client.py` | Algorithm 1, Eq.4 (blind knowledge), Eq.5 (0.8:0.2 mix) |
| 3.2.2 SFT-Base Conflict | `src/mitigation/cpt.py` | Algorithm 2, Eq.6 (high-confidence error) |
| 3.2.3 Internal SFT Conflict | `src/data/conflict_detector.py` + `src/mitigation/conflict_resolver.py` | Algorithm 3 (bucket separation) |
| 3.2.4 Left-Side Forgetting | `src/mitigation/dynamic_resampler.py` | Algorithm 4 (K=500 steps, T_drop=5%) |
| 3.2.5 Insufficient Training | `src/mitigation/epoch_increment.py` | Algorithm 5, Eq.7 (δ=0.01) |

## 5 Diagnostic Categories (Table 10)

| Type | Cause | Indicator | Paper Proportion |
|---|---|---|---|
| I | Base Model Knowledge Limitation | P_exist = 0 | 18.7% |
| II | SFT-Base Conflict | D_JS > 0.3 | 13.2% |
| III | Internal SFT Data Conflict | Semantic similarity + contradiction | 14.1% |
| IV | Left-Side Forgetting | Early position + low pass@N | 17.4% |
| V | Insufficient Training | Remaining unexplained | 14.6% |

## Project Structure

```
src/
├── config.py                  # All hyperparameters and thresholds (YAML + dataclass)
├── data/
│   ├── loader.py              # SFT dataset loading (HuggingFace Hub)
│   ├── mc_converter.py        # Free-form → MC format conversion
│   └── conflict_detector.py   # Sentence-BERT semantic conflict detection
├── sft/
│   ├── trainer.py             # LoRA SFT training with convergence monitoring
│   └── convergence.py         # Loss convergence detection
├── detection/
│   ├── evaluator.py           # Post-SFT MC evaluation (Eq.1)
│   ├── robust_detector.py     # pass@N + BoN robust detection (Section 3.1.3)
│   └── knowledge_probing.py   # Base model knowledge-state probing (Eq.2, Eq.3)
├── diagnosis/
│   ├── classifier.py          # 5-category unlearned sample classifier
│   ├── js_divergence.py       # Jensen-Shannon divergence computation
│   └── openie_extractor.py    # OpenIE triplet extraction (Stanford OpenIE + rule fallback)
├── mitigation/
│   ├── cpt.py                 # Knowledge-enhanced CPT (Algo 1, Eq.5) + high-conf error detection (Algo 2, Eq.6)
│   ├── conflict_resolver.py   # Conflict resolution with bucket separation (Algo 3)
│   ├── dynamic_resampler.py   # Dynamic resampling for left-side forgetting (Algo 4)
│   └── epoch_increment.py     # Progressive epoch increment strategy (Algo 5, Eq.7)
└── utils/
    ├── vllm_inference.py      # vLLM batch inference for BoN sampling
    ├── openai_judge.py        # GPT-4 / DeepSeek factual correctness judge
    └── wikidata_client.py     # WikiData API knowledge retrieval

scripts/
├── run_sft.py                 # SFT training entry point
├── run_detection.py           # Unlearned sample detection pipeline
├── run_diagnosis.py           # Diagnostic attribution pipeline
└── run_mitigation.py          # Mitigation pipeline

configs/default.yaml           # All paper thresholds and hyperparameters
```

## Quick Start

### Installation

```bash
pip install -r requirements.txt
```

### Step 1: SFT Training

```bash
python scripts/run_sft.py \
    --config configs/default.yaml \
    --dataset tatsu-lab/alpaca \
    --split "train[:500]" \
    --output ./checkpoints/sft
```

### Step 2: Detect Unlearned Samples

```bash
python scripts/run_detection.py \
    --config configs/default.yaml \
    --sft_model ./checkpoints/sft \
    --dataset tatsu-lab/alpaca \
    --split "train[:500]" \
    --output results/unlearned_samples.json
```

### Step 3: Diagnose Root Causes

```bash
python scripts/run_diagnosis.py \
    --unlearned_file results/unlearned_samples.json \
    --output results/diagnosis.json
```

### Step 4: Apply Mitigation

```bash
python scripts/run_mitigation.py \
    --diagnosis_file results/diagnosis.json \
    --model_path ./checkpoints/sft
```

### Run Tests

```bash
python -m pytest tests/ -v
```

## Key Hyperparameters

All parameters are in `configs/default.yaml`. Important ones:

| Parameter | Value | Source |
|---|---|---|
| Unlearned threshold T | 0.2 | Section 3.1.3 |
| BoN sampling N | 5 | Section 3.1.3 |
| Knowledge existence threshold | 0.8 | Eq.2 |
| JS divergence conflict threshold | 0.3 | Table 10 |
| Blind knowledge pass@10 | < 0.2 | Eq.4 |
| Blind knowledge BoN-5 Acc | < 0.1 | Eq.4 |
| CPT mixing ratio (general:aug) | 0.8 : 0.2 | Eq.5 |
| Confidence threshold (SFT-base conflict) | 0.7 | Eq.6 |
| Dynamic resampling interval | 500 steps | Algorithm 4 |
| Accuracy drop threshold | 5% relative | Algorithm 4 |
| Epoch increment δ | 0.01 | Eq.7 |

## Hardware Notes

The paper uses Qwen-7B/14B and LLaMA-7B/13B. This reproduction defaults to **Qwen2.5-1.5B-Instruct** for single RTX 3060 12GB compatibility, using LoRA for fine-tuning and vLLM for efficient inference. To use larger models, change `model.base_model` in `configs/default.yaml` and adjust `sft.batch_size` accordingly.

## Citation

```bibtex
@article{xue2026ilp,
  title={Why Supervised Fine-Tuning Fails to Learn: A Systematic Study of Incomplete Learning in Large Language Models},
  author={Xue, Chao and Wang, Yao and Liu, Mengqiao and Liang, Di and Han, Xingsheng and Liu, Peiyang and Wu, Xianjie and Lu, Chenyao and Jiang, Lei and Lu, Yu and Shi, Haibo and Liang, Shuang and Peng, Minlong and Salim, Flora D.},
  journal={arXiv preprint arXiv:2604.10079},
  year={2026}
}
```
