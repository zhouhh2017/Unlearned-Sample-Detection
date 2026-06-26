from typing import List
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer
from datasets import Dataset
from src.config import ILPConfig
from src.utils.wikidata_client import retrieve_knowledge_for_triplets
from src.diagnosis.openie_extractor import Triplet


def build_augmented_corpus(
    blind_triplets: List[Triplet],
    general_corpus_text: str = "",
) -> str:
    aug_text = retrieve_knowledge_for_triplets(blind_triplets)
    return aug_text


def build_mixed_corpus(
    general_texts: List[str],
    augmented_texts: List[str],
    general_ratio: float = 0.8,
    augmented_ratio: float = 0.2,
    total_samples: int = 10000,
) -> Dataset:
    n_general = int(total_samples * general_ratio)
    n_aug = total_samples - n_general

    general_sampled = general_texts[:n_general] if len(general_texts) >= n_general else (general_texts * (n_general // len(general_texts) + 1))[:n_general]
    aug_sampled = augmented_texts[:n_aug] if len(augmented_texts) >= n_aug else (augmented_texts * (n_aug // len(augmented_texts) + 1))[:n_aug]

    all_texts = general_sampled + aug_sampled
    return Dataset.from_dict({"text": all_texts})


def continue_pretrain(
    model_path: str,
    mixed_dataset: Dataset,
    output_dir: str = "./checkpoints/cpt",
    config: ILPConfig = None,
):
    import torch
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    def tokenize_fn(ex):
        return tokenizer(ex["text"], truncation=True, max_length=1024, padding=False)

    tokenized = mixed_dataset.map(tokenize_fn, remove_columns=["text"])

    args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=1,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=5e-5,
        bf16=True,
        logging_steps=10,
        save_strategy="epoch",
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized,
        tokenizer=tokenizer,
    )
    trainer.train()
    return model


def detect_high_confidence_errors(
    mc_samples: list,
    base_engine,
    confidence_threshold: float = 0.7,
) -> list:
    error_set = []
    for idx, sample in enumerate(mc_samples):
        prompt = sample.get("prompt", "")
        correct_idx = sample.get("correct_index", -1)
        options = sample.get("options", [])
        if not options:
            continue
        mc_prompt = None
        try:
            from src.detection.evaluator import format_mc_prompt
            mc_prompt = format_mc_prompt(prompt, options)
        except Exception:
            continue
        try:
            completions = base_engine.generate(
                [mc_prompt], n=1, temperature=0.0, max_tokens=128
            )[0]
            from src.detection.evaluator import parse_mc_answer
            selected = parse_mc_answer(completions[0], len(options))
            if selected != correct_idx:
                error_set.append({
                    "sample_idx": idx,
                    "prompt": prompt,
                    "selected": selected,
                    "correct": correct_idx,
                    "confidence": 1.0,
                })
        except Exception:
            continue
    return error_set
