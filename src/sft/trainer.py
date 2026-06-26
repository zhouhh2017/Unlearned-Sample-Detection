import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model, TaskType
from src.config import ILPConfig
from src.sft.convergence import ConvergenceDetector


class SFTTrainer:
    def __init__(self, config: ILPConfig):
        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(
            config.model.base_model,
            trust_remote_code=True,
            padding_side="right",
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        base_model = AutoModelForCausalLM.from_pretrained(
            config.model.base_model,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=config.sft.lora_r,
            lora_alpha=config.sft.lora_alpha,
            lora_dropout=config.sft.lora_dropout,
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        self.model = get_peft_model(base_model, lora_cfg)
        self.model.print_trainable_parameters()
        self.convergence = ConvergenceDetector(
            patience=config.sft.convergence_patience,
            min_delta=config.sft.convergence_min_delta,
        )

    def _tokenize(self, dataset):
        def _fn(ex):
            full = ex["prompt"] + ex["response"]
            tok = self.tokenizer(full, truncation=True, max_length=self.config.model.max_length, padding=False)
            tok["labels"] = tok["input_ids"].copy()
            return tok
        return dataset.map(_fn, remove_columns=dataset.column_names)

    def train(self, dataset):
        tokenized = self._tokenize(dataset)
        args = TrainingArguments(
            output_dir="./checkpoints/sft",
            num_train_epochs=self.config.sft.max_epochs,
            per_device_train_batch_size=self.config.sft.batch_size,
            gradient_accumulation_steps=self.config.sft.gradient_accumulation_steps,
            learning_rate=self.config.sft.learning_rate,
            bf16=True,
            logging_steps=10,
            save_strategy="epoch",
            report_to="none",
            remove_unused_columns=False,
        )
        trainer = Trainer(
            model=self.model,
            args=args,
            train_dataset=tokenized,
            tokenizer=self.tokenizer,
        )
        trainer.train()
        return self.model

    def get_sft_model(self):
        return self.model

    def get_base_model(self):
        return self.model.base_model.model
