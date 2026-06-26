import yaml
from dataclasses import dataclass, field
from typing import Optional
from pathlib import Path


@dataclass
class ModelConfig:
    base_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    max_length: int = 2048


@dataclass
class SFTConfig:
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    learning_rate: float = 2.0e-5
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    max_epochs: int = 3
    convergence_patience: int = 3
    convergence_min_delta: float = 0.001


@dataclass
class DetectionConfig:
    num_samples: int = 5
    unlearned_threshold: float = 0.2
    top_k: int = 1000
    temperature: float = 1.0
    max_new_tokens: int = 512


@dataclass
class ProbingConfig:
    knowledge_exist_threshold: float = 0.8
    js_divergence_conflict_threshold: float = 0.3
    blind_pass_threshold: float = 0.2
    blind_bon_threshold: float = 0.1
    probing_num_samples: int = 10


@dataclass
class MitigationConfig:
    cpt_general_ratio: float = 0.8
    cpt_augmented_ratio: float = 0.2
    confidence_threshold: float = 0.7
    similarity_threshold: float = 0.85
    num_buckets: int = 4
    resample_interval: int = 500
    resample_drop_threshold: float = 0.05
    epoch_increment_delta: float = 0.01
    initial_epoch: int = 1


@dataclass
class ILPConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    sft: SFTConfig = field(default_factory=SFTConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    probing: ProbingConfig = field(default_factory=ProbingConfig)
    mitigation: MitigationConfig = field(default_factory=MitigationConfig)

    @classmethod
    def from_yaml(cls, path: str) -> "ILPConfig":
        with open(path) as f:
            d = yaml.safe_load(f)
        return cls(
            model=ModelConfig(**d.get("model", {})),
            sft=SFTConfig(**d.get("sft", {})),
            detection=DetectionConfig(**d.get("detection", {})),
            probing=ProbingConfig(**d.get("probing", {})),
            mitigation=MitigationConfig(**d.get("mitigation", {})),
        )
