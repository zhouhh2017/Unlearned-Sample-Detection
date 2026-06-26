from enum import Enum
from typing import Optional


class UnlearnedCategory(Enum):
    BASE_MODEL_LIMITATION = "I_base_model_knowledge_limitation"
    SFT_BASE_CONFLICT = "II_sft_base_conflict"
    INTERNAL_SFT_CONFLICT = "III_internal_sft_conflict"
    LEFT_SIDE_FORGETTING = "IV_left_side_forgetting"
    INSUFFICIENT_TRAINING = "V_insufficient_training"


def classify_unlearned_sample(
    p_exist: int,
    js_div: float,
    has_conflict: bool,
    position: str,
    pass_at_n: float,
    js_conflict_threshold: float = 0.3,
) -> UnlearnedCategory:
    if p_exist == 0:
        return UnlearnedCategory.BASE_MODEL_LIMITATION
    if js_div > js_conflict_threshold:
        return UnlearnedCategory.SFT_BASE_CONFLICT
    if has_conflict:
        return UnlearnedCategory.INTERNAL_SFT_CONFLICT
    if position == "early" and pass_at_n < 0.2:
        return UnlearnedCategory.LEFT_SIDE_FORGETTING
    return UnlearnedCategory.INSUFFICIENT_TRAINING
