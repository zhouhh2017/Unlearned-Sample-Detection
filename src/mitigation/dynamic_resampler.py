from typing import Dict, Optional, List
from collections import defaultdict


class DynamicResampler:
    def __init__(
        self,
        interval: int = 500,
        drop_threshold: float = 0.05,
        num_subsets: int = 1,
    ):
        self.interval = interval
        self.drop_threshold = drop_threshold
        self.num_subsets = num_subsets
        self.history: Dict[int, Dict[int, float]] = defaultdict(dict)

    def update_accuracy(self, subset_idx: int, step: int, accuracy: float):
        self.history[subset_idx][step] = accuracy

    def check_resample(self, subset_idx: int, current_step: int) -> bool:
        if current_step < self.interval:
            return False
        prev_step = current_step - self.interval
        if prev_step not in self.history[subset_idx] or current_step not in self.history[subset_idx]:
            return False
        prev_acc = self.history[subset_idx][prev_step]
        curr_acc = self.history[subset_idx][current_step]
        if prev_acc == 0:
            return False
        relative_drop = (prev_acc - curr_acc) / prev_acc
        return relative_drop > self.drop_threshold

    def get_resample_subsets(self, current_step: int) -> List[int]:
        result = []
        for idx in range(self.num_subsets):
            if self.check_resample(idx, current_step):
                result.append(idx)
        return result
