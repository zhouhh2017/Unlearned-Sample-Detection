from typing import Optional


class EpochIncrementStrategy:
    def __init__(self, delta: float = 0.01):
        self.delta = delta
        self.best_performance = 0.0
        self.optimal_epoch: Optional[int] = None
        self.last_epoch: Optional[int] = None
        self.last_performance: Optional[float] = None

    def update(self, epoch: int, performance: float):
        self.last_epoch = epoch
        self.last_performance = performance
        if performance > self.best_performance + self.delta:
            self.best_performance = performance
            self.optimal_epoch = epoch

    def should_stop(self) -> bool:
        if self.last_performance is None:
            return False
        return self.best_performance - self.last_performance >= self.delta
