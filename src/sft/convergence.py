from collections import deque


class ConvergenceDetector:
    def __init__(self, patience: int = 3, min_delta: float = 0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.losses = deque(maxlen=patience + 1)
        self.best_loss = float("inf")
        self.counter = 0

    def step(self, loss: float) -> bool:
        self.losses.append(loss)
        if loss < self.best_loss - self.min_delta:
            self.best_loss = loss
            self.counter = 0
        else:
            self.counter += 1
        return self.counter >= self.patience

    @property
    def is_converged(self) -> bool:
        return self.counter >= self.patience
