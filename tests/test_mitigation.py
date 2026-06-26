from src.mitigation.dynamic_resampler import DynamicResampler
from src.mitigation.epoch_increment import EpochIncrementStrategy


def test_dynamic_resampler_detects_drop():
    resampler = DynamicResampler(interval=100, drop_threshold=0.05, num_subsets=1)
    resampler.update_accuracy(0, 0, 0.80)
    resampler.update_accuracy(0, 100, 0.70)
    assert resampler.check_resample(0, 100) is True


def test_dynamic_resampler_no_drop():
    resampler = DynamicResampler(interval=100, drop_threshold=0.05, num_subsets=1)
    resampler.update_accuracy(0, 0, 0.80)
    resampler.update_accuracy(0, 100, 0.79)
    assert resampler.check_resample(0, 100) is False


def test_epoch_increment_stops_on_no_improvement():
    strategy = EpochIncrementStrategy(delta=0.01)
    strategy.update(1, 0.60)
    strategy.update(2, 0.65)
    strategy.update(3, 0.64)
    assert strategy.should_stop() is True
    assert strategy.optimal_epoch == 2


def test_epoch_increment_continues_on_improvement():
    strategy = EpochIncrementStrategy(delta=0.01)
    strategy.update(1, 0.60)
    strategy.update(2, 0.65)
    assert strategy.should_stop() is False


def test_epoch_increment_first_epoch():
    strategy = EpochIncrementStrategy(delta=0.01)
    strategy.update(1, 0.60)
    assert strategy.should_stop() is False
    assert strategy.optimal_epoch == 1
