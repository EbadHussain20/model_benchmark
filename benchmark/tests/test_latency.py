import time

from benchmark.latency import (
    Timer,
    compute_latency_stats,
    compute_percentile,
    confidence_interval_95,
)


def test_timer_measures_positive_elapsed_time():
    with Timer() as t:
        time.sleep(0.01)
    assert t.elapsed_ns > 0
    assert t.elapsed_ms >= 10.0
    assert t.elapsed_s >= 0.01


def test_compute_percentile_basic():
    samples = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    assert compute_percentile(samples, 50) == 5.5
    assert compute_percentile(samples, 0) == 1
    assert compute_percentile(samples, 100) == 10


def test_compute_percentile_empty():
    assert compute_percentile([], 95) == 0.0


def test_compute_latency_stats_full():
    samples = [10.0, 20.0, 30.0, 40.0, 50.0]
    stats = compute_latency_stats(samples)
    assert stats.count == 5
    assert stats.mean_ms == 30.0
    assert stats.median_ms == 30.0
    assert stats.min_ms == 10.0
    assert stats.max_ms == 50.0
    assert stats.stdev_ms > 0
    assert stats.p95_ms >= stats.median_ms


def test_compute_latency_stats_empty():
    stats = compute_latency_stats([])
    assert stats.count == 0
    assert stats.mean_ms == 0.0


def test_compute_latency_stats_single_sample():
    stats = compute_latency_stats([42.0])
    assert stats.count == 1
    assert stats.mean_ms == 42.0
    assert stats.stdev_ms == 0.0


def test_confidence_interval_95_bounds():
    samples = [10.0, 12.0, 11.0, 13.0, 9.0, 10.5]
    lower, upper = confidence_interval_95(samples)
    assert lower <= upper
    mean = sum(samples) / len(samples)
    assert lower <= mean <= upper


def test_latency_stats_to_dict_excludes_samples_by_default():
    stats = compute_latency_stats([1.0, 2.0, 3.0])
    d = stats.to_dict()
    assert "samples_ms" not in d
    d_with_samples = stats.to_dict(include_samples=True)
    assert "samples_ms" in d_with_samples
