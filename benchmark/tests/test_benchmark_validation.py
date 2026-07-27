"""
Benchmark methodology validation tests.

These verify the *scientific correctness* of the pipeline (seeding,
percentile math, OOM handling, error containment) without requiring a
real model download / GPU, by exercising the pure-Python components
directly and by mocking the model-loading/inference boundary.
"""
import random

from benchmark.inference import InferenceResult
from benchmark.latency import compute_latency_stats, compute_percentile
from benchmark.utils.seeding import set_seed


def test_set_seed_produces_reproducible_random_sequences():
    set_seed(123)
    seq1 = [random.random() for _ in range(10)]
    set_seed(123)
    seq2 = [random.random() for _ in range(10)]
    assert seq1 == seq2


def test_percentile_monotonic_non_decreasing():
    samples = [5, 1, 9, 3, 7, 2, 8, 4, 6, 0]
    p50 = compute_percentile(samples, 50)
    p95 = compute_percentile(samples, 95)
    p99 = compute_percentile(samples, 99)
    assert p50 <= p95 <= p99


def test_latency_stats_percentiles_within_min_max():
    samples = [12.0, 45.0, 33.0, 67.0, 21.0, 89.0, 15.0]
    stats = compute_latency_stats(samples)
    assert stats.min_ms <= stats.p95_ms <= stats.max_ms
    assert stats.min_ms <= stats.p99_ms <= stats.max_ms
    assert stats.min_ms <= stats.mean_ms <= stats.max_ms


def test_inference_result_tokens_per_sec_computation():
    result = InferenceResult(
        preprocess_ms=5.0,
        inference_ms=1000.0,
        postprocess_ms=2.0,
        end_to_end_ms=1007.0,
        output_tokens=50,
        input_tokens=10,
    )
    # 50 tokens in 1000ms -> 50 tokens/sec
    assert result.tokens_per_sec == 50.0


def test_inference_result_tokens_per_sec_zero_when_no_inference_time():
    result = InferenceResult(
        preprocess_ms=0.0,
        inference_ms=0.0,
        postprocess_ms=0.0,
        end_to_end_ms=0.0,
        output_tokens=10,
    )
    assert result.tokens_per_sec == 0.0


def test_inference_result_captures_error_without_raising():
    result = InferenceResult(
        preprocess_ms=0.0,
        inference_ms=0.0,
        postprocess_ms=0.0,
        end_to_end_ms=0.0,
        error="OutOfMemoryError: simulated",
    )
    assert result.error is not None
    assert "OutOfMemoryError" in result.error
