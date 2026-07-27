from benchmark.hardware import HardwareMetadata, GPUInfo
from benchmark.latency import compute_latency_stats
from benchmark.utils.scoring import compute_performance_score, generate_recommendations


def test_compute_performance_score_returns_zero_for_no_stats():
    score = compute_performance_score(
        end_to_end_stats=None,
        tokens_per_sec=0,
        peak_gpu_mb=0,
        gpu_total_mb=0,
        avg_cpu_percent=0,
    )
    assert score == 0.0


def test_compute_performance_score_within_bounds():
    stats = compute_latency_stats([100.0, 110.0, 105.0, 95.0])
    score = compute_performance_score(
        end_to_end_stats=stats,
        tokens_per_sec=40.0,
        peak_gpu_mb=2000.0,
        gpu_total_mb=8000.0,
        avg_cpu_percent=20.0,
    )
    assert 0.0 <= score <= 100.0


def test_compute_performance_score_better_for_lower_latency():
    fast = compute_latency_stats([50.0, 55.0, 52.0])
    slow = compute_latency_stats([1500.0, 1600.0, 1550.0])
    fast_score = compute_performance_score(fast, 40.0, 2000.0, 8000.0, 20.0)
    slow_score = compute_performance_score(slow, 40.0, 2000.0, 8000.0, 20.0)
    assert fast_score > slow_score


def test_generate_recommendations_flags_cpu_when_gpu_available():
    hw = HardwareMetadata(gpu_available=True, gpus=[GPUInfo(0, "Fake GPU", 8000.0)])
    recs = generate_recommendations(
        end_to_end_stats=compute_latency_stats([100.0, 100.0]),
        tokens_per_sec=20.0,
        peak_gpu_mb=0.0,
        peak_ram_mb=500.0,
        hardware=hw,
        dtype="fp32",
        device="cpu",
    )
    assert any("GPU was detected" in r for r in recs)


def test_generate_recommendations_flags_high_vram_usage():
    hw = HardwareMetadata(gpu_available=True, gpus=[GPUInfo(0, "Fake GPU", 8000.0)])
    recs = generate_recommendations(
        end_to_end_stats=compute_latency_stats([100.0, 100.0]),
        tokens_per_sec=20.0,
        peak_gpu_mb=7900.0,
        peak_ram_mb=500.0,
        hardware=hw,
        dtype="fp16",
        device="cuda",
    )
    assert any("90%" in r for r in recs)


def test_generate_recommendations_returns_default_when_nothing_flagged():
    hw = HardwareMetadata(gpu_available=True, gpus=[GPUInfo(0, "Fake GPU", 24000.0)])
    recs = generate_recommendations(
        end_to_end_stats=compute_latency_stats([50.0, 51.0, 49.0]),
        tokens_per_sec=60.0,
        peak_gpu_mb=1000.0,
        peak_ram_mb=500.0,
        hardware=hw,
        dtype="fp16",
        device="cuda",
    )
    assert len(recs) >= 1
