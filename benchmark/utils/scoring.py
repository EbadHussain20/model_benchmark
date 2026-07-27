"""
Heuristic performance scoring and optimization recommendations.

The score is intentionally simple and transparent (documented here and
in the README) rather than a black box: it rewards low latency, high
throughput, and low memory pressure relative to what's typically
achievable, and it is meant as a relative, comparable number across
runs on the *same* hardware -- not an absolute universal benchmark.
"""
from __future__ import annotations

from typing import List, Optional

from benchmark.hardware import HardwareMetadata
from benchmark.latency import LatencyStats


def compute_performance_score(
    end_to_end_stats: Optional[LatencyStats],
    tokens_per_sec: float,
    peak_gpu_mb: float,
    gpu_total_mb: float,
    avg_cpu_percent: float,
) -> float:
    """Combine latency, throughput, and memory pressure into a 0-100 score.

    Weighting: 40% latency (lower is better, normalized against a 2s
    reference ceiling), 40% token throughput (normalized against a
    50 tok/s reference), 20% memory headroom (penalizing runs that
    use almost all available VRAM, which risk OOM under load).
    """
    if end_to_end_stats is None or end_to_end_stats.count == 0:
        return 0.0

    latency_ref_ms = 2000.0
    latency_score = max(0.0, 1.0 - (end_to_end_stats.mean_ms / latency_ref_ms))
    latency_score = min(latency_score, 1.0)

    throughput_ref = 50.0
    throughput_score = min(tokens_per_sec / throughput_ref, 1.0)

    if gpu_total_mb > 0:
        headroom = 1.0 - min(peak_gpu_mb / gpu_total_mb, 1.0)
    else:
        # CPU-only run: use inverse CPU utilization as a rough headroom proxy.
        headroom = max(0.0, 1.0 - (avg_cpu_percent / 100.0))

    score = (0.4 * latency_score + 0.4 * throughput_score + 0.2 * headroom) * 100
    return round(score, 2)


def generate_recommendations(
    end_to_end_stats: Optional[LatencyStats],
    tokens_per_sec: float,
    peak_gpu_mb: float,
    peak_ram_mb: float,
    hardware: HardwareMetadata,
    dtype: str,
    device: str,
) -> List[str]:
    """Produce plain-English, actionable optimization suggestions."""
    recs: List[str] = []

    if device == "cpu" and hardware.gpu_available:
        recs.append(
            "A GPU was detected but the benchmark ran on CPU. Re-run with "
            "--device cuda for substantially lower latency."
        )
    if device == "cpu" and not hardware.gpu_available:
        recs.append(
            "No GPU detected on this machine. CPU inference latency will be "
            "significantly higher than GPU; consider a machine with a "
            "CUDA-capable GPU for production workloads."
        )

    if dtype == "fp32" and device == "cuda":
        recs.append(
            "Running in FP32 on GPU. Switching to FP16 or BF16 typically "
            "halves memory usage and improves throughput with minimal "
            "accuracy impact on most models."
        )

    if hardware.gpus:
        total_vram = hardware.gpus[0].total_memory_mb
        if total_vram > 0 and peak_gpu_mb / total_vram > 0.9:
            recs.append(
                "Peak VRAM usage exceeded 90% of available GPU memory. "
                "Consider a smaller batch size, gradient/activation "
                "checkpointing, or INT8/INT4 quantization to reduce OOM risk."
            )

    if end_to_end_stats is not None and end_to_end_stats.stdev_ms > (
        0.25 * end_to_end_stats.mean_ms
    ):
        recs.append(
            "High latency variance detected (stdev > 25% of mean). This can "
            "indicate thermal throttling, background CPU/GPU contention, or "
            "insufficient warm-up iterations."
        )

    if tokens_per_sec > 0 and tokens_per_sec < 10 and device == "cuda":
        recs.append(
            "Token generation speed is low for a GPU run. Consider enabling "
            "Flash Attention, torch.compile, or checking that the model "
            "isn't unintentionally offloading layers to CPU."
        )

    if not recs:
        recs.append(
            "No major bottlenecks detected. Current configuration appears "
            "well matched to the available hardware."
        )
    return recs
