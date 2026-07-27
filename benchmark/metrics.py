"""
Aggregate result schema.

``BenchmarkReport`` is the single object produced by
:class:`benchmark.benchmark_runner.BenchmarkRunner` and consumed by
every reporter (CSV/JSON/Markdown/HTML/console/charts). Keeping this
one flat, serializable schema means adding a new reporter never
requires touching the runner.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from benchmark.hardware import HardwareMetadata
from benchmark.latency import LatencyStats


@dataclass
class BatchResult:
    """Aggregated results for one (batch_size) configuration."""

    batch_size: int
    latency_stats: LatencyStats
    throughput_req_per_sec: float
    tokens_per_sec: float
    avg_input_tokens: float
    avg_output_tokens: float
    errors: int = 0

    def to_dict(self) -> dict:
        return {
            "batch_size": self.batch_size,
            "latency_stats": self.latency_stats.to_dict(),
            "throughput_req_per_sec": round(self.throughput_req_per_sec, 4),
            "tokens_per_sec": round(self.tokens_per_sec, 4),
            "avg_input_tokens": round(self.avg_input_tokens, 2),
            "avg_output_tokens": round(self.avg_output_tokens, 2),
            "errors": self.errors,
        }


@dataclass
class StageBreakdown:
    """Per-stage timing breakdown (ms), reduced across all runs."""

    preprocess_stats: LatencyStats
    inference_stats: LatencyStats
    postprocess_stats: LatencyStats

    def to_dict(self) -> dict:
        return {
            "preprocess": self.preprocess_stats.to_dict(),
            "inference": self.inference_stats.to_dict(),
            "postprocess": self.postprocess_stats.to_dict(),
        }


@dataclass
class MemoryReport:
    peak_ram_mb: float
    peak_gpu_mb: float
    ram_delta_load_mb: float
    gpu_delta_load_mb: float

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


@dataclass
class BenchmarkReport:
    """Complete, self-contained result of one benchmark run."""

    # Identity
    model_id: str
    task: str
    device: str
    dtype: str
    quantization: str
    timestamp_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    # Timing milestones
    cold_start_ms: float = 0.0
    warm_start_ms: float = 0.0
    download_time_ms: float = 0.0
    model_load_time_ms: float = 0.0
    tokenizer_load_time_ms: float = 0.0

    # End-to-end latency across the whole warm benchmark
    end_to_end_stats: Optional[LatencyStats] = None
    stage_breakdown: Optional[StageBreakdown] = None

    # Per-batch-size results
    batch_results: List[BatchResult] = field(default_factory=list)

    # Memory
    memory: Optional[MemoryReport] = None

    # Model facts
    model_disk_size_mb: float = 0.0
    param_count: Optional[int] = None

    # Hardware / software metadata
    hardware: Optional[HardwareMetadata] = None

    # Utilization trace summary
    avg_cpu_percent: float = 0.0
    avg_gpu_percent: Optional[float] = None

    # Derived
    performance_score: float = 0.0
    recommendations: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "model_id": self.model_id,
            "task": self.task,
            "device": self.device,
            "dtype": self.dtype,
            "quantization": self.quantization,
            "timestamp_utc": self.timestamp_utc,
            "milestones_ms": {
                "cold_start": round(self.cold_start_ms, 4),
                "warm_start": round(self.warm_start_ms, 4),
                "download_time": round(self.download_time_ms, 4),
                "model_load_time": round(self.model_load_time_ms, 4),
                "tokenizer_load_time": round(self.tokenizer_load_time_ms, 4),
            },
            "end_to_end_latency": (
                self.end_to_end_stats.to_dict() if self.end_to_end_stats else None
            ),
            "stage_breakdown": (
                self.stage_breakdown.to_dict() if self.stage_breakdown else None
            ),
            "batch_results": [b.to_dict() for b in self.batch_results],
            "memory": self.memory.to_dict() if self.memory else None,
            "model_disk_size_mb": self.model_disk_size_mb,
            "param_count": self.param_count,
            "hardware": self.hardware.to_dict() if self.hardware else None,
            "utilization": {
                "avg_cpu_percent": round(self.avg_cpu_percent, 2),
                "avg_gpu_percent": (
                    round(self.avg_gpu_percent, 2)
                    if self.avg_gpu_percent is not None
                    else None
                ),
            },
            "performance_score": round(self.performance_score, 2),
            "recommendations": self.recommendations,
            "errors": self.errors,
        }
        return d
