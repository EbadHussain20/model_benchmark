"""Export a BenchmarkReport's per-batch-size results to CSV."""
from __future__ import annotations

import csv
from pathlib import Path

from benchmark.metrics import BenchmarkReport


def export_csv(report: BenchmarkReport, output_path: Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "model_id",
        "task",
        "device",
        "dtype",
        "quantization",
        "batch_size",
        "mean_latency_ms",
        "median_latency_ms",
        "p95_latency_ms",
        "p99_latency_ms",
        "min_latency_ms",
        "max_latency_ms",
        "stdev_latency_ms",
        "throughput_req_per_sec",
        "tokens_per_sec",
        "avg_input_tokens",
        "avg_output_tokens",
        "errors",
        "cold_start_ms",
        "warm_start_ms",
        "download_time_ms",
        "model_load_time_ms",
        "tokenizer_load_time_ms",
        "peak_ram_mb",
        "peak_gpu_mb",
        "performance_score",
    ]

    with open(output_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        rows = report.batch_results or [None]
        for batch in rows:
            row = {
                "model_id": report.model_id,
                "task": report.task,
                "device": report.device,
                "dtype": report.dtype,
                "quantization": report.quantization,
                "cold_start_ms": round(report.cold_start_ms, 4),
                "warm_start_ms": round(report.warm_start_ms, 4),
                "download_time_ms": round(report.download_time_ms, 4),
                "model_load_time_ms": round(report.model_load_time_ms, 4),
                "tokenizer_load_time_ms": round(report.tokenizer_load_time_ms, 4),
                "peak_ram_mb": report.memory.peak_ram_mb if report.memory else 0,
                "peak_gpu_mb": report.memory.peak_gpu_mb if report.memory else 0,
                "performance_score": report.performance_score,
            }
            if batch is not None:
                row.update(
                    {
                        "batch_size": batch.batch_size,
                        "mean_latency_ms": batch.latency_stats.mean_ms,
                        "median_latency_ms": batch.latency_stats.median_ms,
                        "p95_latency_ms": batch.latency_stats.p95_ms,
                        "p99_latency_ms": batch.latency_stats.p99_ms,
                        "min_latency_ms": batch.latency_stats.min_ms,
                        "max_latency_ms": batch.latency_stats.max_ms,
                        "stdev_latency_ms": batch.latency_stats.stdev_ms,
                        "throughput_req_per_sec": round(
                            batch.throughput_req_per_sec, 4
                        ),
                        "tokens_per_sec": round(batch.tokens_per_sec, 4),
                        "avg_input_tokens": batch.avg_input_tokens,
                        "avg_output_tokens": batch.avg_output_tokens,
                        "errors": batch.errors,
                    }
                )
            writer.writerow(row)
    return output_path
