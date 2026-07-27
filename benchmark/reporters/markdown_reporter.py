"""Export a BenchmarkReport as a human-readable Markdown report."""
from __future__ import annotations

from pathlib import Path

from benchmark.metrics import BenchmarkReport


def _fmt(v, suffix: str = "") -> str:
    if v is None:
        return "N/A"
    if isinstance(v, float):
        return f"{v:,.2f}{suffix}"
    return f"{v}{suffix}"


def export_markdown(report: BenchmarkReport, output_path: Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    hw = report.hardware
    lines = []
    lines.append(f"# Benchmark Report: `{report.model_id}`")
    lines.append("")
    lines.append(f"*Generated: {report.timestamp_utc}*")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append(f"- **Task**: {report.task}")
    lines.append(f"- **Device**: {report.device}")
    lines.append(f"- **Precision**: {report.dtype}")
    lines.append(f"- **Quantization**: {report.quantization}")
    lines.append(f"- **Performance Score**: {_fmt(report.performance_score)} / 100")
    lines.append("")

    lines.append("## Timing Milestones")
    lines.append("")
    lines.append("| Metric | Value (ms) |")
    lines.append("|---|---|")
    lines.append(f"| Cold Start | {_fmt(report.cold_start_ms)} |")
    lines.append(f"| Warm Start | {_fmt(report.warm_start_ms)} |")
    lines.append(f"| Download Time | {_fmt(report.download_time_ms)} |")
    lines.append(f"| Model Load Time | {_fmt(report.model_load_time_ms)} |")
    lines.append(f"| Tokenizer Load Time | {_fmt(report.tokenizer_load_time_ms)} |")
    lines.append("")

    if report.end_to_end_stats:
        s = report.end_to_end_stats
        lines.append("## End-to-End Latency (across all timed iterations)")
        lines.append("")
        lines.append("| Statistic | Value (ms) |")
        lines.append("|---|---|")
        lines.append(f"| Count | {s.count} |")
        lines.append(f"| Mean | {_fmt(s.mean_ms)} |")
        lines.append(f"| Median | {_fmt(s.median_ms)} |")
        lines.append(f"| Min | {_fmt(s.min_ms)} |")
        lines.append(f"| Max | {_fmt(s.max_ms)} |")
        lines.append(f"| Std Dev | {_fmt(s.stdev_ms)} |")
        lines.append(f"| P95 | {_fmt(s.p95_ms)} |")
        lines.append(f"| P99 | {_fmt(s.p99_ms)} |")
        lines.append("")

    if report.stage_breakdown:
        sb = report.stage_breakdown
        lines.append("## Stage Breakdown (mean, ms)")
        lines.append("")
        lines.append("| Stage | Mean | P95 |")
        lines.append("|---|---|---|")
        lines.append(
            f"| Preprocessing | {_fmt(sb.preprocess_stats.mean_ms)} | "
            f"{_fmt(sb.preprocess_stats.p95_ms)} |"
        )
        lines.append(
            f"| Inference | {_fmt(sb.inference_stats.mean_ms)} | "
            f"{_fmt(sb.inference_stats.p95_ms)} |"
        )
        lines.append(
            f"| Postprocessing | {_fmt(sb.postprocess_stats.mean_ms)} | "
            f"{_fmt(sb.postprocess_stats.p95_ms)} |"
        )
        lines.append("")

    if report.batch_results:
        lines.append("## Batch Performance")
        lines.append("")
        lines.append(
            "| Batch Size | Mean Latency (ms) | P95 (ms) | Throughput (req/s) | "
            "Tokens/sec | Errors |"
        )
        lines.append("|---|---|---|---|---|---|")
        for b in report.batch_results:
            lines.append(
                f"| {b.batch_size} | {_fmt(b.latency_stats.mean_ms)} | "
                f"{_fmt(b.latency_stats.p95_ms)} | "
                f"{_fmt(b.throughput_req_per_sec)} | {_fmt(b.tokens_per_sec)} | "
                f"{b.errors} |"
            )
        lines.append("")

    if report.memory:
        m = report.memory
        lines.append("## Memory")
        lines.append("")
        lines.append("| Metric | Value (MB) |")
        lines.append("|---|---|")
        lines.append(f"| Peak RAM | {_fmt(m.peak_ram_mb)} |")
        lines.append(f"| Peak GPU (VRAM) | {_fmt(m.peak_gpu_mb)} |")
        lines.append(f"| RAM Delta (load) | {_fmt(m.ram_delta_load_mb)} |")
        lines.append(f"| GPU Delta (load) | {_fmt(m.gpu_delta_load_mb)} |")
        lines.append("")

    lines.append("## Model Facts")
    lines.append("")
    lines.append(f"- **Disk Size**: {_fmt(report.model_disk_size_mb)} MB")
    lines.append(f"- **Parameter Count**: {_fmt(report.param_count)}")
    lines.append("")

    if hw:
        lines.append("## Hardware")
        lines.append("")
        lines.append(f"- **CPU**: {hw.cpu_name} ({hw.cpu_physical_cores} cores / "
                      f"{hw.cpu_logical_threads} threads @ {hw.cpu_frequency_mhz} MHz)")
        lines.append(f"- **RAM**: {hw.total_ram_gb} GB total, {hw.available_ram_gb} GB available")
        if hw.gpus:
            for g in hw.gpus:
                lines.append(
                    f"- **GPU {g.index}**: {g.name}, {g.total_memory_mb} MB VRAM, "
                    f"Compute {g.compute_capability}, CUDA {g.cuda_version}, "
                    f"Driver {g.driver_version}"
                )
        else:
            lines.append("- **GPU**: none detected")
        lines.append(f"- **OS**: {hw.os_name} {hw.os_version} ({hw.architecture})")
        lines.append(f"- **Python**: {hw.python_version}")
        lines.append(f"- **Torch**: {hw.torch_version}")
        lines.append(f"- **Transformers**: {hw.transformers_version}")
        lines.append(f"- **Accelerate**: {hw.accelerate_version}")
        lines.append(f"- **Bitsandbytes**: {hw.bitsandbytes_version}")
        lines.append("")

    lines.append("## Utilization")
    lines.append("")
    lines.append(f"- **Avg CPU**: {_fmt(report.avg_cpu_percent, '%')}")
    lines.append(f"- **Avg GPU**: {_fmt(report.avg_gpu_percent, '%')}")
    lines.append("")

    lines.append("## Recommendations")
    lines.append("")
    for r in report.recommendations:
        lines.append(f"- {r}")
    lines.append("")

    if report.errors:
        lines.append("## Errors / Warnings")
        lines.append("")
        for e in report.errors:
            lines.append(f"- {e}")
        lines.append("")

    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path
