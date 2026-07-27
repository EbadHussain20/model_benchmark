"""Print a compact, readable summary of a BenchmarkReport to the console."""
from __future__ import annotations

from benchmark.metrics import BenchmarkReport

_WIDTH = 70


def _line(char: str = "-") -> str:
    return char * _WIDTH


def _row(label: str, value: str) -> str:
    return f"  {label:<32}{value:>{_WIDTH - 34}}"


def print_console_report(report: BenchmarkReport) -> None:
    print(_line("="))
    print(f"  BENCHMARK REPORT: {report.model_id}")
    print(_line("="))
    print(_row("Task", report.task))
    print(_row("Device", report.device))
    print(_row("Precision", report.dtype))
    print(_row("Quantization", report.quantization))
    print(_row("Performance Score", f"{report.performance_score:.1f} / 100"))
    print(_line())
    print("  TIMING MILESTONES (ms)")
    print(_row("Cold Start", f"{report.cold_start_ms:.2f}"))
    print(_row("Warm Start", f"{report.warm_start_ms:.2f}"))
    print(_row("Download Time", f"{report.download_time_ms:.2f}"))
    print(_row("Model Load Time", f"{report.model_load_time_ms:.2f}"))
    print(_row("Tokenizer Load Time", f"{report.tokenizer_load_time_ms:.2f}"))

    if report.end_to_end_stats:
        s = report.end_to_end_stats
        print(_line())
        print("  END-TO-END LATENCY (ms)")
        print(_row("Mean", f"{s.mean_ms:.2f}"))
        print(_row("Median", f"{s.median_ms:.2f}"))
        print(_row("Min / Max", f"{s.min_ms:.2f} / {s.max_ms:.2f}"))
        print(_row("Std Dev", f"{s.stdev_ms:.2f}"))
        print(_row("P95", f"{s.p95_ms:.2f}"))
        print(_row("P99", f"{s.p99_ms:.2f}"))

    if report.batch_results:
        print(_line())
        print("  BATCH PERFORMANCE")
        header = f"  {'Batch':<8}{'Mean(ms)':<12}{'Thpt(req/s)':<14}{'Tok/s':<10}{'Errors':<8}"
        print(header)
        for b in report.batch_results:
            print(
                f"  {b.batch_size:<8}{b.latency_stats.mean_ms:<12.2f}"
                f"{b.throughput_req_per_sec:<14.2f}{b.tokens_per_sec:<10.2f}"
                f"{b.errors:<8}"
            )

    if report.memory:
        print(_line())
        print("  MEMORY")
        print(_row("Peak RAM (MB)", f"{report.memory.peak_ram_mb:.1f}"))
        print(_row("Peak VRAM (MB)", f"{report.memory.peak_gpu_mb:.1f}"))

    print(_line())
    print("  UTILIZATION")
    print(_row("Avg CPU %", f"{report.avg_cpu_percent:.1f}"))
    gpu_pct = f"{report.avg_gpu_percent:.1f}" if report.avg_gpu_percent is not None else "N/A"
    print(_row("Avg GPU %", gpu_pct))

    print(_line())
    print("  RECOMMENDATIONS")
    for r in report.recommendations:
        print(f"  - {r}")

    if report.errors:
        print(_line())
        print("  ERRORS / WARNINGS")
        for e in report.errors:
            print(f"  ! {e}")

    print(_line("="))
