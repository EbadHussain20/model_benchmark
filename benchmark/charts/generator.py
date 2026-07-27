"""
Generate PNG charts summarizing a benchmark run using matplotlib.

Uses the non-interactive 'Agg' backend so this works headlessly on
servers with no display, and never raises if matplotlib is missing --
chart generation is a nice-to-have, not a hard requirement for a
benchmark run to succeed.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

from benchmark.metrics import BenchmarkReport

logger = logging.getLogger("benchmark.charts")


def generate_all_charts(report: BenchmarkReport, output_dir: Path) -> Dict[str, Path]:
    """Generate the standard chart set and return a name -> path mapping.

    Returns an empty dict (with a logged warning) if matplotlib is not
    installed, so callers don't need to special-case this.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not installed; skipping chart generation.")
        return {}

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    generated: Dict[str, Path] = {}

    # 1. Latency histogram -------------------------------------------------
    if report.end_to_end_stats and report.end_to_end_stats.samples_ms:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(report.end_to_end_stats.samples_ms, bins=20, color="#6ea8fe", edgecolor="#1c2130")
        ax.set_xlabel("End-to-end latency (ms)")
        ax.set_ylabel("Frequency")
        ax.set_title(f"Latency Histogram — {report.model_id}")
        fig.tight_layout()
        path = output_dir / "latency_histogram.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        generated["latency_histogram"] = path

    # 2. Latency distribution (box-ish line over samples) -----------------
    if report.end_to_end_stats and report.end_to_end_stats.samples_ms:
        fig, ax = plt.subplots(figsize=(8, 5))
        samples = report.end_to_end_stats.samples_ms
        ax.plot(range(len(samples)), samples, color="#4ade80", linewidth=1)
        ax.axhline(report.end_to_end_stats.mean_ms, color="#fbbf24", linestyle="--", label="mean")
        ax.axhline(report.end_to_end_stats.p95_ms, color="#f87171", linestyle="--", label="p95")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Latency (ms)")
        ax.set_title(f"Latency Over Iterations — {report.model_id}")
        ax.legend()
        fig.tight_layout()
        path = output_dir / "latency_distribution.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        generated["latency_distribution"] = path

    # 3. Batch throughput bar chart ------------------------------------
    if report.batch_results:
        fig, ax = plt.subplots(figsize=(8, 5))
        sizes = [str(b.batch_size) for b in report.batch_results]
        throughput = [b.throughput_req_per_sec for b in report.batch_results]
        ax.bar(sizes, throughput, color="#6ea8fe")
        ax.set_xlabel("Batch size")
        ax.set_ylabel("Throughput (req/sec)")
        ax.set_title(f"Throughput by Batch Size — {report.model_id}")
        fig.tight_layout()
        path = output_dir / "throughput_by_batch.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        generated["throughput_by_batch"] = path

    # 4. Tokens/sec by batch size -----------------------------------------
    if report.batch_results:
        fig, ax = plt.subplots(figsize=(8, 5))
        sizes = [str(b.batch_size) for b in report.batch_results]
        toks = [b.tokens_per_sec for b in report.batch_results]
        ax.bar(sizes, toks, color="#4ade80")
        ax.set_xlabel("Batch size")
        ax.set_ylabel("Tokens/sec")
        ax.set_title(f"Token Generation Speed — {report.model_id}")
        fig.tight_layout()
        path = output_dir / "tokens_per_sec.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        generated["tokens_per_sec"] = path

    # 5. Memory usage bar chart ---------------------------------------------
    if report.memory:
        fig, ax = plt.subplots(figsize=(7, 5))
        labels = ["Peak RAM", "Peak VRAM"]
        values = [report.memory.peak_ram_mb, report.memory.peak_gpu_mb]
        ax.bar(labels, values, color=["#fbbf24", "#f87171"])
        ax.set_ylabel("MB")
        ax.set_title(f"Peak Memory Usage — {report.model_id}")
        fig.tight_layout()
        path = output_dir / "memory_usage.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        generated["memory_usage"] = path

    # 6. Stage timing breakdown -----------------------------------------
    if report.stage_breakdown:
        sb = report.stage_breakdown
        fig, ax = plt.subplots(figsize=(7, 5))
        labels = ["Preprocess", "Inference", "Postprocess"]
        values = [
            sb.preprocess_stats.mean_ms,
            sb.inference_stats.mean_ms,
            sb.postprocess_stats.mean_ms,
        ]
        ax.bar(labels, values, color="#6ea8fe")
        ax.set_ylabel("Mean time (ms)")
        ax.set_title(f"Stage Timing Breakdown — {report.model_id}")
        fig.tight_layout()
        path = output_dir / "stage_breakdown.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        generated["stage_breakdown"] = path

    # 7. Timing milestones timeline ----------------------------------------
    fig, ax = plt.subplots(figsize=(8, 4))
    milestones = ["Download", "Model Load", "Tokenizer Load", "Cold Start", "Warm Start"]
    values = [
        report.download_time_ms,
        report.model_load_time_ms,
        report.tokenizer_load_time_ms,
        report.cold_start_ms,
        report.warm_start_ms,
    ]
    ax.barh(milestones, values, color="#a78bfa")
    ax.set_xlabel("Time (ms)")
    ax.set_title(f"Timing Milestones — {report.model_id}")
    fig.tight_layout()
    path = output_dir / "timing_milestones.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    generated["timing_milestones"] = path

    return generated
