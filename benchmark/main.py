#!/usr/bin/env python3
"""
Command-line entry point for the Hugging Face Model Benchmark Framework.

Examples
--------
Basic run with defaults, model only::

    python -m benchmark.main --model gpt2

Full example::

    python -m benchmark.main \\
        --model meta-llama/Llama-3-8B \\
        --device cuda \\
        --dtype fp16 \\
        --iterations 50 \\
        --warmup 10

Using a YAML config file, with CLI overrides::

    python -m benchmark.main --config config/example_config.yaml --iterations 20
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from benchmark.benchmark_runner import BenchmarkRunner
from benchmark.config.loader import load_config
from benchmark.config.schema import BenchmarkConfig
from benchmark.exceptions import BenchmarkError
from benchmark.reporters import (
    export_csv,
    export_html,
    export_json,
    export_markdown,
    print_console_report,
)
from benchmark.charts import generate_all_charts
from benchmark.utils.logging_setup import setup_logging


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="benchmark",
        description="Production-grade Hugging Face model benchmark framework.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", type=Path, default=None, help="Path to a YAML config file.")
    parser.add_argument("--model", dest="model_id", type=str, default=None, help="Hugging Face model id.")
    parser.add_argument("--task", type=str, default=None, help="Task/pipeline type (default: auto-detect).")
    parser.add_argument("--device", type=str, default=None, choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--dtype", type=str, default=None, choices=["fp32", "fp16", "bf16", "auto"])
    parser.add_argument(
        "--quantization",
        type=str,
        default=None,
        choices=["none", "int8", "int4", "gptq", "awq", "gguf"],
    )
    parser.add_argument("--iterations", type=int, default=None, help="Number of timed benchmark iterations.")
    parser.add_argument("--warmup", type=int, default=None, help="Number of warm-up iterations.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility.")
    parser.add_argument("--max-new-tokens", dest="max_new_tokens", type=int, default=None)
    parser.add_argument(
        "--batch-sizes",
        dest="batch_sizes",
        type=int,
        nargs="+",
        default=None,
        help="One or more batch sizes to benchmark, e.g. --batch-sizes 1 4 8",
    )
    parser.add_argument(
        "--prompts",
        dest="prompts",
        type=str,
        nargs="+",
        default=None,
        help="Prompt pool used for text-based tasks.",
    )
    parser.add_argument(
        "--request-counts",
        dest="request_counts",
        type=int,
        nargs="+",
        default=None,
        help="Stress-test request counts, e.g. --request-counts 1 10 100",
    )
    parser.add_argument("--output-dir", dest="output_dir", type=Path, default=None)
    parser.add_argument("--log-level", dest="log_level", type=str, default=None,
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--trust-remote-code", dest="trust_remote_code", action="store_true", default=None)
    parser.add_argument("--force-redownload", dest="force_redownload", action="store_true", default=None)
    parser.add_argument("--no-charts", dest="no_charts", action="store_true", help="Skip chart generation.")
    return parser


def _run_name(cfg: BenchmarkConfig) -> str:
    safe_model = cfg.model_id.replace("/", "__")
    return safe_model


def main(argv=None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        cfg = load_config(yaml_path=args.config, args=args)
    except Exception as exc:
        print(f"[FATAL] Configuration error: {exc}", file=sys.stderr)
        return 2

    logger = setup_logging(level=cfg.log_level, log_file=cfg.log_file)
    logger.info("Starting benchmark for model: %s", cfg.model_id)
    logger.debug("Resolved configuration: %s", cfg.as_dict())

    run_dir = cfg.output_dir / _run_name(cfg)
    run_dir.mkdir(parents=True, exist_ok=True)

    try:
        runner = BenchmarkRunner(cfg)
        report = runner.run()
    except BenchmarkError as exc:
        logger.error("Benchmark failed: %s", exc)
        print(f"[FATAL] {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # pragma: no cover - last-resort safety net
        logger.exception("Unexpected error during benchmark run.")
        print(f"[FATAL] Unexpected error: {exc}", file=sys.stderr)
        return 1

    if cfg.console_table:
        print_console_report(report)

    if cfg.export_json:
        path = export_json(report, run_dir / "report.json")
        logger.info("JSON report written to %s", path)
    if cfg.export_csv:
        path = export_csv(report, run_dir / "report.csv")
        logger.info("CSV report written to %s", path)
    if cfg.export_markdown:
        path = export_markdown(report, run_dir / "report.md")
        logger.info("Markdown report written to %s", path)
    if cfg.export_html:
        path = export_html(report, run_dir / "report.html")
        logger.info("HTML report written to %s", path)
    if cfg.export_charts and not args.no_charts:
        charts = generate_all_charts(report, run_dir / "charts")
        logger.info("Generated %d charts in %s", len(charts), run_dir / "charts")

    if report.errors:
        logger.warning("Benchmark completed with %d recorded error(s).", len(report.errors))

    return 0


if __name__ == "__main__":
    sys.exit(main())
