"""YAML + CLI configuration loading and merging."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

from benchmark.config.schema import BenchmarkConfig


def load_yaml(path: Path) -> Dict[str, Any]:
    """Load a YAML file into a plain dict. Returns {} if path is None."""
    if path is None:
        return {}
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Top-level YAML content in {path} must be a mapping.")
    return data


def merge_cli_overrides(
    base: Dict[str, Any], args: argparse.Namespace
) -> Dict[str, Any]:
    """Overlay non-None CLI arguments onto a base config dict.

    Only CLI arguments that were actually supplied (i.e. not left at
    their ``None`` default) override the YAML/base values, so a user
    can specify most settings in YAML and only tweak a couple from the
    command line.
    """
    merged = dict(base)
    cli_dict = vars(args)
    # Fields that map 1:1 between CLI dest names and config keys.
    passthrough_keys = {
        "model_id",
        "task",
        "device",
        "dtype",
        "quantization",
        "iterations",
        "warmup",
        "seed",
        "max_new_tokens",
        "output_dir",
        "log_level",
        "trust_remote_code",
        "force_redownload",
    }
    for key in passthrough_keys:
        val = cli_dict.get(key)
        if val is not None:
            merged[key] = val

    if cli_dict.get("batch_sizes"):
        merged["batch_sizes"] = cli_dict["batch_sizes"]
    if cli_dict.get("prompts"):
        merged["prompts"] = cli_dict["prompts"]
    if cli_dict.get("request_counts"):
        merged["request_counts"] = cli_dict["request_counts"]

    return merged


def load_config(
    yaml_path: Optional[Path] = None, args: Optional[argparse.Namespace] = None
) -> BenchmarkConfig:
    """Build a validated :class:`BenchmarkConfig` from YAML + CLI args.

    Either argument may be omitted; at minimum ``model_id`` must end up
    present in one of the two sources or construction will raise.
    """
    base = load_yaml(yaml_path) if yaml_path else {}
    if args is not None:
        base = merge_cli_overrides(base, args)
    return BenchmarkConfig(**base)
