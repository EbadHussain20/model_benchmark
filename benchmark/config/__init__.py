"""Configuration package: schema + YAML/CLI loading."""
from benchmark.config.schema import (
    BenchmarkConfig,
    DeviceType,
    DType,
    QuantizationMethod,
    TaskType,
)
from benchmark.config.loader import load_config, merge_cli_overrides

__all__ = [
    "BenchmarkConfig",
    "DeviceType",
    "DType",
    "QuantizationMethod",
    "TaskType",
    "load_config",
    "merge_cli_overrides",
]
