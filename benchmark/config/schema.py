"""
Configuration schema for the benchmark framework.

All user-tunable parameters live in a single, strongly-typed
``BenchmarkConfig`` dataclass. Nothing else in the codebase should
read raw dicts for configuration -- everything flows through this
object so that defaults, validation, and serialization live in one
place.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import List, Optional


class DeviceType(str, Enum):
    """Target compute device for model execution."""

    AUTO = "auto"
    CPU = "cpu"
    CUDA = "cuda"
    MPS = "mps"


class DType(str, Enum):
    """Numeric precision used to load / run the model."""

    FP32 = "fp32"
    FP16 = "fp16"
    BF16 = "bf16"
    AUTO = "auto"


class QuantizationMethod(str, Enum):
    """Supported quantization / compression strategies."""

    NONE = "none"
    INT8 = "int8"
    INT4 = "int4"
    GPTQ = "gptq"
    AWQ = "awq"
    GGUF = "gguf"


class TaskType(str, Enum):
    """Pipeline / task category. AUTO triggers automatic detection."""

    AUTO = "auto"
    TEXT_GENERATION = "text-generation"
    FEATURE_EXTRACTION = "feature-extraction"
    SENTENCE_EMBEDDING = "sentence-embedding"
    IMAGE_CLASSIFICATION = "image-classification"
    AUTOMATIC_SPEECH_RECOGNITION = "automatic-speech-recognition"
    TEXT_CLASSIFICATION = "text-classification"
    AUTO_MODEL = "auto-model"


@dataclass
class BenchmarkConfig:
    """Complete, validated configuration for a single benchmark run.

    This is the single source of truth consumed by every stage of the
    pipeline (loading, warm-up, timed runs, memory profiling,
    reporting). Instances are normally constructed via
    :func:`benchmark.config.loader.load_config`, which merges a YAML
    file with CLI overrides and then validates the result.
    """

    # --- Model identity -------------------------------------------------
    model_id: str
    task: TaskType = TaskType.AUTO
    revision: Optional[str] = None

    # --- Hardware / precision --------------------------------------------
    device: DeviceType = DeviceType.AUTO
    dtype: DType = DType.AUTO
    quantization: QuantizationMethod = QuantizationMethod.NONE

    # --- Benchmark methodology -------------------------------------------
    iterations: int = 30
    warmup: int = 5
    seed: int = 42

    # --- Workload shape ----------------------------------------------------
    prompts: List[str] = field(
        default_factory=lambda: [
            "Explain the theory of relativity in simple terms.",
            "Write a short poem about the ocean.",
            "What are the main causes of climate change?",
        ]
    )
    batch_sizes: List[int] = field(default_factory=lambda: [1])
    max_new_tokens: int = 64
    context_lengths: Optional[List[int]] = None  # None => skip context sweep

    # --- Stress testing ------------------------------------------------
    request_counts: List[int] = field(default_factory=lambda: [1])
    concurrency: int = 1

    # --- Performance optimizations --------------------------------------
    use_inference_mode: bool = True
    use_torch_compile: bool = False
    use_flash_attention: bool = False
    use_better_transformer: bool = False
    use_amp: bool = False

    # --- Output -----------------------------------------------------------
    output_dir: Path = Path("./benchmark_results")
    export_csv: bool = True
    export_json: bool = True
    export_markdown: bool = True
    export_html: bool = True
    export_charts: bool = True
    console_table: bool = True

    # --- Logging ------------------------------------------------------
    log_level: str = "INFO"
    log_file: Optional[Path] = None

    # --- Misc -------------------------------------------------------------
    trust_remote_code: bool = False
    hf_token: Optional[str] = None
    force_redownload: bool = False

    def __post_init__(self) -> None:
        self.output_dir = Path(self.output_dir)
        if self.log_file is not None:
            self.log_file = Path(self.log_file)
        self._validate()

    def _validate(self) -> None:
        if not self.model_id or not isinstance(self.model_id, str):
            raise ValueError("`model_id` must be a non-empty string.")
        if self.iterations <= 0:
            raise ValueError("`iterations` must be a positive integer.")
        if self.warmup < 0:
            raise ValueError("`warmup` cannot be negative.")
        if self.max_new_tokens <= 0:
            raise ValueError("`max_new_tokens` must be positive.")
        if not self.prompts:
            raise ValueError("`prompts` must contain at least one entry.")
        if any(b <= 0 for b in self.batch_sizes):
            raise ValueError("`batch_sizes` entries must be positive.")
        if any(r <= 0 for r in self.request_counts):
            raise ValueError("`request_counts` entries must be positive.")
        if self.concurrency <= 0:
            raise ValueError("`concurrency` must be positive.")

        for enum_cls, val, name in (
            (DeviceType, self.device, "device"),
            (DType, self.dtype, "dtype"),
            (QuantizationMethod, self.quantization, "quantization"),
            (TaskType, self.task, "task"),
        ):
            if not isinstance(val, enum_cls):
                try:
                    setattr(self, name, enum_cls(val))
                except ValueError as exc:
                    valid = [e.value for e in enum_cls]
                    raise ValueError(
                        f"Invalid value {val!r} for `{name}`. Valid options: {valid}"
                    ) from exc

    def as_dict(self) -> dict:
        """Return a JSON-serializable dict representation."""
        d = dataclasses.asdict(self)
        d["device"] = self.device.value
        d["dtype"] = self.dtype.value
        d["quantization"] = self.quantization.value
        d["task"] = self.task.value
        d["output_dir"] = str(self.output_dir)
        d["log_file"] = str(self.log_file) if self.log_file else None
        return d
