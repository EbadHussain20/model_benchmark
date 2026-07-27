"""
Model and tokenizer loading with automatic task/pipeline detection.

This module is intentionally the only place in the codebase that
imports ``transformers`` model/pipeline classes directly, so that
supporting a new model family or task later means touching one file.
"""
from __future__ import annotations

import logging
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Tuple

from benchmark.config.schema import BenchmarkConfig, DType, QuantizationMethod, TaskType
from benchmark.exceptions import (
    ModelDownloadError,
    UnsupportedModelError,
)
from benchmark.latency import Timer

logger = logging.getLogger("benchmark.loaders")

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore


_DTYPE_MAP = {
    DType.FP32: "float32",
    DType.FP16: "float16",
    DType.BF16: "bfloat16",
    DType.AUTO: "auto",
}


@dataclass
class LoadedModel:
    """Bundle of everything produced by loading a model for benchmarking."""

    model: Any
    tokenizer_or_processor: Optional[Any]
    pipeline: Optional[Any]
    task: TaskType
    device: str
    download_time_ms: float
    load_time_ms: float
    tokenizer_load_time_ms: float
    model_disk_size_mb: float
    param_count: Optional[int] = None


def resolve_device(requested: str) -> str:
    """Resolve 'auto' to the best available device string."""
    if requested != "auto":
        return requested
    if torch is not None and torch.cuda.is_available():
        return "cuda"
    if torch is not None and getattr(torch.backends, "mps", None) is not None:
        if torch.backends.mps.is_available():
            return "mps"
    return "cpu"


def _resolve_torch_dtype(dtype: DType):
    if torch is None:
        return None
    name = _DTYPE_MAP[dtype]
    if name == "auto":
        return "auto"
    return getattr(torch, name)


def _detect_task(model_id: str, trust_remote_code: bool) -> TaskType:
    """Inspect the model's config to guess the correct task/pipeline."""
    try:
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(
            model_id, trust_remote_code=trust_remote_code
        )
        architectures = getattr(config, "architectures", None) or []
        arch_str = " ".join(architectures).lower()
        model_type = getattr(config, "model_type", "").lower()

        if any(k in arch_str for k in ["forcausallm", "gpt", "llama", "opt", "bloom"]):
            return TaskType.TEXT_GENERATION
        if "sentence" in model_id.lower() or model_type in {"bert", "roberta", "distilbert"}:
            # Ambiguous: could be classification or embeddings; default to
            # feature extraction which is the safer, more general choice.
            if any(k in arch_str for k in ["forsequenceclassification"]):
                return TaskType.TEXT_CLASSIFICATION
            return TaskType.FEATURE_EXTRACTION
        if any(k in arch_str for k in ["forimageclassification", "vit", "resnet"]):
            return TaskType.IMAGE_CLASSIFICATION
        if "whisper" in model_type or "speech" in arch_str:
            return TaskType.AUTOMATIC_SPEECH_RECOGNITION
        if any(k in arch_str for k in ["forcausallm"]):
            return TaskType.TEXT_GENERATION
        return TaskType.AUTO_MODEL
    except Exception as exc:
        logger.warning(
            "Automatic task detection failed for %s (%s); "
            "falling back to text-generation.",
            model_id,
            exc,
        )
        return TaskType.TEXT_GENERATION


def _estimate_cached_model_size_mb(model_id: str) -> float:
    """Sum the size of a model's files inside the local HF cache."""
    try:
        from huggingface_hub import scan_cache_dir

        cache_info = scan_cache_dir()
        for repo in cache_info.repos:
            if repo.repo_id == model_id:
                return round(repo.size_on_disk / (1024 ** 2), 2)
    except Exception as exc:  # pragma: no cover
        logger.debug("Cache size scan failed: %s", exc)
    return 0.0


def _quantization_kwargs(cfg: BenchmarkConfig) -> dict:
    """Translate the requested quantization method into loader kwargs."""
    if cfg.quantization == QuantizationMethod.NONE:
        return {}
    if cfg.quantization in (QuantizationMethod.INT8, QuantizationMethod.INT4):
        try:
            from transformers import BitsAndBytesConfig
        except ImportError as exc:
            raise UnsupportedModelError(
                "bitsandbytes/transformers quantization support is not "
                "installed. Run `pip install bitsandbytes` to use "
                "int8/int4 quantization."
            ) from exc
        if cfg.quantization == QuantizationMethod.INT8:
            return {"quantization_config": BitsAndBytesConfig(load_in_8bit=True)}
        return {
            "quantization_config": BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=getattr(torch, "float16", None),
            )
        }
    if cfg.quantization in (QuantizationMethod.GPTQ, QuantizationMethod.AWQ):
        # These rely on the model repo itself being pre-quantized; the
        # correct backend is auto-selected by `transformers` as long as
        # auto-gptq / autoawq is installed. No extra kwargs required.
        return {}
    if cfg.quantization == QuantizationMethod.GGUF:
        raise UnsupportedModelError(
            "GGUF loading requires llama-cpp-python or ctransformers and "
            "is not supported through the transformers AutoModel path. "
            "Please use a llama.cpp-based runner for GGUF models."
        )
    return {}


def load_model_and_tokenizer(cfg: BenchmarkConfig) -> LoadedModel:
    """Download (if needed) and load a model + tokenizer/processor.

    Measures download time and load time separately: if the model is
    already cached locally, download time will be ~0 and this is
    reported honestly rather than faked.
    """
    from huggingface_hub import HfApi
    from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModel

    device = resolve_device(cfg.device.value)
    task = cfg.task
    if task == TaskType.AUTO:
        task = _detect_task(cfg.model_id, cfg.trust_remote_code)
        logger.info("Auto-detected task: %s", task.value)

    torch_dtype = _resolve_torch_dtype(cfg.dtype)
    quant_kwargs = _quantization_kwargs(cfg)

    # --- Download phase --------------------------------------------------
    download_ms = 0.0
    try:
        with Timer() as t:
            from huggingface_hub import snapshot_download

            snapshot_download(
                repo_id=cfg.model_id,
                revision=cfg.revision,
                token=cfg.hf_token,
                force_download=cfg.force_redownload,
            )
        download_ms = t.elapsed_ms
    except Exception as exc:
        raise ModelDownloadError(
            f"Failed to download model '{cfg.model_id}': {exc}"
        ) from exc

    model_disk_size_mb = _estimate_cached_model_size_mb(cfg.model_id)

    # --- Tokenizer / processor load ---------------------------------------
    tokenizer = None
    tok_load_ms = 0.0
    try:
        with Timer() as t:
            if task == TaskType.IMAGE_CLASSIFICATION:
                from transformers import AutoImageProcessor

                tokenizer = AutoImageProcessor.from_pretrained(
                    cfg.model_id, trust_remote_code=cfg.trust_remote_code
                )
            elif task == TaskType.AUTOMATIC_SPEECH_RECOGNITION:
                from transformers import AutoProcessor

                tokenizer = AutoProcessor.from_pretrained(
                    cfg.model_id, trust_remote_code=cfg.trust_remote_code
                )
            else:
                tokenizer = AutoTokenizer.from_pretrained(
                    cfg.model_id, trust_remote_code=cfg.trust_remote_code
                )
        tok_load_ms = t.elapsed_ms
    except Exception as exc:
        logger.warning("Tokenizer/processor load failed: %s", exc)

    # Many causal-LM tokenizers (GPT-2, GPT-Neo, OPT, etc.) ship without a
    # dedicated pad token since they were never trained with padding. Batched
    # inference requires one, so fall back to the EOS token (the standard,
    # widely-used convention) whenever it's missing.
    if (
        tokenizer is not None
        and getattr(tokenizer, "pad_token", None) is None
        and getattr(tokenizer, "eos_token", None) is not None
    ):
        logger.info(
            "Tokenizer for '%s' has no pad_token; defaulting to eos_token.",
            cfg.model_id,
        )
        tokenizer.pad_token = tokenizer.eos_token

    # --- Model load ---------------------------------------------------
    try:
        with Timer() as t:
            common_kwargs = dict(
                trust_remote_code=cfg.trust_remote_code,
                **quant_kwargs,
            )
            if torch_dtype is not None:
                common_kwargs["torch_dtype"] = torch_dtype

            if task == TaskType.TEXT_GENERATION:
                model = AutoModelForCausalLM.from_pretrained(
                    cfg.model_id, **common_kwargs
                )
            elif task == TaskType.IMAGE_CLASSIFICATION:
                from transformers import AutoModelForImageClassification

                model = AutoModelForImageClassification.from_pretrained(
                    cfg.model_id, **common_kwargs
                )
            elif task == TaskType.AUTOMATIC_SPEECH_RECOGNITION:
                from transformers import AutoModelForSpeechSeq2Seq

                model = AutoModelForSpeechSeq2Seq.from_pretrained(
                    cfg.model_id, **common_kwargs
                )
            elif task == TaskType.TEXT_CLASSIFICATION:
                from transformers import AutoModelForSequenceClassification

                model = AutoModelForSequenceClassification.from_pretrained(
                    cfg.model_id, **common_kwargs
                )
            else:
                # FEATURE_EXTRACTION / SENTENCE_EMBEDDING / AUTO_MODEL
                model = AutoModel.from_pretrained(cfg.model_id, **common_kwargs)

            if not quant_kwargs:  # quantized models manage their own placement
                model = model.to(device)
            model.eval()

            # Keep the model's generation config in sync with the pad-token
            # fallback applied above, or `generate()` will warn/misbehave
            # on tokenizers (GPT-2 and friends) that had no pad token.
            if (
                tokenizer is not None
                and getattr(tokenizer, "pad_token_id", None) is not None
                and hasattr(model, "config")
            ):
                model.config.pad_token_id = tokenizer.pad_token_id

            if cfg.use_better_transformer:
                try:
                    model = model.to_bettertransformer()
                except Exception as exc:
                    logger.warning("BetterTransformer conversion failed: %s", exc)

            if cfg.use_torch_compile:
                try:
                    model = torch.compile(model)
                except Exception as exc:
                    logger.warning("torch.compile failed: %s", exc)

        load_ms = t.elapsed_ms
    except Exception as exc:
        raise UnsupportedModelError(
            f"Failed to load model '{cfg.model_id}' for task "
            f"'{task.value}': {exc}"
        ) from exc

    param_count = None
    try:
        param_count = sum(p.numel() for p in model.parameters())
    except Exception:  # pragma: no cover
        pass

    return LoadedModel(
        model=model,
        tokenizer_or_processor=tokenizer,
        pipeline=None,
        task=task,
        device=device,
        download_time_ms=download_ms,
        load_time_ms=load_ms,
        tokenizer_load_time_ms=tok_load_ms,
        model_disk_size_mb=model_disk_size_mb,
        param_count=param_count,
    )
