"""
Task-aware inference execution with stage-level timing.

Each call to :func:`run_single_inference` executes exactly one
preprocess -> inference -> postprocess cycle for one prompt/batch and
returns a :class:`InferenceResult` carrying the timing for each stage
plus the raw output, so that callers can aggregate however they like
(single request, batch, concurrent, stress test, etc).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, List, Optional

from benchmark.config.schema import BenchmarkConfig, TaskType
from benchmark.exceptions import OutOfMemoryError
from benchmark.latency import Timer, cuda_synchronize

logger = logging.getLogger("benchmark.inference")

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore


@dataclass
class InferenceResult:
    """Timing + output for a single preprocess/inference/postprocess cycle."""

    preprocess_ms: float
    inference_ms: float
    postprocess_ms: float
    end_to_end_ms: float
    output_tokens: int = 0
    input_tokens: int = 0
    output: Any = None
    error: Optional[str] = None

    @property
    def tokens_per_sec(self) -> float:
        if self.inference_ms <= 0:
            return 0.0
        return self.output_tokens / (self.inference_ms / 1000.0)


def _inference_mode_context(cfg: BenchmarkConfig):
    if cfg.use_inference_mode and torch is not None:
        return torch.inference_mode()
    if torch is not None:
        return torch.no_grad()
    import contextlib

    return contextlib.nullcontext()


def _run_text_generation(
    model, tokenizer, prompts: List[str], device: str, cfg: BenchmarkConfig
) -> InferenceResult:
    e2e_timer = Timer(sync_cuda=True, device=device)
    with e2e_timer:
        with Timer(sync_cuda=True, device=device) as pre_t:
            inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            input_tokens = int(inputs["input_ids"].numel())

        with Timer(sync_cuda=True, device=device) as inf_t:
            with _inference_mode_context(cfg):
                gen_kwargs = dict(
                    max_new_tokens=cfg.max_new_tokens,
                    do_sample=False,
                    num_beams=1,
                )
                if cfg.use_amp and device == "cuda":
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        output_ids = model.generate(**inputs, **gen_kwargs)
                else:
                    output_ids = model.generate(**inputs, **gen_kwargs)

        with Timer(sync_cuda=True, device=device) as post_t:
            decoded = tokenizer.batch_decode(output_ids, skip_special_tokens=True)
            output_tokens = int(output_ids.numel()) - input_tokens

    return InferenceResult(
        preprocess_ms=pre_t.elapsed_ms,
        inference_ms=inf_t.elapsed_ms,
        postprocess_ms=post_t.elapsed_ms,
        end_to_end_ms=e2e_timer.elapsed_ms,
        output_tokens=max(output_tokens, 0),
        input_tokens=input_tokens,
        output=decoded,
    )


def _run_feature_extraction(
    model, tokenizer, prompts: List[str], device: str, cfg: BenchmarkConfig
) -> InferenceResult:
    e2e_timer = Timer(sync_cuda=True, device=device)
    with e2e_timer:
        with Timer(sync_cuda=True, device=device) as pre_t:
            inputs = tokenizer(
                prompts, return_tensors="pt", padding=True, truncation=True
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            input_tokens = int(inputs["input_ids"].numel())

        with Timer(sync_cuda=True, device=device) as inf_t:
            with _inference_mode_context(cfg):
                output = model(**inputs)

        with Timer(sync_cuda=True, device=device) as post_t:
            # Mean-pool the last hidden state as a representative
            # embedding-style postprocessing step.
            last_hidden = output.last_hidden_state
            embeddings = last_hidden.mean(dim=1)
            result_payload = embeddings.detach().cpu()

    return InferenceResult(
        preprocess_ms=pre_t.elapsed_ms,
        inference_ms=inf_t.elapsed_ms,
        postprocess_ms=post_t.elapsed_ms,
        end_to_end_ms=e2e_timer.elapsed_ms,
        output_tokens=0,
        input_tokens=input_tokens,
        output=result_payload,
    )


def _run_generic_automodel(
    model, tokenizer, prompts: List[str], device: str, cfg: BenchmarkConfig
) -> InferenceResult:
    """Fallback path for any AutoModel that accepts tokenized text input."""
    return _run_feature_extraction(model, tokenizer, prompts, device, cfg)


_TASK_DISPATCH = {
    TaskType.TEXT_GENERATION: _run_text_generation,
    TaskType.FEATURE_EXTRACTION: _run_feature_extraction,
    TaskType.SENTENCE_EMBEDDING: _run_feature_extraction,
    TaskType.AUTO_MODEL: _run_generic_automodel,
    TaskType.TEXT_CLASSIFICATION: _run_feature_extraction,
}


def run_single_inference(
    model,
    tokenizer,
    prompts: List[str],
    device: str,
    cfg: BenchmarkConfig,
    task: TaskType,
) -> InferenceResult:
    """Execute one timed preprocess/inference/postprocess cycle.

    Any CUDA OOM is caught and converted into an :class:`InferenceResult`
    with ``error`` set, rather than propagating and killing the whole
    benchmark run.
    """
    handler = _TASK_DISPATCH.get(task)
    if handler is None:
        raise ValueError(
            f"No inference handler registered for task '{task.value}'. "
            "Supported tasks: " + ", ".join(t.value for t in _TASK_DISPATCH)
        )
    try:
        return handler(model, tokenizer, prompts, device, cfg)
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()
            logger.error("CUDA OOM during inference: %s", exc)
            return InferenceResult(
                preprocess_ms=0.0,
                inference_ms=0.0,
                postprocess_ms=0.0,
                end_to_end_ms=0.0,
                error=f"OutOfMemoryError: {exc}",
            )
        raise
