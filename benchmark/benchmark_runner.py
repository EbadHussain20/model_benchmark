"""
Core orchestration: :class:`BenchmarkRunner` ties together hardware
detection, model loading, warm-up, timed benchmark runs, memory
profiling, and final report assembly.
"""
from __future__ import annotations

import logging
import statistics
from typing import List, Optional

from benchmark.config.schema import BenchmarkConfig, TaskType
from benchmark.exceptions import BenchmarkError
from benchmark.hardware import collect_hardware_metadata
from benchmark.inference import run_single_inference
from benchmark.latency import Timer, compute_latency_stats
from benchmark.loaders import load_model_and_tokenizer
from benchmark.memory import MemoryProfiler
from benchmark.metrics import BatchResult, BenchmarkReport, MemoryReport, StageBreakdown
from benchmark.profiler import UtilizationSampler
from benchmark.utils.scoring import compute_performance_score, generate_recommendations
from benchmark.utils.seeding import set_seed

logger = logging.getLogger("benchmark.runner")


class BenchmarkRunner:
    """Runs a complete, repeatable benchmark for one model configuration.

    Typical usage::

        cfg = load_config(yaml_path=Path("config.yaml"))
        runner = BenchmarkRunner(cfg)
        report = runner.run()
    """

    def __init__(self, config: BenchmarkConfig):
        self.cfg = config
        self.mem_profiler = MemoryProfiler()
        self.hardware = collect_hardware_metadata()

    def run(self) -> BenchmarkReport:
        """Execute the full benchmark pipeline and return a report.

        Any stage failure is caught and surfaced inside the returned
        report's ``errors`` list rather than raising, per the
        framework's "never crash" requirement -- with the sole
        exception of configuration errors, which fail fast since they
        indicate the run cannot produce meaningful results at all.
        """
        set_seed(self.cfg.seed)
        errors: List[str] = []

        report = BenchmarkReport(
            model_id=self.cfg.model_id,
            task=self.cfg.task.value,
            device=self.cfg.device.value,
            dtype=self.cfg.dtype.value,
            quantization=self.cfg.quantization.value,
            hardware=self.hardware,
        )

        # --- Cold start: full process from a clean state ------------------
        # We treat "cold start" as: download (if needed) + model load +
        # tokenizer load + the FIRST inference call, all timed together,
        # since that is what a user actually experiences on first request.
        self.mem_profiler.reset_peaks()
        mem_before_load = self.mem_profiler.snapshot()

        try:
            with Timer() as cold_timer:
                loaded = load_model_and_tokenizer(self.cfg)
        except BenchmarkError as exc:
            logger.error("Model loading failed: %s", exc)
            report.errors.append(str(exc))
            return report

        mem_after_load = self.mem_profiler.snapshot()
        mem_delta_load = self.mem_profiler.delta(mem_before_load, mem_after_load)

        report.download_time_ms = loaded.download_time_ms
        report.model_load_time_ms = loaded.load_time_ms
        report.tokenizer_load_time_ms = loaded.tokenizer_load_time_ms
        report.model_disk_size_mb = loaded.model_disk_size_mb
        report.param_count = loaded.param_count

        model = loaded.model
        tokenizer = loaded.tokenizer_or_processor
        device = loaded.device
        task = loaded.task
        report.task = task.value

        # First (cold) inference call, folded into the cold-start milestone.
        first_prompt = [self.cfg.prompts[0]]
        try:
            cold_infer = run_single_inference(
                model, tokenizer, first_prompt, device, self.cfg, task
            )
            if cold_infer.error:
                errors.append(cold_infer.error)
        except Exception as exc:  # pragma: no cover - defensive
            logger.error("Cold-start inference failed: %s", exc)
            errors.append(f"Cold-start inference error: {exc}")
            cold_infer = None

        report.cold_start_ms = (
            cold_timer.elapsed_ms + (cold_infer.end_to_end_ms if cold_infer else 0.0)
        )

        # --- Warm-up runs ---------------------------------------------------
        sampler = UtilizationSampler(interval_s=0.2)
        sampler.start()
        try:
            for _ in range(self.cfg.warmup):
                run_single_inference(
                    model, tokenizer, first_prompt, device, self.cfg, task
                )

            # Warm start: timed single inference immediately after warm-up,
            # representing steady-state first-request latency.
            with Timer(sync_cuda=True, device=device) as warm_timer:
                warm_result = run_single_inference(
                    model, tokenizer, first_prompt, device, self.cfg, task
                )
            report.warm_start_ms = warm_timer.elapsed_ms
            if warm_result.error:
                errors.append(warm_result.error)

            # --- Timed benchmark runs across configured batch sizes ---------
            e2e_samples: List[float] = []
            pre_samples: List[float] = []
            inf_samples: List[float] = []
            post_samples: List[float] = []
            batch_results: List[BatchResult] = []

            for batch_size in self.cfg.batch_sizes:
                batch_e2e: List[float] = []
                batch_tokens: List[int] = []
                batch_input_tokens: List[int] = []
                batch_errors = 0

                prompts_cycle = self._build_prompt_batches(batch_size)

                for i in range(self.cfg.iterations):
                    batch_prompts = prompts_cycle[i % len(prompts_cycle)]
                    result = run_single_inference(
                        model, tokenizer, batch_prompts, device, self.cfg, task
                    )
                    if result.error:
                        batch_errors += 1
                        errors.append(result.error)
                        continue

                    batch_e2e.append(result.end_to_end_ms)
                    e2e_samples.append(result.end_to_end_ms)
                    pre_samples.append(result.preprocess_ms)
                    inf_samples.append(result.inference_ms)
                    post_samples.append(result.postprocess_ms)
                    batch_tokens.append(result.output_tokens)
                    batch_input_tokens.append(result.input_tokens)

                batch_stats = compute_latency_stats(batch_e2e)
                total_time_s = sum(batch_e2e) / 1000.0 if batch_e2e else 0.0
                throughput = (
                    (len(batch_e2e) * batch_size) / total_time_s
                    if total_time_s > 0
                    else 0.0
                )
                total_tokens = sum(batch_tokens)
                tok_per_sec = (
                    total_tokens / total_time_s if total_time_s > 0 else 0.0
                )

                batch_results.append(
                    BatchResult(
                        batch_size=batch_size,
                        latency_stats=batch_stats,
                        throughput_req_per_sec=throughput,
                        tokens_per_sec=tok_per_sec,
                        avg_input_tokens=(
                            statistics.mean(batch_input_tokens)
                            if batch_input_tokens
                            else 0.0
                        ),
                        avg_output_tokens=(
                            statistics.mean(batch_tokens) if batch_tokens else 0.0
                        ),
                        errors=batch_errors,
                    )
                )
        finally:
            trace = sampler.stop()

        report.end_to_end_stats = compute_latency_stats(e2e_samples)
        report.stage_breakdown = StageBreakdown(
            preprocess_stats=compute_latency_stats(pre_samples),
            inference_stats=compute_latency_stats(inf_samples),
            postprocess_stats=compute_latency_stats(post_samples),
        )
        report.batch_results = batch_results
        report.avg_cpu_percent = trace.average_cpu()
        report.avg_gpu_percent = trace.average_gpu()

        mem_after_bench = self.mem_profiler.snapshot()
        report.memory = MemoryReport(
            peak_ram_mb=max(mem_after_load.ram_peak_mb, mem_after_bench.ram_peak_mb),
            peak_gpu_mb=max(
                mem_after_load.gpu_peak_allocated_mb,
                mem_after_bench.gpu_peak_allocated_mb,
            ),
            ram_delta_load_mb=mem_delta_load.ram_delta_mb,
            gpu_delta_load_mb=mem_delta_load.gpu_allocated_delta_mb,
        )

        gpu_total_mb = self.hardware.gpus[0].total_memory_mb if self.hardware.gpus else 0.0
        avg_tok_per_sec = (
            statistics.mean([b.tokens_per_sec for b in batch_results])
            if batch_results
            else 0.0
        )
        report.performance_score = compute_performance_score(
            end_to_end_stats=report.end_to_end_stats,
            tokens_per_sec=avg_tok_per_sec,
            peak_gpu_mb=report.memory.peak_gpu_mb,
            gpu_total_mb=gpu_total_mb,
            avg_cpu_percent=report.avg_cpu_percent,
        )
        report.recommendations = generate_recommendations(
            end_to_end_stats=report.end_to_end_stats,
            tokens_per_sec=avg_tok_per_sec,
            peak_gpu_mb=report.memory.peak_gpu_mb,
            peak_ram_mb=report.memory.peak_ram_mb,
            hardware=self.hardware,
            dtype=self.cfg.dtype.value,
            device=device,
        )
        report.errors = errors
        return report

    def _build_prompt_batches(self, batch_size: int) -> List[List[str]]:
        """Build one or more prompt batches of the requested size.

        Cycles through the configured prompt pool so that batches of
        size > 1 still exercise varied input lengths rather than
        repeating one prompt N times (which would understate realistic
        padding/attention costs).
        """
        prompts = self.cfg.prompts
        batches: List[List[str]] = []
        n_batches = max(1, len(prompts) // batch_size) if batch_size <= len(prompts) else 1
        for b in range(n_batches):
            batch = []
            for i in range(batch_size):
                batch.append(prompts[(b * batch_size + i) % len(prompts)])
            batches.append(batch)
        return batches
