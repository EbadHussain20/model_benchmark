"""
Background hardware-utilization sampler.

Runs a lightweight thread that periodically samples CPU%, RAM, and
GPU utilization/VRAM while a benchmark stage executes, so that
sustained load (not just single-point-in-time snapshots) can be
reported in the final charts/report.
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import List, Optional

import psutil

logger = logging.getLogger("benchmark.profiler")

try:
    import pynvml

    _PYNVML_AVAILABLE = True
except ImportError:  # pragma: no cover
    pynvml = None  # type: ignore
    _PYNVML_AVAILABLE = False


@dataclass
class UtilizationSample:
    timestamp_s: float
    cpu_percent: float
    ram_used_mb: float
    gpu_util_percent: Optional[float] = None
    gpu_mem_used_mb: Optional[float] = None


@dataclass
class UtilizationTrace:
    samples: List[UtilizationSample] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "samples": [s.__dict__ for s in self.samples],
        }

    def average_cpu(self) -> float:
        if not self.samples:
            return 0.0
        return sum(s.cpu_percent for s in self.samples) / len(self.samples)

    def average_gpu(self) -> Optional[float]:
        vals = [s.gpu_util_percent for s in self.samples if s.gpu_util_percent is not None]
        if not vals:
            return None
        return sum(vals) / len(vals)


class UtilizationSampler:
    """Samples CPU/RAM/GPU usage on a background thread at a fixed interval.

    Usage::

        sampler = UtilizationSampler(interval_s=0.2)
        sampler.start()
        ... do work ...
        trace = sampler.stop()
    """

    def __init__(self, interval_s: float = 0.2):
        self.interval_s = interval_s
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._trace = UtilizationTrace()
        self._process = psutil.Process()
        self._nvml_ready = False
        if _PYNVML_AVAILABLE:
            try:
                pynvml.nvmlInit()
                self._nvml_ready = True
            except Exception as exc:  # pragma: no cover
                logger.debug("pynvml init failed in profiler: %s", exc)

    def _sample_loop(self) -> None:
        start = time.perf_counter()
        # Prime psutil's internal CPU-percent baseline.
        self._process.cpu_percent(interval=None)
        while not self._stop_event.is_set():
            cpu = self._process.cpu_percent(interval=None)
            ram_mb = self._process.memory_info().rss / (1024 ** 2)
            gpu_util, gpu_mem = None, None
            if self._nvml_ready:
                try:
                    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                    util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                    mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                    gpu_util = float(util.gpu)
                    gpu_mem = float(mem.used) / (1024 ** 2)
                except Exception as exc:  # pragma: no cover
                    logger.debug("pynvml sampling failed: %s", exc)
            self._trace.samples.append(
                UtilizationSample(
                    timestamp_s=round(time.perf_counter() - start, 4),
                    cpu_percent=cpu,
                    ram_used_mb=round(ram_mb, 2),
                    gpu_util_percent=gpu_util,
                    gpu_mem_used_mb=round(gpu_mem, 2) if gpu_mem is not None else None,
                )
            )
            self._stop_event.wait(self.interval_s)

    def start(self) -> None:
        self._stop_event.clear()
        self._trace = UtilizationTrace()
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()

    def stop(self) -> UtilizationTrace:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        return self._trace

    def __del__(self) -> None:
        if self._nvml_ready:
            try:
                pynvml.nvmlShutdown()
            except Exception:  # pragma: no cover
                pass
