"""
Memory profiling: process RAM via ``psutil`` and GPU VRAM via
``torch.cuda`` / ``pynvml``.

All measurements are taken as deltas around a measured region (e.g.
"before load" -> "after load") in addition to absolute peaks, since
both views are useful: peak VRAM tells you if you're close to OOM,
while the delta tells you how much a *specific* stage actually cost.
"""
from __future__ import annotations

import gc
import logging
import os
from dataclasses import asdict, dataclass
from typing import Optional

import psutil

logger = logging.getLogger("benchmark.memory")

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore

try:
    import pynvml

    _PYNVML_AVAILABLE = True
except ImportError:  # pragma: no cover
    pynvml = None  # type: ignore
    _PYNVML_AVAILABLE = False


@dataclass
class MemorySnapshot:
    """A single point-in-time memory reading."""

    ram_used_mb: float = 0.0
    ram_peak_mb: float = 0.0
    gpu_allocated_mb: float = 0.0
    gpu_reserved_mb: float = 0.0
    gpu_peak_allocated_mb: float = 0.0
    gpu_util_percent: Optional[float] = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class MemoryDelta:
    """Difference between two snapshots, i.e. the cost of one stage."""

    ram_delta_mb: float
    gpu_allocated_delta_mb: float
    peak_ram_mb: float
    peak_gpu_mb: float

    def to_dict(self) -> dict:
        return asdict(self)


class MemoryProfiler:
    """Tracks RAM/VRAM usage for the current process across a benchmark.

    Call :meth:`reset_peaks` before a region you want isolated peak
    stats for (e.g. before model loading), then :meth:`snapshot` at any
    point, and :meth:`delta` to compare two snapshots.
    """

    def __init__(self) -> None:
        self._process = psutil.Process(os.getpid())
        self._nvml_ready = False
        if _PYNVML_AVAILABLE:
            try:
                pynvml.nvmlInit()
                self._nvml_ready = True
            except Exception as exc:  # pragma: no cover
                logger.debug("pynvml init failed: %s", exc)

    def __del__(self) -> None:
        if self._nvml_ready:
            try:
                pynvml.nvmlShutdown()
            except Exception:  # pragma: no cover
                pass

    def reset_peaks(self) -> None:
        """Reset CUDA's internal peak-memory counters."""
        if torch is not None and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def clear_cuda_cache(self) -> None:
        """Free cached (but unused) CUDA memory blocks back to the driver."""
        gc.collect()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _gpu_util(self) -> Optional[float]:
        if not self._nvml_ready:
            return None
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            return float(util.gpu)
        except Exception as exc:  # pragma: no cover
            logger.debug("pynvml utilization query failed: %s", exc)
            return None

    def snapshot(self) -> MemorySnapshot:
        """Capture current RAM and GPU memory usage."""
        ram_info = self._process.memory_info()
        ram_used_mb = ram_info.rss / (1024 ** 2)

        gpu_allocated_mb = 0.0
        gpu_reserved_mb = 0.0
        gpu_peak_mb = 0.0
        if torch is not None and torch.cuda.is_available():
            gpu_allocated_mb = torch.cuda.memory_allocated() / (1024 ** 2)
            gpu_reserved_mb = torch.cuda.memory_reserved() / (1024 ** 2)
            gpu_peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

        return MemorySnapshot(
            ram_used_mb=round(ram_used_mb, 2),
            ram_peak_mb=round(ram_used_mb, 2),  # RSS at this instant
            gpu_allocated_mb=round(gpu_allocated_mb, 2),
            gpu_reserved_mb=round(gpu_reserved_mb, 2),
            gpu_peak_allocated_mb=round(gpu_peak_mb, 2),
            gpu_util_percent=self._gpu_util(),
        )

    @staticmethod
    def delta(before: MemorySnapshot, after: MemorySnapshot) -> MemoryDelta:
        """Compute the memory cost of the region between two snapshots."""
        return MemoryDelta(
            ram_delta_mb=round(after.ram_used_mb - before.ram_used_mb, 2),
            gpu_allocated_delta_mb=round(
                after.gpu_allocated_mb - before.gpu_allocated_mb, 2
            ),
            peak_ram_mb=round(max(before.ram_peak_mb, after.ram_peak_mb), 2),
            peak_gpu_mb=round(
                max(before.gpu_peak_allocated_mb, after.gpu_peak_allocated_mb), 2
            ),
        )

    def cpu_percent(self, interval: Optional[float] = 0.1) -> float:
        """Instantaneous process CPU utilization percentage."""
        return self._process.cpu_percent(interval=interval)
