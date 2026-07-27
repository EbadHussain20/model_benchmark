"""
High-precision latency timing and statistics.

Timing always uses ``time.perf_counter_ns()`` (never ``time.time()``)
for monotonic, sub-microsecond-resolution measurements, and CUDA
operations are wrapped with explicit ``torch.cuda.synchronize()``
calls (or CUDA events, when available) so that asynchronous GPU
kernels are fully accounted for before a timer is stopped.
"""
from __future__ import annotations

import contextlib
import logging
import statistics
import time
from dataclasses import dataclass, field
from typing import Iterator, List, Optional

logger = logging.getLogger("benchmark.latency")

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore


def _cuda_available() -> bool:
    return torch is not None and torch.cuda.is_available()


def cuda_synchronize(device: Optional[str] = None) -> None:
    """Block until all queued CUDA work on ``device`` has completed."""
    if _cuda_available():
        torch.cuda.synchronize(device)


class Timer:
    """A simple nanosecond-precision stopwatch.

    Usage::

        with Timer() as t:
            do_work()
        elapsed_ms = t.elapsed_ms
    """

    def __init__(self, sync_cuda: bool = False, device: Optional[str] = None):
        self.sync_cuda = sync_cuda
        self.device = device
        self._start_ns: int = 0
        self._end_ns: int = 0
        self.elapsed_ns: int = 0

    def __enter__(self) -> "Timer":
        if self.sync_cuda:
            cuda_synchronize(self.device)
        self._start_ns = time.perf_counter_ns()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self.sync_cuda:
            cuda_synchronize(self.device)
        self._end_ns = time.perf_counter_ns()
        self.elapsed_ns = self._end_ns - self._start_ns

    @property
    def elapsed_ms(self) -> float:
        return self.elapsed_ns / 1_000_000

    @property
    def elapsed_s(self) -> float:
        return self.elapsed_ns / 1_000_000_000


@contextlib.contextmanager
def timed_cuda_event() -> Iterator["CudaEventTimer"]:
    """Context manager that times a GPU-bound block with CUDA events.

    Falls back transparently to a synchronized CPU timer when CUDA is
    unavailable, so calling code never needs to branch on device type.
    """
    timer = CudaEventTimer()
    timer.start()
    try:
        yield timer
    finally:
        timer.stop()


class CudaEventTimer:
    """Times GPU work using ``torch.cuda.Event`` when possible.

    CUDA events measure elapsed time on the GPU's own timeline and are
    more accurate than wall-clock timing plus synchronization for
    fine-grained kernel timing, though both approaches are supported
    throughout this framework since ``Event``-based timing is not
    available on CPU-only or MPS backends.
    """

    def __init__(self) -> None:
        self._use_cuda_events = _cuda_available()
        self._start_evt = None
        self._end_evt = None
        self._start_ns = 0
        self._end_ns = 0
        self.elapsed_ms: float = 0.0

    def start(self) -> None:
        if self._use_cuda_events:
            torch.cuda.synchronize()
            self._start_evt = torch.cuda.Event(enable_timing=True)
            self._end_evt = torch.cuda.Event(enable_timing=True)
            self._start_evt.record()
        else:
            self._start_ns = time.perf_counter_ns()

    def stop(self) -> None:
        if self._use_cuda_events:
            self._end_evt.record()
            torch.cuda.synchronize()
            self.elapsed_ms = self._start_evt.elapsed_time(self._end_evt)
        else:
            self._end_ns = time.perf_counter_ns()
            self.elapsed_ms = (self._end_ns - self._start_ns) / 1_000_000


@dataclass
class LatencyStats:
    """Descriptive statistics for a series of latency samples (ms)."""

    count: int = 0
    mean_ms: float = 0.0
    median_ms: float = 0.0
    min_ms: float = 0.0
    max_ms: float = 0.0
    stdev_ms: float = 0.0
    p95_ms: float = 0.0
    p99_ms: float = 0.0
    samples_ms: List[float] = field(default_factory=list)

    def to_dict(self, include_samples: bool = False) -> dict:
        d = {
            "count": self.count,
            "mean_ms": round(self.mean_ms, 4),
            "median_ms": round(self.median_ms, 4),
            "min_ms": round(self.min_ms, 4),
            "max_ms": round(self.max_ms, 4),
            "stdev_ms": round(self.stdev_ms, 4),
            "p95_ms": round(self.p95_ms, 4),
            "p99_ms": round(self.p99_ms, 4),
        }
        if include_samples:
            d["samples_ms"] = [round(s, 4) for s in self.samples_ms]
        return d


def compute_percentile(samples: List[float], percentile: float) -> float:
    """Compute a percentile using linear interpolation (0-100 scale)."""
    if not samples:
        return 0.0
    ordered = sorted(samples)
    if len(ordered) == 1:
        return ordered[0]
    k = (len(ordered) - 1) * (percentile / 100.0)
    f = int(k)
    c = min(f + 1, len(ordered) - 1)
    if f == c:
        return ordered[f]
    return ordered[f] + (ordered[c] - ordered[f]) * (k - f)


def compute_latency_stats(samples_ms: List[float]) -> LatencyStats:
    """Reduce a list of raw latency samples (ms) to summary statistics."""
    if not samples_ms:
        return LatencyStats()
    return LatencyStats(
        count=len(samples_ms),
        mean_ms=statistics.mean(samples_ms),
        median_ms=statistics.median(samples_ms),
        min_ms=min(samples_ms),
        max_ms=max(samples_ms),
        stdev_ms=statistics.stdev(samples_ms) if len(samples_ms) > 1 else 0.0,
        p95_ms=compute_percentile(samples_ms, 95),
        p99_ms=compute_percentile(samples_ms, 99),
        samples_ms=list(samples_ms),
    )


def confidence_interval_95(samples_ms: List[float]) -> tuple[float, float]:
    """Return the (lower, upper) bound of a normal-approximation 95% CI."""
    if len(samples_ms) < 2:
        v = samples_ms[0] if samples_ms else 0.0
        return v, v
    mean = statistics.mean(samples_ms)
    stdev = statistics.stdev(samples_ms)
    margin = 1.96 * (stdev / (len(samples_ms) ** 0.5))
    return mean - margin, mean + margin
