"""
Custom exception hierarchy.

The benchmark runner catches these at the top level and converts them
into a graceful, logged failure with a meaningful message rather than
an unhandled traceback -- the framework must never crash the whole
run because a single model or stage failed.
"""


class BenchmarkError(Exception):
    """Base class for all benchmark-framework-specific errors."""


class ModelDownloadError(BenchmarkError):
    """Raised when a model (or its files) could not be downloaded."""


class UnsupportedModelError(BenchmarkError):
    """Raised when a model/task/quantization combination isn't supported."""


class DeviceNotAvailableError(BenchmarkError):
    """Raised when the requested device (e.g. cuda) isn't available."""


class OutOfMemoryError(BenchmarkError):
    """Raised when a CUDA/CPU OOM is caught and converted to a soft failure."""


class InferenceTimeoutError(BenchmarkError):
    """Raised when a single inference call exceeds its allotted timeout."""


class MissingDependencyError(BenchmarkError):
    """Raised when an optional dependency required for a feature is absent."""
