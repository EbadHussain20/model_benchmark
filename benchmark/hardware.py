"""
Hardware and software metadata collection.

Every benchmark report is only meaningful in the context of the
machine it ran on. This module gathers a snapshot of CPU, RAM, GPU
and library versions at run time, using ``psutil``, ``pynvml`` and
``platform`` -- with graceful degradation whenever a dependency or a
GPU is unavailable.
"""
from __future__ import annotations

import logging
import platform
import subprocess
from dataclasses import asdict, dataclass, field
from typing import List, Optional

import psutil

logger = logging.getLogger("benchmark.hardware")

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
class GPUInfo:
    """Metadata for a single GPU device."""

    index: int
    name: str
    total_memory_mb: float
    driver_version: Optional[str] = None
    compute_capability: Optional[str] = None
    cuda_version: Optional[str] = None


@dataclass
class HardwareMetadata:
    """Full hardware + software snapshot for a benchmark run."""

    # CPU
    cpu_name: str = "unknown"
    cpu_physical_cores: int = 0
    cpu_logical_threads: int = 0
    cpu_frequency_mhz: float = 0.0

    # RAM
    total_ram_gb: float = 0.0
    available_ram_gb: float = 0.0

    # GPU
    gpus: List[GPUInfo] = field(default_factory=list)
    gpu_available: bool = False

    # OS
    os_name: str = "unknown"
    os_version: str = "unknown"
    architecture: str = "unknown"

    # Software
    python_version: str = "unknown"
    torch_version: Optional[str] = None
    transformers_version: Optional[str] = None
    accelerate_version: Optional[str] = None
    bitsandbytes_version: Optional[str] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["gpus"] = [asdict(g) for g in self.gpus]
        return d


def _get_cpu_name() -> str:
    """Best-effort CPU model name across platforms."""
    system = platform.system()
    try:
        if system == "Windows":
            return platform.processor() or "unknown"
        if system == "Darwin":
            out = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                timeout=3,
            )
            name = out.stdout.strip()
            return name or platform.processor() or "unknown"
        if system == "Linux":
            with open("/proc/cpuinfo", "r") as fh:
                for line in fh:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
    except Exception as exc:  # pragma: no cover
        logger.debug("CPU name detection failed: %s", exc)
    return platform.processor() or "unknown"


def _get_library_version(module_name: str) -> Optional[str]:
    try:
        module = __import__(module_name)
        return getattr(module, "__version__", None)
    except ImportError:
        return None


def _collect_gpu_info() -> tuple[List[GPUInfo], bool]:
    """Collect per-GPU metadata via pynvml, falling back to torch."""
    gpus: List[GPUInfo] = []
    gpu_available = False

    if torch is not None and torch.cuda.is_available():
        gpu_available = True
        cuda_version = getattr(torch.version, "cuda", None)
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            compute_cap = f"{props.major}.{props.minor}"
            gpus.append(
                GPUInfo(
                    index=idx,
                    name=props.name,
                    total_memory_mb=round(props.total_memory / (1024 ** 2), 2),
                    compute_capability=compute_cap,
                    cuda_version=cuda_version,
                )
            )

    if _PYNVML_AVAILABLE and gpu_available:
        try:
            pynvml.nvmlInit()
            driver_version = pynvml.nvmlSystemGetDriverVersion()
            if isinstance(driver_version, bytes):
                driver_version = driver_version.decode()
            for g in gpus:
                g.driver_version = driver_version
            pynvml.nvmlShutdown()
        except Exception as exc:  # pragma: no cover
            logger.debug("pynvml GPU query failed: %s", exc)

    return gpus, gpu_available


def collect_hardware_metadata() -> HardwareMetadata:
    """Collect a full hardware/software snapshot of the current machine."""
    vm = psutil.virtual_memory()
    freq = psutil.cpu_freq()

    gpus, gpu_available = _collect_gpu_info()

    metadata = HardwareMetadata(
        cpu_name=_get_cpu_name(),
        cpu_physical_cores=psutil.cpu_count(logical=False) or 0,
        cpu_logical_threads=psutil.cpu_count(logical=True) or 0,
        cpu_frequency_mhz=round(freq.current, 2) if freq else 0.0,
        total_ram_gb=round(vm.total / (1024 ** 3), 2),
        available_ram_gb=round(vm.available / (1024 ** 3), 2),
        gpus=gpus,
        gpu_available=gpu_available,
        os_name=platform.system(),
        os_version=platform.version(),
        architecture=platform.machine(),
        python_version=platform.python_version(),
        torch_version=_get_library_version("torch"),
        transformers_version=_get_library_version("transformers"),
        accelerate_version=_get_library_version("accelerate"),
        bitsandbytes_version=_get_library_version("bitsandbytes"),
    )
    return metadata
