"""Test factories for building synthetic BenchmarkReport objects.

Keeping this out of test_*.py files so pytest doesn't try to collect
it as a test module.
"""
from benchmark.hardware import GPUInfo, HardwareMetadata
from benchmark.latency import compute_latency_stats
from benchmark.metrics import BatchResult, BenchmarkReport, MemoryReport, StageBreakdown


def make_synthetic_report() -> BenchmarkReport:
    hw = HardwareMetadata(
        cpu_name="Test CPU",
        cpu_physical_cores=8,
        cpu_logical_threads=16,
        cpu_frequency_mhz=3200.0,
        total_ram_gb=32.0,
        available_ram_gb=20.0,
        gpus=[GPUInfo(index=0, name="Test GPU", total_memory_mb=8000.0,
                       driver_version="999.99", compute_capability="8.6",
                       cuda_version="12.1")],
        gpu_available=True,
        os_name="Linux",
        os_version="6.0.0",
        architecture="x86_64",
        python_version="3.11.0",
        torch_version="2.3.0",
        transformers_version="4.41.0",
        accelerate_version="0.30.0",
        bitsandbytes_version="0.43.0",
    )

    e2e_samples = [95.0, 102.0, 98.0, 110.0, 90.0, 105.0]
    stats = compute_latency_stats(e2e_samples)

    stage = StageBreakdown(
        preprocess_stats=compute_latency_stats([5.0, 6.0, 5.5]),
        inference_stats=compute_latency_stats([80.0, 85.0, 82.0]),
        postprocess_stats=compute_latency_stats([3.0, 3.5, 3.2]),
    )

    batch_results = [
        BatchResult(
            batch_size=1,
            latency_stats=stats,
            throughput_req_per_sec=9.8,
            tokens_per_sec=45.2,
            avg_input_tokens=12.0,
            avg_output_tokens=64.0,
            errors=0,
        )
    ]

    report = BenchmarkReport(
        model_id="gpt2",
        task="text-generation",
        device="cuda",
        dtype="fp16",
        quantization="none",
        cold_start_ms=1200.0,
        warm_start_ms=98.0,
        download_time_ms=0.0,
        model_load_time_ms=850.0,
        tokenizer_load_time_ms=45.0,
        end_to_end_stats=stats,
        stage_breakdown=stage,
        batch_results=batch_results,
        memory=MemoryReport(
            peak_ram_mb=1500.0,
            peak_gpu_mb=2000.0,
            ram_delta_load_mb=600.0,
            gpu_delta_load_mb=1800.0,
        ),
        model_disk_size_mb=500.0,
        param_count=124_000_000,
        hardware=hw,
        avg_cpu_percent=35.0,
        avg_gpu_percent=60.0,
        performance_score=78.5,
        recommendations=["No major bottlenecks detected."],
        errors=[],
    )
    return report
