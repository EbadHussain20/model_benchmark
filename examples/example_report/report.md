# Benchmark Report: `gpt2`

*Generated: 2026-07-27T07:46:53.547313+00:00*

## Summary

- **Task**: text-generation
- **Device**: cuda
- **Precision**: fp16
- **Quantization**: none
- **Performance Score**: 78.50 / 100

## Timing Milestones

| Metric | Value (ms) |
|---|---|
| Cold Start | 1,200.00 |
| Warm Start | 98.00 |
| Download Time | 0.00 |
| Model Load Time | 850.00 |
| Tokenizer Load Time | 45.00 |

## End-to-End Latency (across all timed iterations)

| Statistic | Value (ms) |
|---|---|
| Count | 6 |
| Mean | 100.00 |
| Median | 100.00 |
| Min | 90.00 |
| Max | 110.00 |
| Std Dev | 7.18 |
| P95 | 108.75 |
| P99 | 109.75 |

## Stage Breakdown (mean, ms)

| Stage | Mean | P95 |
|---|---|---|
| Preprocessing | 5.50 | 5.95 |
| Inference | 82.33 | 84.70 |
| Postprocessing | 3.23 | 3.47 |

## Batch Performance

| Batch Size | Mean Latency (ms) | P95 (ms) | Throughput (req/s) | Tokens/sec | Errors |
|---|---|---|---|---|---|
| 1 | 100.00 | 108.75 | 9.80 | 45.20 | 0 |

## Memory

| Metric | Value (MB) |
|---|---|
| Peak RAM | 1,500.00 |
| Peak GPU (VRAM) | 2,000.00 |
| RAM Delta (load) | 600.00 |
| GPU Delta (load) | 1,800.00 |

## Model Facts

- **Disk Size**: 500.00 MB
- **Parameter Count**: 124000000

## Hardware

- **CPU**: Test CPU (8 cores / 16 threads @ 3200.0 MHz)
- **RAM**: 32.0 GB total, 20.0 GB available
- **GPU 0**: Test GPU, 8000.0 MB VRAM, Compute 8.6, CUDA 12.1, Driver 999.99
- **OS**: Linux 6.0.0 (x86_64)
- **Python**: 3.11.0
- **Torch**: 2.3.0
- **Transformers**: 4.41.0
- **Accelerate**: 0.30.0
- **Bitsandbytes**: 0.43.0

## Utilization

- **Avg CPU**: 35.00%
- **Avg GPU**: 60.00%

## Recommendations

- No major bottlenecks detected.
