# Hugging Face Model Benchmark Framework

A production-grade, modular benchmark framework for measuring the real,
end-to-end performance of any Hugging Face model **on the machine you run
it on**: download time, load time, cold/warm start latency, per-stage
timing, throughput, token generation speed, CPU/GPU/RAM/VRAM usage, and a
final performance score with concrete optimization recommendations.

It is built for repeatable, scientifically defensible measurement — not a
quick-and-dirty timing script — and produces CSV, JSON, Markdown, HTML,
console, and chart output from a single run.

---

## 1. Installation

```bash
git clone <this-repo>
cd hf_benchmark
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Optional, for INT8/INT4 quantization support:
pip install bitsandbytes
```

Requires Python 3.9+. A CUDA-capable GPU is optional — the framework
auto-detects hardware and runs on CPU otherwise (with recommendations
telling you the expected impact).

---

## 2. Quick Start

```bash
# Simplest possible run
python -m benchmark.main --model gpt2

# Fully specified
python -m benchmark.main \
    --model meta-llama/Llama-3-8B \
    --device cuda \
    --dtype fp16 \
    --iterations 50 \
    --warmup 10 \
    --batch-sizes 1 4 8 \
    --max-new-tokens 128

# From a YAML config (with optional CLI overrides)
python -m benchmark.main --config config/example_config.yaml --iterations 20
```

Each run creates `benchmark_results/<model_name>/` containing
`report.json`, `report.csv`, `report.md`, `report.html`, a `benchmark.log`,
and a `charts/` folder of PNGs.

---

## 3. Configuration

All parameters can live in a YAML file (see
`config/example_config.yaml`) and/or be overridden from the CLI. CLI flags
always win when both are supplied.

| YAML key | CLI flag | Description |
|---|---|---|
| `model_id` | `--model` | Any Hugging Face model id |
| `task` | `--task` | `auto`, `text-generation`, `feature-extraction`, ... |
| `device` | `--device` | `auto`, `cpu`, `cuda`, `mps` |
| `dtype` | `--dtype` | `fp32`, `fp16`, `bf16`, `auto` |
| `quantization` | `--quantization` | `none`, `int8`, `int4`, `gptq`, `awq`, `gguf` |
| `iterations` | `--iterations` | Number of *timed* iterations |
| `warmup` | `--warmup` | Number of untimed warm-up iterations |
| `batch_sizes` | `--batch-sizes` | One or more batch sizes to sweep |
| `max_new_tokens` | `--max-new-tokens` | Generation length for text tasks |
| `output_dir` | `--output-dir` | Where reports/charts are written |

See `benchmark/config/schema.py` for the full, authoritative list.

---

## 4. Architecture

```
benchmark/
  main.py               # CLI entry point
  benchmark_runner.py    # Orchestrates the full pipeline
  config/                # Schema (dataclasses/enums) + YAML/CLI loader
  hardware.py            # CPU/GPU/OS/library metadata detection
  loaders.py             # Model/tokenizer loading + task auto-detection
  inference.py           # Preprocess/inference/postprocess execution
  latency.py             # perf_counter_ns timers, CUDA events, statistics
  memory.py              # psutil + torch.cuda + pynvml memory profiling
  profiler.py            # Background CPU/GPU utilization sampler thread
  metrics.py             # Aggregate BenchmarkReport schema
  exceptions.py           # Custom exception hierarchy (never crash)
  reporters/              # JSON, CSV, Markdown, HTML, console exporters
  charts/                 # matplotlib chart generation
  utils/                  # logging, seeding, scoring/recommendations
  tests/                  # unit, integration, smoke, validation tests
config/
  example_config.yaml
```

Every module has one job. Adding a new reporter, task type, or metric
means touching exactly one file plus its registration point.

---

## 5. Benchmark Methodology

This framework follows a strict, repeatable methodology so numbers are
comparable across runs and machines:

1. **Fixed seeds** — Python, NumPy, and Torch RNGs are all seeded
   (`--seed`, default 42) before any timed work begins.
2. **Cold start** is measured once: download (if needed) + model load +
   tokenizer load + the *first* inference call, exactly what a user
   experiences on process start.
3. **Warm-up runs** (`--warmup`, default 5) execute and are *discarded*
   from all statistics — this is where CUDA kernels JIT-compile, caches
   populate, and lazy imports resolve.
4. **Warm start** is a single timed inference immediately following
   warm-up, representing steady-state first-request latency.
5. **Timed benchmark runs** (`--iterations`, default 30) are executed per
   configured batch size, each fully isolated by CUDA synchronization
   before/after timing.
6. All GPU-bound timing uses `torch.cuda.synchronize()` around
   `time.perf_counter_ns()` (never `time.time()`), because CUDA calls
   are asynchronous and an un-synchronized timer would just measure
   kernel-launch overhead.
7. Latency is reduced to **mean, median, min, max, standard deviation,
   P95, and P99** — not just an average, since tail latency often
   matters more in production.

---

## 6. Interpreting the Report

- **Cold Start** — what a user experiences on the very first request
  after starting your process (includes model loading).
- **Warm Start** — first-request latency *after* the model is already
  warmed up; this is closer to steady-state production latency.
- **P95 / P99** — the latency bound that 95%/99% of requests fall under;
  more representative of user-perceived worst-case than the mean.
- **Tokens/sec** — throughput of the *generation* stage only (excludes
  tokenization/decoding overhead, which is reported separately under
  "Stage Breakdown").
- **Performance Score (0–100)** — a weighted blend of latency (40%),
  token throughput (40%), and memory headroom (20%), intended to be
  compared **across runs on the same machine**, not as a universal
  cross-hardware ranking.
- **Recommendations** — plain-English, rule-based suggestions (e.g.
  "GPU detected but running on CPU", "VRAM usage over 90%") derived
  directly from the collected metrics.

---

## 7. Error Handling

The framework is designed to never crash a whole benchmark run:

- CUDA OOM during inference is caught, logged, cleared with
  `torch.cuda.empty_cache()`, and recorded as an error entry rather than
  raising.
- Model download failures, unsupported model/task combinations, and
  missing optional dependencies (e.g. `bitsandbytes` for INT8/INT4) raise
  typed exceptions from `benchmark/exceptions.py` that are caught at the
  CLI boundary and reported with a clear message and non-zero exit code.
- Missing GPU: the framework detects this during hardware collection and
  falls back to CPU automatically when `--device auto` (the default) is
  used.

---

## 8. Testing

```bash
pip install pytest pytest-mock
pytest benchmark/tests -v
```

The test suite is split into:
- **Unit tests** (`test_latency.py`, `test_config.py`, `test_hardware.py`,
  `test_memory.py`, `test_scoring.py`) — pure-Python logic, no model
  download required.
- **Integration tests** (`test_reporters.py`) — verify every exporter
  produces correct, well-formed output from a synthetic report.
- **Smoke tests** (`test_smoke.py`) — CLI argument parsing and chart
  generation run end-to-end.
- **Benchmark validation tests** (`test_benchmark_validation.py`) —
  scientific correctness: seeding reproducibility, percentile math,
  error containment.

All tests in this suite run without a GPU and without downloading any
model, so they're fast and CI-friendly. Full end-to-end runs against a
real model (e.g. `gpt2`) are recommended as a periodic manual smoke test
against your target hardware.

---

## 9. Supported Task Types

Automatically detected from the model config, or set explicitly via
`--task`:

| Task | Notes |
|---|---|
| `text-generation` | `AutoModelForCausalLM` + `generate()` |
| `feature-extraction` / `sentence-embedding` | `AutoModel`, mean-pooled output |
| `text-classification` | `AutoModelForSequenceClassification` |
| `image-classification` | `AutoModelForImageClassification` + `AutoImageProcessor` |
| `automatic-speech-recognition` | `AutoModelForSpeechSeq2Seq` + `AutoProcessor` |
| `auto-model` | Generic fallback for any `AutoModel`-compatible checkpoint |

GGUF models are explicitly out of scope for the `transformers`
AutoModel loading path (they require a `llama.cpp`-based runtime) and
raise a clear `UnsupportedModelError` explaining this rather than
silently failing.

---

## 10. Performance Optimizations Available

Enable via config/CLI flags:

- `use_inference_mode` (default on) — `torch.inference_mode()` instead of
  `torch.no_grad()` for lower overhead.
- `use_torch_compile` — wraps the model in `torch.compile()`.
- `use_better_transformer` — converts to PyTorch's BetterTransformer
  fused-attention path where supported.
- `use_amp` — automatic mixed precision autocast on CUDA.

Each is applied at load/inference time and its effect is directly
visible in the resulting latency/throughput numbers — run the same
model twice with a flag toggled to A/B test it.

---

## 11. License

MIT — see `pyproject.toml`.
