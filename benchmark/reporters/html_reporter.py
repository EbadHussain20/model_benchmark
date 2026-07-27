"""Export a BenchmarkReport as a self-contained, styled HTML report."""
from __future__ import annotations

from pathlib import Path

from benchmark.metrics import BenchmarkReport

_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Benchmark Report - {model_id}</title>
<style>
  :root {{
    --bg: #0f1117; --panel: #161a24; --border: #262b3a; --text: #e6e8ef;
    --muted: #9aa2b1; --accent: #6ea8fe; --good: #4ade80; --warn: #fbbf24;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    margin: 0; padding: 40px; line-height: 1.5;
  }}
  .container {{ max-width: 980px; margin: 0 auto; }}
  h1 {{ font-size: 28px; margin-bottom: 4px; }}
  .subtitle {{ color: var(--muted); margin-bottom: 32px; font-size: 14px; }}
  .score-badge {{
    display: inline-block; padding: 12px 24px; border-radius: 12px;
    background: linear-gradient(135deg, #1e3a5f, #14532d); font-size: 32px;
    font-weight: 700; margin-bottom: 24px;
  }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 16px; margin-bottom: 28px; }}
  .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 16px 18px; }}
  .card .label {{ color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: 0.04em; }}
  .card .value {{ font-size: 22px; font-weight: 600; margin-top: 6px; }}
  section {{ margin-bottom: 32px; }}
  h2 {{ font-size: 18px; border-bottom: 1px solid var(--border); padding-bottom: 8px; margin-bottom: 16px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }}
  th {{ color: var(--muted); font-weight: 600; font-size: 12px; text-transform: uppercase; }}
  ul.recs {{ padding-left: 20px; }}
  ul.recs li {{ margin-bottom: 8px; color: var(--text); }}
  .errors {{ color: var(--warn); }}
  code {{ background: #1c2130; padding: 2px 6px; border-radius: 4px; }}
</style>
</head>
<body>
<div class="container">
  <h1>{model_id}</h1>
  <div class="subtitle">{task} &middot; {device} &middot; {dtype} &middot; {quantization} &middot; generated {timestamp}</div>

  <div class="score-badge">Performance Score: {score:.1f} / 100</div>

  <div class="grid">
    <div class="card"><div class="label">Cold Start</div><div class="value">{cold_start:.1f} ms</div></div>
    <div class="card"><div class="label">Warm Start</div><div class="value">{warm_start:.1f} ms</div></div>
    <div class="card"><div class="label">Mean E2E Latency</div><div class="value">{mean_latency:.1f} ms</div></div>
    <div class="card"><div class="label">P95 Latency</div><div class="value">{p95_latency:.1f} ms</div></div>
    <div class="card"><div class="label">Peak RAM</div><div class="value">{peak_ram:.0f} MB</div></div>
    <div class="card"><div class="label">Peak VRAM</div><div class="value">{peak_gpu:.0f} MB</div></div>
  </div>

  <section>
    <h2>Latency Distribution</h2>
    <table>
      <tr><th>Mean</th><th>Median</th><th>Min</th><th>Max</th><th>Std Dev</th><th>P95</th><th>P99</th></tr>
      <tr><td>{mean_latency:.2f} ms</td><td>{median_latency:.2f} ms</td><td>{min_latency:.2f} ms</td>
      <td>{max_latency:.2f} ms</td><td>{stdev_latency:.2f} ms</td><td>{p95_latency:.2f} ms</td><td>{p99_latency:.2f} ms</td></tr>
    </table>
  </section>

  <section>
    <h2>Batch Performance</h2>
    <table>
      <tr><th>Batch Size</th><th>Mean Latency</th><th>Throughput (req/s)</th><th>Tokens/sec</th><th>Errors</th></tr>
      {batch_rows}
    </table>
  </section>

  <section>
    <h2>Hardware</h2>
    <table>
      <tr><th>Component</th><th>Details</th></tr>
      <tr><td>CPU</td><td>{cpu_name} ({cpu_cores} cores / {cpu_threads} threads)</td></tr>
      <tr><td>RAM</td><td>{total_ram} GB total</td></tr>
      <tr><td>GPU</td><td>{gpu_desc}</td></tr>
      <tr><td>OS</td><td>{os_name} {os_version}</td></tr>
      <tr><td>Software</td><td>Python {python_version} &middot; Torch {torch_version} &middot; Transformers {transformers_version}</td></tr>
    </table>
  </section>

  <section>
    <h2>Recommendations</h2>
    <ul class="recs">{recommendation_items}</ul>
  </section>

  {errors_section}
</div>
</body>
</html>
"""


def _batch_rows_html(report: BenchmarkReport) -> str:
    rows = []
    for b in report.batch_results:
        rows.append(
            f"<tr><td>{b.batch_size}</td><td>{b.latency_stats.mean_ms:.2f} ms</td>"
            f"<td>{b.throughput_req_per_sec:.2f}</td><td>{b.tokens_per_sec:.2f}</td>"
            f"<td>{b.errors}</td></tr>"
        )
    return "\n".join(rows) if rows else "<tr><td colspan='5'>No batch data</td></tr>"


def export_html(report: BenchmarkReport, output_path: Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    s = report.end_to_end_stats
    hw = report.hardware
    gpu_desc = "None detected"
    if hw and hw.gpus:
        g = hw.gpus[0]
        gpu_desc = f"{g.name} &middot; {g.total_memory_mb:.0f} MB VRAM &middot; CUDA {g.cuda_version}"

    recs_html = "".join(f"<li>{r}</li>" for r in report.recommendations)

    errors_section = ""
    if report.errors:
        items = "".join(f"<li>{e}</li>" for e in report.errors)
        errors_section = f"<section><h2 class='errors'>Errors / Warnings</h2><ul class='recs errors'>{items}</ul></section>"

    html = _TEMPLATE.format(
        model_id=report.model_id,
        task=report.task,
        device=report.device,
        dtype=report.dtype,
        quantization=report.quantization,
        timestamp=report.timestamp_utc,
        score=report.performance_score,
        cold_start=report.cold_start_ms,
        warm_start=report.warm_start_ms,
        mean_latency=s.mean_ms if s else 0.0,
        median_latency=s.median_ms if s else 0.0,
        min_latency=s.min_ms if s else 0.0,
        max_latency=s.max_ms if s else 0.0,
        stdev_latency=s.stdev_ms if s else 0.0,
        p95_latency=s.p95_ms if s else 0.0,
        p99_latency=s.p99_ms if s else 0.0,
        peak_ram=report.memory.peak_ram_mb if report.memory else 0.0,
        peak_gpu=report.memory.peak_gpu_mb if report.memory else 0.0,
        batch_rows=_batch_rows_html(report),
        cpu_name=hw.cpu_name if hw else "unknown",
        cpu_cores=hw.cpu_physical_cores if hw else 0,
        cpu_threads=hw.cpu_logical_threads if hw else 0,
        total_ram=hw.total_ram_gb if hw else 0,
        gpu_desc=gpu_desc,
        os_name=hw.os_name if hw else "unknown",
        os_version=hw.os_version if hw else "",
        python_version=hw.python_version if hw else "unknown",
        torch_version=hw.torch_version if hw else "unknown",
        transformers_version=hw.transformers_version if hw else "unknown",
        recommendation_items=recs_html,
        errors_section=errors_section,
    )
    output_path.write_text(html, encoding="utf-8")
    return output_path
