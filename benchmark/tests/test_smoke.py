from pathlib import Path

from benchmark.charts import generate_all_charts
from benchmark.main import build_arg_parser
from benchmark.tests.factories import make_synthetic_report


def test_arg_parser_accepts_minimal_args():
    parser = build_arg_parser()
    args = parser.parse_args(["--model", "gpt2"])
    assert args.model_id == "gpt2"
    assert args.device is None  # not supplied -> defer to YAML/defaults


def test_arg_parser_accepts_full_flags():
    parser = build_arg_parser()
    args = parser.parse_args(
        [
            "--model", "meta-llama/Llama-3-8B",
            "--device", "cuda",
            "--dtype", "fp16",
            "--iterations", "50",
            "--warmup", "10",
            "--batch-sizes", "1", "4", "8",
        ]
    )
    assert args.model_id == "meta-llama/Llama-3-8B"
    assert args.device == "cuda"
    assert args.dtype == "fp16"
    assert args.iterations == 50
    assert args.batch_sizes == [1, 4, 8]


def test_generate_all_charts_smoke(tmp_path: Path):
    report = make_synthetic_report()
    charts = generate_all_charts(report, tmp_path / "charts")
    # matplotlib is a hard dependency here, so charts should be produced.
    assert len(charts) > 0
    for name, path in charts.items():
        assert path.exists(), f"chart {name} was not written to disk"
