import csv
import json
from pathlib import Path

from benchmark.reporters import export_csv, export_html, export_json, export_markdown
from benchmark.reporters.console_reporter import print_console_report
from benchmark.tests.factories import make_synthetic_report


def test_export_json_produces_valid_json(tmp_path: Path):
    report = make_synthetic_report()
    path = export_json(report, tmp_path / "report.json")
    assert path.exists()
    data = json.loads(path.read_text())
    assert data["model_id"] == "gpt2"
    assert data["performance_score"] == 78.5
    assert data["batch_results"][0]["batch_size"] == 1


def test_export_csv_has_expected_columns(tmp_path: Path):
    report = make_synthetic_report()
    path = export_csv(report, tmp_path / "report.csv")
    assert path.exists()
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
    assert len(rows) == 1
    assert rows[0]["model_id"] == "gpt2"
    assert "mean_latency_ms" in rows[0]


def test_export_markdown_contains_key_sections(tmp_path: Path):
    report = make_synthetic_report()
    path = export_markdown(report, tmp_path / "report.md")
    text = path.read_text()
    assert "# Benchmark Report" in text
    assert "Cold Start" in text
    assert "Batch Performance" in text
    assert "Recommendations" in text


def test_export_html_contains_model_id_and_score(tmp_path: Path):
    report = make_synthetic_report()
    path = export_html(report, tmp_path / "report.html")
    text = path.read_text()
    assert "gpt2" in text
    assert "Performance Score" in text
    assert "78.5" in text


def test_print_console_report_runs_without_error(capsys):
    report = make_synthetic_report()
    print_console_report(report)
    captured = capsys.readouterr()
    assert "BENCHMARK REPORT" in captured.out
    assert "gpt2" in captured.out
