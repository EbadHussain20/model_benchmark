"""Export a BenchmarkReport to a JSON file."""
from __future__ import annotations

import json
from pathlib import Path

from benchmark.metrics import BenchmarkReport


def export_json(report: BenchmarkReport, output_path: Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(report.to_dict(), fh, indent=2, default=str)
    return output_path
