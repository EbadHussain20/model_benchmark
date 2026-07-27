from pathlib import Path

import pytest
import yaml

from benchmark.config.loader import load_config, load_yaml
from benchmark.config.schema import BenchmarkConfig, DeviceType, DType, TaskType


def test_config_defaults_are_valid():
    cfg = BenchmarkConfig(model_id="gpt2")
    assert cfg.model_id == "gpt2"
    assert cfg.device == DeviceType.AUTO
    assert cfg.dtype == DType.AUTO
    assert cfg.task == TaskType.AUTO
    assert cfg.iterations == 30
    assert cfg.warmup == 5


def test_config_rejects_empty_model_id():
    with pytest.raises(ValueError):
        BenchmarkConfig(model_id="")


def test_config_rejects_non_positive_iterations():
    with pytest.raises(ValueError):
        BenchmarkConfig(model_id="gpt2", iterations=0)


def test_config_rejects_negative_warmup():
    with pytest.raises(ValueError):
        BenchmarkConfig(model_id="gpt2", warmup=-1)


def test_config_rejects_bad_enum_value():
    with pytest.raises(ValueError):
        BenchmarkConfig(model_id="gpt2", device="not-a-device")


def test_config_coerces_string_enum_values():
    cfg = BenchmarkConfig(model_id="gpt2", device="cuda", dtype="fp16")
    assert cfg.device == DeviceType.CUDA
    assert cfg.dtype == DType.FP16


def test_config_as_dict_is_json_serializable():
    import json

    cfg = BenchmarkConfig(model_id="gpt2")
    d = cfg.as_dict()
    json.dumps(d)  # should not raise
    assert d["model_id"] == "gpt2"
    assert d["device"] == "auto"


def test_load_yaml_roundtrip(tmp_path: Path):
    data = {"model_id": "distilgpt2", "iterations": 5, "warmup": 1}
    yaml_path = tmp_path / "config.yaml"
    yaml_path.write_text(yaml.dump(data))

    loaded = load_yaml(yaml_path)
    assert loaded["model_id"] == "distilgpt2"
    assert loaded["iterations"] == 5


def test_load_yaml_missing_file_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_yaml(tmp_path / "does_not_exist.yaml")


def test_load_config_from_yaml_only(tmp_path: Path):
    data = {"model_id": "gpt2", "iterations": 3}
    yaml_path = tmp_path / "config.yaml"
    yaml_path.write_text(yaml.dump(data))

    cfg = load_config(yaml_path=yaml_path)
    assert cfg.model_id == "gpt2"
    assert cfg.iterations == 3
