from benchmark.hardware import collect_hardware_metadata, HardwareMetadata


def test_collect_hardware_metadata_returns_populated_object():
    hw = collect_hardware_metadata()
    assert isinstance(hw, HardwareMetadata)
    assert hw.cpu_physical_cores >= 0
    assert hw.cpu_logical_threads >= 1
    assert hw.total_ram_gb > 0
    assert hw.os_name != ""
    assert hw.python_version != ""


def test_hardware_metadata_to_dict_is_serializable():
    import json

    hw = collect_hardware_metadata()
    d = hw.to_dict()
    json.dumps(d)  # should not raise
    assert "gpus" in d
    assert isinstance(d["gpus"], list)


def test_hardware_metadata_gpu_flag_matches_gpu_list():
    hw = collect_hardware_metadata()
    if hw.gpu_available:
        assert len(hw.gpus) > 0
    else:
        assert len(hw.gpus) == 0
