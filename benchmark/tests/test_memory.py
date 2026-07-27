from benchmark.memory import MemoryProfiler, MemorySnapshot


def test_memory_profiler_snapshot_returns_positive_ram():
    profiler = MemoryProfiler()
    snap = profiler.snapshot()
    assert isinstance(snap, MemorySnapshot)
    assert snap.ram_used_mb > 0


def test_memory_profiler_delta_computation():
    profiler = MemoryProfiler()
    before = MemorySnapshot(ram_used_mb=100.0, ram_peak_mb=100.0)
    after = MemorySnapshot(ram_used_mb=150.0, ram_peak_mb=150.0)
    delta = profiler.delta(before, after)
    assert delta.ram_delta_mb == 50.0
    assert delta.peak_ram_mb == 150.0


def test_memory_profiler_cpu_percent_non_negative():
    profiler = MemoryProfiler()
    pct = profiler.cpu_percent(interval=0.01)
    assert pct >= 0.0


def test_memory_snapshot_to_dict():
    snap = MemorySnapshot(ram_used_mb=10.0, gpu_allocated_mb=5.0)
    d = snap.to_dict()
    assert d["ram_used_mb"] == 10.0
    assert d["gpu_allocated_mb"] == 5.0
