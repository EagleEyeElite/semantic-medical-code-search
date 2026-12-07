"""resources.series: what only the sweep can add to slurm-monitor's figure,
in the monitor's series.jsonl format."""

import json

from retrieval_benchmark.resources import OWN, SERVICES_PANEL, ResourceLog, series


def _services(tmp_path, rows):
    (tmp_path / "services.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def _by(rows, panel):
    return [(r["t"], r["values"]) for r in rows if r["panel"] == panel]


def test_service_counters_become_work_per_second(tmp_path):
    _services(tmp_path, [
        {"t": 10.0, "services": {"rerank-service": {"phases": {"embed_batch": {"total_ms": 1000}}}}},
        {"t": 12.0, "services": {"rerank-service": {"phases": {"embed_batch": {"total_ms": 4000}}}}},
        # A counter reset (the service restarted) is not negative work.
        {"t": 13.0, "services": {"rerank-service": {"phases": {"embed_batch": {"total_ms": 100}}}}},
    ])
    rows = series(tmp_path)
    work = _by(rows, SERVICES_PANEL)
    assert work == [(12.0, {"rerank-service: embed_batch": 1.5}),
                    (13.0, {"rerank-service: embed_batch": 0.0})]
    assert all(r["unit"] == "s of work per s" for r in rows if r["panel"] == SERVICES_PANEL)


def test_own_process_cpu_and_memory_beside_the_job(tmp_path):
    _services(tmp_path, [
        {"t": 0.0, "self": {"cpu_s": 1.0, "rss": 100}},
        {"t": 2.0, "self": {"cpu_s": 2.0, "rss": 300}},
    ])
    rows = series(tmp_path)
    assert _by(rows, "cpu") == [(2.0, {OWN: 0.5})]
    assert _by(rows, "memory") == [(0.0, {OWN: 100}), (2.0, {OWN: 300})]
    assert {r["unit"] for r in rows if r["panel"] == "memory"} == {"bytes"}


def test_curves_that_never_leave_zero_are_left_out(tmp_path):
    # A through-service sweep: torch loaded, nothing reserved. No panel.
    _services(tmp_path, [
        {"t": 0.0, "self": {"cpu_s": 1.0, "reserved": {"0": 0}}},
        {"t": 1.0, "self": {"cpu_s": 1.0, "reserved": {"0": 0}}},
    ])
    rows = series(tmp_path)
    assert not [r for r in rows if r["panel"].startswith("GPU memory")]
    assert not _by(rows, "cpu")


def test_in_process_reservation_per_card(tmp_path):
    _services(tmp_path, [{"t": 0.0, "self": {"reserved": {"0": 2 ** 31, "1": 0}}}])
    gpu = [r for r in series(tmp_path) if r["panel"] == "GPU memory the sweep itself reserved"]
    assert gpu == [{"t": 0.0, "panel": "GPU memory the sweep itself reserved", "unit": "GiB",
                    "values": {"GPU 0": 2.0}}]


def test_write_puts_series_beside_the_monitors_files(tmp_path):
    log = ResourceLog()
    log.mark("ops-de/test", "phase-start")
    log.services.append({"t": 0.0, "self": {"rss": 5}})
    (tmp_path / "events.jsonl").write_text('{"t": 0, "label": "monitor", "kind": "point"}\n')
    log.write(tmp_path)
    assert len((tmp_path / "events.jsonl").read_text().splitlines()) == 2   # appended
    assert json.loads((tmp_path / "series.jsonl").read_text())["values"] == {OWN: 5}


def test_no_services_file_no_series(tmp_path):
    assert series(tmp_path) == []
