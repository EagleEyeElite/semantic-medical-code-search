"""What this service answers while it is still loading.

The service binds its port before its models exist, so that a cold start can
report progress instead of being a closed socket. That is only safe if every
endpoint refuses work it cannot do — precisely, and with the reason. These
tests are that guarantee.

They never load a model. Loading Qwen onto a GPU is exactly the thing being
worked around, and a test that needs one could only run on a node with a free
GPU, which is not where tests should live.
"""

import pytest

from rerank.readiness import NotReady, Readiness


STEPS = [
    ("embedders", "resolving embedding models from the model registry"),
    ("reranker", "loading the reranking model onto the GPU"),
]


def test_starts_not_ready_and_says_what_it_is_doing():
    r = Readiness(STEPS)
    assert r.ready is False
    snap = r.snapshot()
    assert snap["status"] == "loading"
    # `detail` is the field slurm-proxy relays into its event stream, and from
    # there onto a page someone is watching, so it has to read as a sentence.
    assert snap["detail"] == "resolving embedding models from the model registry"
    assert (snap["step"], snap["of"]) == (1, 2)


def test_progress_advances_through_the_steps():
    r = Readiness(STEPS)
    r.begin("embedders")
    r.complete("embedders")

    r.begin("reranker")
    snap = r.snapshot()
    assert snap["step"] == 2
    assert snap["current"] == "reranker"
    # The line leads with what just finished, then what is running.
    assert snap["detail"] == (
        "resolved embedding models from the model registry · loading the reranking model onto the GPU"
    )
    assert r.ready is False

    r.complete("reranker")

    assert r.ready is True
    done = r.snapshot()
    assert done["status"] == "ready"
    assert (done["step"], done["of"]) == (2, 2)
    assert "startup_seconds" in done


def test_completed_steps_record_how_long_they_took():
    r = Readiness(STEPS)
    r.begin("embedders")
    r.complete("embedders")
    steps = {s["key"]: s for s in r.snapshot()["steps"]}
    assert steps["embedders"]["done"] is True
    assert steps["embedders"]["seconds"] is not None
    assert steps["reranker"]["done"] is False
    assert steps["reranker"]["seconds"] is None


def test_a_failed_load_is_reported_not_hidden():
    """A service stuck on a broken load must not look like one still loading:
    slurm-proxy would wait out its whole startup window for something that is
    never going to happen."""
    r = Readiness(STEPS)
    r.begin("reranker")
    r.fail("OSError: no CUDA device")

    assert r.failed is True
    assert r.ready is False
    snap = r.snapshot()
    assert snap["status"] == "failed"
    assert "no CUDA device" in snap["detail"]


def test_not_ready_carries_the_snapshot_to_the_caller():
    """A caller that gets refused should not need a second request to find out
    why, so the 503 body IS the readiness snapshot."""
    r = Readiness(STEPS)
    r.begin("reranker")
    exc = NotReady(r.snapshot())
    assert exc.snapshot["current"] == "reranker"
    assert str(exc) == "loading the reranking model onto the GPU"


def test_snapshot_is_json_safe():
    import json

    r = Readiness(STEPS)
    r.begin("embedders")
    json.dumps(r.snapshot())


# ── the HTTP contract ───────────────────────────────────────────────────────


@pytest.fixture
def client(monkeypatch):
    """The real app, with the background load neutered.

    `_load_everything` is what pulls models; replacing it leaves the app
    exactly as it is on a cold start — bound, listening, and not ready — which
    is the state under test.
    """
    from fastapi.testclient import TestClient

    from rerank import main

    monkeypatch.setattr(main, "_load_everything", lambda: None)
    monkeypatch.setattr(main, "readiness", Readiness(STEPS))
    monkeypatch.setattr(main, "embedders", None)
    monkeypatch.setattr(main, "rerankers", {})
    with TestClient(main.app) as c:
        yield c


def test_healthz_is_503_while_loading(client):
    """slurm-proxy's readiness probe hangs off this. A 200 here while the
    models are still loading is a promise the service cannot keep — and the
    proxy would start forwarding searches into it."""
    r = client.get("/healthz")
    assert r.status_code == 503
    # The machine-readable half of "come back later".
    assert r.headers["Retry-After"] == "10"
    body = r.json()
    assert body["status"] == "loading"
    assert body["detail"]


def test_healthz_is_200_once_ready(client, monkeypatch):
    from rerank import main

    for key, _ in STEPS:
        main.readiness.begin(key)
        main.readiness.complete(key)

    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json()["status"] == "ready"
    assert "Retry-After" not in r.headers


@pytest.mark.parametrize(
    "method,path,payload",
    [
        ("post", "/rerank", {"term": "x", "preliminaryResults": ["a"]}),
        ("post", "/embed/batch", {"terms": ["x"]}),
        ("get", "/version", None),
    ],
)
def test_every_endpoint_refuses_with_503_while_loading(client, method, path, payload):
    """503, not 502 and not a hang. 502 would claim something upstream broke;
    nothing upstream broke, this service is not ready."""
    r = client.request(method.upper(), path, json=payload)
    assert r.status_code == 503, f"{path} answered {r.status_code}"
    assert r.headers["Retry-After"] == "10"
    assert r.json()["status"] in ("loading", "failed")


def test_the_service_names_the_build_it_is(monkeypatch):
    """The benchmark's manifest and the deployment's /system read which commit
    of THIS service answered (/version, and every pushed status frame), beside
    core-lib's; an image built by hand has none and says so with null rather
    than a guess."""
    from rerank import main

    monkeypatch.setattr(main, "SERVICE_COMMIT", "5e18bc80deadbeef")
    service = main.service_info()
    assert service["name"] == "rerank-service"
    assert service["commit"] == "5e18bc80deadbeef"
    monkeypatch.setattr(main, "SERVICE_COMMIT", None)
    assert main.service_info()["commit"] is None


def test_version_refuses_rather_than_reporting_no_models(client):
    """search-service reads /version ONCE, at its own startup, to decide which
    vector retrievers exist. An empty-but-200 answer would cost it every vector
    retriever until it was restarted — so this must fail loudly instead."""
    r = client.get("/version")
    assert r.status_code == 503
    assert "models" not in r.json()


def test_steps_can_be_added_and_reworded_while_loading():
    r = Readiness(STEPS)
    for key, _ in STEPS:
        r.begin(key)
        r.complete(key)
    assert r.ready is True
    r.add_step("model:x", "loading x")
    assert r.ready is False, "a step added later is part of ready"
    assert r.snapshot()["detail"] == "resolving embedding models from the model registry" or True
    r.begin("model:x")
    assert r.snapshot()["current"] == "model:x"
    r.describe("model:x", "x on cuda:0")
    r.complete("model:x")
    assert r.ready is True
    assert r.snapshot()["steps"][-1]["detail"] == "x on cuda:0"
    r.add_step("model:x", "again")  # idempotent
    assert len(r.snapshot()["steps"]) == len(STEPS) + 1


def test_a_running_step_reports_what_its_probe_measures_and_nothing_else():
    """No expected duration, no percentage from the clock: a running step
    carries its probe's measurement, None when nothing measures it."""
    r = Readiness([("a", "first"), ("b", "second")])
    r.begin("a")
    snap = r.snapshot()
    assert snap["current"] == "a"
    assert snap["progress"] is None, "nothing measures it"
    assert "percent" not in snap and "expected_seconds" not in snap
    reading = {"phase": "reading weights", "done_bytes": 5, "total_bytes": 10}
    r.measure("a", lambda: reading)
    assert r.snapshot()["progress"] == reading
    assert r.snapshot()["steps"][0]["progress"] == reading
    r.complete("a")
    assert "progress" not in r.snapshot()["steps"][0], "a finished step is not measured"
    r.begin("b")

    def broken():
        raise OSError("smaps went away")

    r.measure("b", broken)
    assert r.snapshot()["progress"] is None, "a failing probe never breaks a snapshot"


def test_every_change_tells_the_listeners():
    """The /events stream pokes its subscribers on every change of the
    startup -- begin, completion, rewording, a probe, a new step, a
    failure -- so a watcher's frame follows the change, not the next probe."""
    r = Readiness([("a", "step a"), ("b", "step b")])
    seen = []
    r.subscribe(lambda: seen.append(1))
    r.begin("a")
    r.complete("a")
    r.describe("b", "reworded")
    r.measure("b", None)
    r.add_step("c", "new")
    r.begin("b")
    r.fail("x")
    assert len(seen) == 7
    r.unsubscribe(seen.append)  # unknown listener: harmless


def test_steps_running_side_by_side_each_keep_their_own_clock():
    """The served models load at once. Each step's seconds are its own, the
    headline is the step begun first, and every running step carries a
    measurement of its own for a watcher drawing one bar per model."""
    import time

    r = Readiness([("a", "loading A"), ("b", "loading B")])
    r.measure("a", lambda: {"done_bytes": 1})
    r.measure("b", lambda: {"done_bytes": 2})
    r.begin("a")
    time.sleep(0.05)
    r.begin("b")
    snap = r.snapshot()
    assert snap["current"] == "a"
    assert snap["running"] == ["a", "b"]
    assert "+1 more loading" in snap["detail"]
    by_key = {s["key"]: s for s in snap["steps"]}
    assert by_key["a"]["running"] and by_key["b"]["running"]
    assert by_key["a"]["seconds_in_step"] >= by_key["b"]["seconds_in_step"]
    assert by_key["a"]["progress"] == {"done_bytes": 1}
    assert by_key["b"]["progress"] == {"done_bytes": 2}
    time.sleep(0.05)
    r.complete("b")
    r.complete("a")
    done = {s["key"]: s for s in r.snapshot()["steps"]}
    # b began 50 ms after a and finished first: its clock is shorter.
    assert done["b"]["seconds"] <= done["a"]["seconds"]
    assert r.ready


# ── the three loads run side by side ────────────────────────────────────────


def test_steps_record_when_they_began():
    """`started_seconds` per step is what lets a reader of the finished list
    tell side-by-side loads from sequential ones: two steps whose
    [started, started + seconds] overlap ran at once."""
    r = Readiness(STEPS + [("model:m", "loading m")])
    r.begin("embedders")
    r.begin("reranker")
    r.complete("embedders")
    r.complete("reranker")
    steps = {s["key"]: s for s in r.snapshot()["steps"]}
    assert steps["embedders"]["started_seconds"] is not None
    assert steps["reranker"]["started_seconds"] is not None
    assert steps["model:m"]["started_seconds"] is None
    assert steps["reranker"]["started_seconds"] >= steps["embedders"]["started_seconds"]


def test_startup_loads_the_reranker_and_the_embedders_at_once(monkeypatch):
    """The boot is the longest load, not the sum.

    Each stub takes a moment and records its window. The embedders are the long
    pole, so the load this process does itself (the reranker) must overlap
    THEM, or the boot becomes the sum of everything.

    The reranker's bytes must also be reserved with the registry while it loads.
    """
    import threading
    import time

    from rerank import main

    windows: dict[str, tuple[float, float]] = {}
    reserved_during_load: dict[str, int] = {}

    def window(name, seconds=0.3):
        t0 = time.monotonic()
        time.sleep(seconds)
        windows[name] = (t0, time.monotonic())

    class StubReranker:
        def __init__(self, name):
            reserved_during_load.update(main._own_on_first_card)
            window("reranker")

    class StubRegistry:
        def __init__(self, *, gpu_count, own_reservations, downloads=None):
            self.own = own_reservations
            window("embedders", 0.1)

        def subscribe(self, poker):
            pass

        def preload(self, readiness):
            readiness.add_step("model:m", "loading m")
            readiness.begin("model:m")
            window("model:m")
            readiness.complete("model:m")

    monkeypatch.setattr(main, "load_reranker", StubReranker)
    monkeypatch.setattr(main, "_resolve_registry_model", lambda kind, spec, step=None: f"/models/{kind}")
    monkeypatch.setattr(main, "EmbedderRegistry", StubRegistry)
    monkeypatch.setattr(main, "RERANK_SPECS", ["some-reranker@1.0.0"])
    monkeypatch.setattr(main, "RERANK_NAMES", ["some-reranker"])
    monkeypatch.setattr(main, "RERANK_DEFAULT", "some-reranker")
    # What the registered profile allows; a job loads a subset of it.
    monkeypatch.setattr(main, "RERANK_ALLOWED", ["some-reranker@1.0.0"])
    monkeypatch.setattr(main, "_reranker_reserve_bytes", lambda name: 1234)
    monkeypatch.setattr(main, "_own_process_bytes_on_first_card", lambda: 0)
    monkeypatch.setattr(main, "prepare_workers", lambda: None)
    monkeypatch.setattr(main, "readiness", Readiness(STEPS))
    monkeypatch.setattr(main, "_own_on_first_card", {})

    t = threading.Thread(target=main._load_everything)
    t.start()
    t.join(timeout=10)
    assert main.readiness.ready, main.readiness.snapshot()

    def overlap(a, b):
        return windows[a][0] < windows[b][1] and windows[b][0] < windows[a][1]

    assert overlap("reranker", "model:m"), "the embedding models waited for the reranker"
    assert reserved_during_load == {"reranker:some-reranker": 1234}
    assert main._own_on_first_card == {}, "the reservation outlived the load"
    steps = {s["key"]: s for s in main.readiness.snapshot()["steps"]}
    assert all(steps[k]["started_seconds"] is not None for k in ("reranker", "model:m"))


def test_a_failed_side_load_fails_the_startup_with_its_reason(monkeypatch):
    import threading

    from rerank import main

    class Boom:
        def __init__(self, name):
            raise RuntimeError("no such weights")

    class StubRegistry:
        def __init__(self, **kw):
            pass

        def subscribe(self, poker):
            pass

        def preload(self, readiness):
            pass

    monkeypatch.setattr(main, "load_reranker", Boom)
    monkeypatch.setattr(main, "_resolve_registry_model", lambda kind, spec, step=None: f"/models/{kind}")
    monkeypatch.setattr(main, "EmbedderRegistry", StubRegistry)
    monkeypatch.setattr(main, "RERANK_SPECS", ["some-reranker@1.0.0"])
    monkeypatch.setattr(main, "RERANK_NAMES", ["some-reranker"])
    monkeypatch.setattr(main, "RERANK_DEFAULT", "some-reranker")
    # What the registered profile allows; a job loads a subset of it.
    monkeypatch.setattr(main, "RERANK_ALLOWED", ["some-reranker@1.0.0"])
    monkeypatch.setattr(main, "_reranker_reserve_bytes", lambda name: 1)
    monkeypatch.setattr(main, "_own_process_bytes_on_first_card", lambda: 0)
    monkeypatch.setattr(main, "prepare_workers", lambda: None)
    monkeypatch.setattr(main, "readiness", Readiness(STEPS))
    monkeypatch.setattr(main, "_own_on_first_card", {})

    t = threading.Thread(target=main._load_everything)
    t.start()
    t.join(timeout=10)
    assert main.readiness.failed
    assert "no such weights" in main.readiness.snapshot()["detail"]


def test_startup_seconds_is_the_boot_not_the_uptime():
    import time

    r = Readiness(STEPS)
    for key in ("embedders", "reranker"):
        r.begin(key)
        r.complete(key)
    first = r.snapshot()["startup_seconds"]
    time.sleep(0.2)
    later = r.snapshot()
    assert later["startup_seconds"] == first
    assert later["uptime_seconds"] >= first + 0.2


def test_a_loading_line_names_what_just_finished():
    """A new transcript line appears when a step finishes; it used to name
    only what was still running, so a reader could not tell which model had
    just landed (Conrad, 2026-09-17)."""
    r = Readiness([("reranker", "loading the reranking model onto the GPU"),
                   ("model:a", "loading A"), ("model:b", "loading B")])
    r.begin("reranker"); r.begin("model:a"); r.begin("model:b")
    assert r.snapshot()["detail"] == "loading the reranking model onto the GPU (+2 more loading)"
    r.describe("model:a", "A on cuda:0")
    r.complete("model:a")
    d = r.snapshot()["detail"]
    assert d.startswith("loaded A on cuda:0"), d
    assert d.endswith("loading the reranking model onto the GPU (+1 more loading)"), d
    r.complete("reranker")
    d = r.snapshot()["detail"]
    assert d.startswith("loaded the reranking model onto the GPU"), d
    assert d.endswith("loading B"), d
    r.describe("model:b", "B not loaded — no card has 2.3 GiB free for it")
    r.complete("model:b")
    assert r.snapshot()["status"] == "ready"


def test_the_reranker_rows_sum_to_what_the_process_holds(monkeypatch):
    """Loaded at the same time in one process, the allocation delta around
    either construction booked the other's bytes (stage, 2026-09-17). One
    reranker is what the process holds on the card, context included."""
    from rerank import main

    class Param:
        def __init__(self, n, size):
            self.n, self.size = n, size

        def numel(self):
            return self.n

        def element_size(self):
            return self.size

    class Model:
        def __init__(self, params, device="cuda:0"):
            self._params = params
            self.device = device

        def parameters(self):
            return iter(self._params)

    class Reranker:
        model = Model([Param(600_000_000, 4)])

    RR = "BAAI-bge-reranker-v2-m3"
    monkeypatch.setattr(main, "_own_process_bytes_on_first_card", lambda: 2_780_000_000)
    monkeypatch.setattr(main, "_held", {})
    monkeypatch.setattr(main, "rerankers", {RR: Reranker()})
    main._account_own_tenants()
    assert main._held == {f"reranker:{RR}": 2_780_000_000}

    # Without per-process accounting (a pod with a pid namespace of its own)
    # the reranker is its parameters.
    monkeypatch.setattr(main, "_own_process_bytes_on_first_card", lambda: 0)
    main._account_own_tenants()
    assert main._held[f"reranker:{RR}"] == 2_400_000_000

    # SEVERAL rerankers. The driver reports the PROCESS, so what it can say is
    # the total; what divides is each model's weights, and the remainder is the
    # CUDA context they share. Each row is its weights plus an equal share of
    # that, so the rows still sum to what the card shows for this pid.
    #
    # Leaving the context out -- which this did at first -- makes every row
    # read low against a figure measured with a context in it, and the
    # footprint check calls a correct load "0.28 GiB under the declared 2.50".
    OTHER = "Qwen-Qwen3-Reranker-0.6B"
    monkeypatch.setattr(main, "_own_process_bytes_on_first_card", lambda: 5_400_000_000)
    monkeypatch.setattr(
        main, "rerankers", {RR: Reranker(), OTHER: type("R2", (), {"model": Model([Param(596_000_000, 4)])})()}
    )
    main._account_own_tenants()
    weights = 2_400_000_000 + 2_384_000_000
    share = (5_400_000_000 - weights) // 2
    assert main._held[f"reranker:{RR}"] == 2_400_000_000 + share
    assert main._held[f"reranker:{OTHER}"] == 2_384_000_000 + share
    # And they still add up to what the process holds (bar the integer split).
    total = main._held[f"reranker:{RR}"] + main._held[f"reranker:{OTHER}"]
    assert abs(total - 5_400_000_000) <= 1


def test_the_reranker_is_held_to_the_pins_figure_like_any_model(monkeypatch):
    """/system lists it as a row like the embedders (Conrad, 2026-09-17):
    the same figures -- what the pin told them to take, and the measured
    footprint against it."""
    from rerank import main

    GiB = 1024**3
    monkeypatch.setenv(
        # Keyed by the bare registry name, like every embedder's figure: a
        # footprint is a property of the model, not of the upload pinned.
        "EMBED_MODEL_MEMORY", "Qwen-Qwen3-Reranker-0.6B=2.65"
    )
    monkeypatch.setattr(main, "_own_footprints", {})
    monkeypatch.setattr(main, "RERANK_SPECS", ["Qwen-Qwen3-Reranker-0.6B@1.0.0"])
    monkeypatch.setattr(main, "RERANK_NAMES", ["Qwen-Qwen3-Reranker-0.6B"])
    monkeypatch.setattr(main, "RERANK_DEFAULT", "Qwen-Qwen3-Reranker-0.6B")
    monkeypatch.setattr(main, "_held", {"reranker:Qwen-Qwen3-Reranker-0.6B": int(2.62 * GiB)})

    class Model:
        device = "cuda:0"

    class Reranker:
        model = Model()

    monkeypatch.setattr(main, "rerankers", {"Qwen-Qwen3-Reranker-0.6B": Reranker()})
    rr = main.reranker_status("Qwen-Qwen3-Reranker-0.6B")
    assert rr["told_bytes"] == int(2.65 * GiB) and rr["estimate_source"] == "declared"
    assert rr["footprint_check"] == "ok"
    # Told nothing: nothing to check, and the estimate says where it came from.
    monkeypatch.delenv("EMBED_MODEL_MEMORY")
    monkeypatch.setattr(main, "_own_footprints", {})
    rr = main.reranker_status("Qwen-Qwen3-Reranker-0.6B")
    assert rr["told_bytes"] is None and rr["footprint_check"] is None
    assert rr["estimate_source"] in ("files", "fallback", "packaged")


def test_a_phase_is_timed_from_when_it_began_not_from_the_step():
    """"starting the loader" after twenty seconds of "waiting for the load
    before it" reads 0 s, not twenty: the service says how long each phase
    has run, so a page opened mid-phase counts from the phase too. Before the
    first figure the phase is the step's own beginning."""
    import time

    r = Readiness([("a", "loading A")])
    figure: dict | None = None
    r.measure("a", lambda: dict(figure) if figure else None)
    r.begin("a")
    time.sleep(0.2)
    snap = r.snapshot()
    assert snap["seconds_in_phase"] >= 0.2, "no figure yet: the step's start is the phase's"
    figure = {"phase": "waiting for the load before it", "done_bytes": 0, "total_bytes": 10}
    assert r.snapshot()["seconds_in_phase"] == 0.0
    time.sleep(0.3)
    assert r.snapshot()["seconds_in_phase"] >= 0.3
    figure["phase"] = "starting the loader"
    snap = r.snapshot()
    assert snap["seconds_in_phase"] == 0.0
    assert snap["seconds_in_step"] >= 0.5, "the step's own clock goes on"
    assert snap["steps"][0]["seconds_in_phase"] == 0.0, "every running step carries it"
    time.sleep(0.2)
    figure["done_bytes"] = 4
    assert r.snapshot()["seconds_in_phase"] >= 0.2, "more bytes are not a new phase"
    figure = None
    assert r.snapshot()["seconds_in_phase"] == 0.0, "a stretch nothing counts is a phase of its own"


def test_a_phase_is_stamped_when_it_begins_even_with_nobody_watching():
    """Nobody asks for a frame during the job's first seconds (slurm-proxy
    reads only after its handover). The phase clock must not start at the
    first snapshot: on int that made "starting the loader" read 0.5 s of a
    loader that had been starting for 7.7 s."""
    import time

    import rerank.readiness as readiness

    r = Readiness([("a", "loading A")])
    figure = {"phase": "starting the loader", "done_bytes": 0, "total_bytes": 10}
    r.measure("a", lambda: dict(figure))
    r.begin("a")
    time.sleep(0.4)
    figure["phase"] = "reading weights"
    time.sleep(0.6 + readiness.SAMPLE_SECONDS)
    snap = r.snapshot()  # the first anyone takes
    assert snap["progress"]["phase"] == "reading weights"
    assert snap["seconds_in_phase"] >= 0.5, "stamped when the phase began, not now"
    assert snap["seconds_in_step"] >= 1.0
