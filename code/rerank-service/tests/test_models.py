"""Offline tests for the embedder registry (``src/rerank/models.py``).

The registry is what makes a multi-model index queryable, and its two load-bearing
properties are testable without a GPU or the GitLab registry:

* a fingerprint must cost no model load, because search-service asks for all of
  them at startup to decide which retrievers it can offer;
* weights must not be built until the model is actually used.

Both are checked here by counting constructions of a stubbed EmbedderWrapper.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from gitlab_registry import ModelRef

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


@pytest.fixture
def registry_module(monkeypatch, tmp_path):
    """Import models.py with the registry lookup and EmbedderWrapper stubbed out."""
    from rerank import models

    # Footprints a test measures stay in the test: without this, model-a and
    # model-b landed in ~/.cache/rerank-service/footprints on the shared home
    # (2026-09-16) and were read back by the next job that resolved a
    # model of that name.
    monkeypatch.setenv("EMBED_FOOTPRINT_DIR", str(tmp_path / "footprints"))

    resolved: list[tuple[str, str]] = []

    # The REAL ModelRef, not a stand-in for it.
    #
    # This used to be a local StubRef carrying a `fingerprint` string and nothing
    # else, which was the shape the registry returned before models were
    # identified structurally. models.py now reads ref.name, ref.version,
    # ref.project and ref.package_id — the four fields the search-service
    # compares to decide whether a vector field is queryable — and every test in
    # this file had been failing on the missing attributes since.
    #
    # The stub exists to avoid the NETWORK, not the dataclass. Constructing the
    # real one costs nothing, and it means this file cannot drift from the
    # registry's shape again: a field added there fails here immediately rather
    # than at the next person to run the suite.
    def fake_load(model_name, version=None, project=None, config=None, **kw):
        resolved.append((model_name, version))
        return (
            Path(f"/models/{model_name}"),
            ModelRef(
                name=model_name,
                version=version,
                project="proj",
                # An int, as the registry returns it and as index-metadata.json
                # then carries it — which is what made the search-service's
                # identity comparison silently compare null to null.
                package_id=1,
                # The digest over every file of the upload: published beside the
                # four fields, so a deployment can hold the model to its bytes.
                sha256="ab" * 32,
            ),
        )

    class StubEmbedder:
        built: list[str] = []

        # Keyword-only extras, matching EmbedderWrapper: the registry calls it
        # with `devices=` when a model has cards of its own and `gpu_count=`
        # otherwise. The stub took only gpu_count, so every test that actually
        # built an embedder died inside the registry's own error handling with
        # "unexpected keyword argument 'devices'" — reported, correctly, as a
        # model that failed to load.
        def __init__(self, path, model_id, *, gpu_count=0, devices=None, **kw):
            self.path, self.model_id = path, model_id
            self.gpu_count, self.devices = gpu_count, devices
            StubEmbedder.built.append(model_id)

    StubEmbedder.built = []
    monkeypatch.setattr(models, "load_model_from_gitlab_with_ref", fake_load)
    monkeypatch.setattr(models, "make_embedder", StubEmbedder)
    monkeypatch.setattr(models.GitLabConfig, "from_env", staticmethod(lambda: None))
    models._resolved_calls = resolved
    models._StubEmbedder = StubEmbedder
    return models


def test_no_models_configured_is_refused(registry_module, monkeypatch):
    """There is no default set: a job states the models it serves."""
    monkeypatch.delenv("EMBED_MODELS", raising=False)
    with pytest.raises(ValueError, match="EMBED_MODELS"):
        registry_module.EmbedderRegistry()


def test_a_model_without_a_version_is_refused(registry_module):
    with pytest.raises(ValueError, match="names no @version"):
        registry_module.EmbedderRegistry("model-a")


def test_identity_costs_no_model_load(registry_module):
    """/version reports every model without spending VRAM on any of them."""
    reg = registry_module.EmbedderRegistry("model-a@1.0.0,model-b@1.0.0")

    described = reg.describe()
    assert set(described["models"]) == {"model-a", "model-b"}
    assert described["default_model"] == "model-a"
    assert all(not m["loaded"] for m in described["models"].values())
    assert registry_module._StubEmbedder.built == [], "describing must not load weights"

    # And the identity is the registry's own, complete enough to compare
    # against what an index recorded — package_id included, which is what makes
    # a re-upload of the same name and version a different model.
    assert reg.identity("model-b") == {
        "name": "model-b",
        "version": "1.0.0",
        "project": "proj",
        "package_id": 1,
        "sha256": "ab" * 32,
        "source": "registry",
    }


def test_weights_load_once_on_first_use(registry_module):
    reg = registry_module.EmbedderRegistry("model-a@1.0.0,model-b@1.0.0")

    first = reg.embedder("model-b")
    second = reg.embedder("model-b")
    assert first is second, "an embedder is built once and reused"
    assert len(registry_module._StubEmbedder.built) == 1
    assert reg.describe()["models"]["model-b"]["loaded"] is True
    # The model that was never asked for stays unloaded.
    assert reg.describe()["models"]["model-a"]["loaded"] is False


def test_omitting_the_model_uses_the_default(registry_module):
    reg = registry_module.EmbedderRegistry("model-a@1.0.0,model-b@1.0.0")
    assert reg.embedder() is reg.embedder("model-a")


def test_per_model_versions(registry_module):
    """`name@version` pins a model independently of the deployment default."""
    reg = registry_module.EmbedderRegistry("model-a@2.0.0,model-b@1.0.0")
    assert ("model-a", "2.0.0") in registry_module._resolved_calls
    assert ("model-b", "1.0.0") in registry_module._resolved_calls
    # Nested under "model", which is the shape the index records per vector
    # field: describe() publishes the identity object rather than a loose
    # version string, so the two are compared structurally.
    assert reg.describe()["models"]["model-a"]["model"]["version"] == "2.0.0"


def test_unknown_model_names_the_available_ones(registry_module):
    """The error has to be actionable: a caller that guessed wrong needs the list."""
    reg = registry_module.EmbedderRegistry("model-a@1.0.0,model-b@1.0.0")

    with pytest.raises(registry_module.UnknownModelError) as e:
        reg.embedder("biolord")
    assert "biolord" in str(e.value)
    assert "model-a" in str(e.value) and "model-b" in str(e.value)


def test_empty_configuration_is_rejected(registry_module):
    with pytest.raises(ValueError):
        registry_module.EmbedderRegistry(" , ")


# ── the served set changes at runtime ────────────────────────────────────────


def test_set_desired_loads_the_new_and_unloads_the_old(registry_module):
    reg = registry_module.EmbedderRegistry("model-a@1.0.0,model-b@1.0.0")
    reg.embedder("model-a")
    assert reg.describe()["models"]["model-a"]["loaded"] is True

    plan = reg.set_desired(["model-b@1.0.0", "model-c@1.0.0"])
    assert plan["unloading"] == ["model-a"]
    assert set(plan["loading"]) == {"model-b", "model-c"}
    assert reg.wait_idle(timeout=5)

    status = reg.status()
    assert status["desired"] == ["model-b", "model-c"]
    assert status["models"]["model-a"]["state"] == "unloaded"
    assert status["models"]["model-a"]["loaded"] is False
    assert status["models"]["model-b"]["state"] == "ready"
    assert status["models"]["model-c"]["state"] == "ready"
    # /version follows the served set: the unloaded model is no longer offered.
    assert set(reg.describe()["models"]) == {"model-b", "model-c"}
    assert reg.default_name == "model-b"
    with pytest.raises(registry_module.UnknownModelError):
        reg.embedder("model-a")


def test_a_model_with_no_room_waits_and_says_how_many_cards(registry_module, monkeypatch):
    """No card can take it: the model stays wanted, with the reason, and the
    plan names the number of cards the set would need."""
    GiB = 1024**3
    monkeypatch.setattr(
        registry_module.gpu_probe,
        "free_bytes_by_cuda_index",
        lambda: {0: (int(0.5 * GiB), 11 * GiB)},
    )
    reg = registry_module.EmbedderRegistry("model-a@1.0.0")
    plan = reg.set_desired(["model-a@1.0.0", "model-b@1.0.0"])
    assert plan["cards"] == 1
    assert plan["cards_needed"] >= 2
    assert reg.wait_idle(timeout=5)
    for name in ("model-a", "model-b"):
        st = reg.status()["models"][name]
        assert st["state"] == "unloaded"
        assert "card" in st["waiting_reason"]
    with pytest.raises(registry_module.EmbedderUnavailable) as e:
        reg.embedder("model-b")
    assert "card" in str(e.value)


def test_state_changes_reach_subscribers(registry_module):
    reg = registry_module.EmbedderRegistry("model-a@1.0.0")
    seen = []
    off = reg.subscribe(lambda: seen.append(reg.status()["models"]["model-a"]["state"]))
    reg.set_desired(["model-a@1.0.0"])
    assert reg.wait_idle(timeout=5)
    assert "loading" in seen and seen[-1] == "ready"
    off()
    n = len(seen)
    reg.set_desired(["model-a@1.0.0"])
    reg.wait_idle(timeout=5)
    assert len(seen) == n


def test_an_empty_served_set_is_refused(registry_module):
    reg = registry_module.EmbedderRegistry("model-a@1.0.0")
    with pytest.raises(ValueError):
        reg.set_desired([])


def test_plan_says_what_a_set_would_take_without_loading(registry_module, monkeypatch):
    GiB = 1024**3
    monkeypatch.setattr(
        registry_module.gpu_probe,
        "free_bytes_by_cuda_index",
        lambda: {0: (9 * GiB, 11 * GiB)},
    )
    reg = registry_module.EmbedderRegistry("model-a@1.0.0")
    before = len(registry_module._StubEmbedder.built)
    plan = reg.plan(["model-a@1.0.0", "model-b@1.0.0", "model-c@1.0.0"])
    assert plan["models"] == ["model-a", "model-b", "model-c"]
    assert plan["cards"] == 1 and plan["card_bytes"] == 11 * GiB
    assert plan["cards_needed"] >= 1
    assert set(plan["needs_bytes"]) == {"model-a", "model-b", "model-c"}
    assert len(registry_module._StubEmbedder.built) == before, "a plan loads nothing"
    assert reg.names == ["model-a"], "a plan changes nothing"


def test_preload_loads_the_whole_served_set(registry_module):
    reg = registry_module.EmbedderRegistry("model-a@1.0.0,model-b@1.0.0")
    reg.preload()
    assert reg.wait_idle(timeout=5)
    built = sorted(m.split("@")[0] for m in registry_module._StubEmbedder.built)
    assert built == ["model-a", "model-b"], reg.status()
    assert all(m["state"] == "ready" for m in reg.status()["models"].values())


def test_preload_loads_the_models_side_by_side(registry_module, monkeypatch):
    """Five sequential loads were 80 s of a 105 s boot. Each build now runs
    on its own thread: with a build that takes a while, the second must
    start before the first has finished."""
    import threading
    import time

    in_flight = []
    peak = []
    lock = threading.Lock()
    real = registry_module._StubEmbedder

    class SlowEmbedder(real):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            with lock:
                in_flight.append(self.model_id)
                peak.append(len(in_flight))
            time.sleep(0.3)
            with lock:
                in_flight.remove(self.model_id)

    monkeypatch.setattr(registry_module, "make_embedder", SlowEmbedder)
    reg = registry_module.EmbedderRegistry("model-a@1.0.0,model-b@1.0.0,model-c@1.0.0")
    started = time.monotonic()
    reg.preload()
    took = time.monotonic() - started
    assert max(peak) >= 2, "loads did not overlap"
    assert took < 0.8, f"three 0.3 s loads took {took:.2f}s -- sequential"
    assert all(m["state"] == "ready" for m in reg.status()["models"].values())


def test_placement_counts_a_model_that_is_still_coming_up(registry_module, monkeypatch):
    """Two models placed before either has touched the card: the driver still
    reports the card empty, so the second placement must be charged the
    first's estimate, or both go on a card that takes only one."""
    GiB = 1024**3
    # One card with room for one 4 GiB model and not two (2 GiB headroom).
    monkeypatch.setattr(
        registry_module.gpu_probe,
        "free_bytes_by_cuda_index",
        lambda: {0: (7 * GiB, 11 * GiB), 1: (11 * GiB, 11 * GiB)},
    )
    reg = registry_module.EmbedderRegistry("model-a@1.0.0,model-b@1.0.0")
    for m in reg._models.values():
        m.estimate_bytes = 4 * GiB
    with reg._lock:
        first = reg._place(reg._models["model-a"])
        second = reg._place(reg._models["model-b"])
    assert first == ["cuda:0"]
    assert second == ["cuda:1"], "the second model was handed the bytes the first is about to take"


def test_footprint_is_measured_per_worker_process(registry_module, monkeypatch):
    """Loads run side by side, so the card's growth is the sum of several;
    what a model holds is asked of its own worker processes."""
    GiB = 1024**3
    monkeypatch.setattr(
        registry_module.gpu_probe, "free_bytes_by_cuda_index", lambda: {0: (11 * GiB, 11 * GiB)}
    )

    class Proc:
        def __init__(self, pid):
            self.pid = pid

    real = registry_module._StubEmbedder

    class WithWorkers(real):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self._procs = [Proc(4242)]

    monkeypatch.setattr(registry_module, "make_embedder", WithWorkers)
    # NVML: our worker holds 1.5 GiB; a neighbour's worker holds 3 GiB on the same card.
    monkeypatch.setattr(
        registry_module.gpu_probe,
        "process_memory_bytes",
        lambda idx: {4242: int(1.5 * GiB), 9999: 3 * GiB},
    )
    reg = registry_module.EmbedderRegistry("model-a@1.0.0")
    reg.preload()
    assert reg.status()["models"]["model-a"]["memory_bytes"] == int(1.5 * GiB)


def test_the_estimate_prefers_declared_then_packaged_then_remembered_then_the_files(
    registry_module, monkeypatch, tmp_path
):
    import json

    from rerank import footprints

    GiB = 1024**3
    monkeypatch.setattr(footprints, "_core_lib_commit", lambda: "x")
    monkeypatch.setenv("EMBED_MODEL_MEMORY", "model-a=1.5")
    footprints.remember("model-b", "v1", 3 * GiB)
    # model-d carries its own figure; model-a carries one too, and the pin wins.
    packages = tmp_path / "packages"
    for name, gib in (("model-a", 9.0), ("model-d", 2.25)):
        (packages / name).mkdir(parents=True)
        (packages / name / "footprint.json").write_text(json.dumps({"vram_gib": gib}))
    monkeypatch.setattr(registry_module, "_PACKAGE_ROOT_FOR_TESTS", str(packages), raising=False)
    real_load = registry_module.load_model_from_gitlab_with_ref

    def load_with_packages(model_name, version=None, project=None, config=None, **kw):
        path, ref = real_load(model_name, version=version, project=project, config=config, **kw)
        return (packages / model_name, ref)

    monkeypatch.setattr(registry_module, "load_model_from_gitlab_with_ref", load_with_packages)
    reg = registry_module.EmbedderRegistry("model-a@v1,model-b@v1,model-c@v1,model-d@v1")
    st = reg.status()["models"]
    assert reg._models["model-a"].estimate_bytes == int(1.5 * GiB)
    assert st["model-a"]["estimate_source"] == "declared"
    assert st["model-a"]["told_bytes"] == int(1.5 * GiB)
    assert reg._models["model-b"].estimate_bytes == 3 * GiB
    assert st["model-b"]["estimate_source"] == "measured"
    assert st["model-b"]["told_bytes"] is None
    assert st["model-c"]["estimate_source"] == "files"
    assert reg._models["model-d"].estimate_bytes == int(2.25 * GiB)
    assert st["model-d"]["estimate_source"] == "packaged"
    assert st["model-d"]["told_bytes"] == int(2.25 * GiB)
    # Nothing has loaded: nothing to check yet.
    assert st["model-a"]["footprint_check"] is None


def test_a_loaded_model_is_checked_against_what_it_was_told_to_take(registry_module, monkeypatch, caplog):
    """The figure in the pin or the package is a promise the plan builds on;
    once the model has loaded, the measured footprint is held against it
    and the verdict travels with the status (and the /system page)."""
    import logging

    GiB = 1024**3
    monkeypatch.setattr(
        registry_module.gpu_probe, "free_bytes_by_cuda_index", lambda: {0: (11 * GiB, 11 * GiB)}
    )

    class Proc:
        def __init__(self, pid):
            self.pid = pid

    real = registry_module._StubEmbedder

    class WithWorkers(real):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self._procs = [Proc(4242 if "model-a" in self.model_id else 4343)]

    monkeypatch.setattr(registry_module, "make_embedder", WithWorkers)
    monkeypatch.setattr(
        registry_module.gpu_probe,
        "process_memory_bytes",
        lambda idx: {4242: int(1.21 * GiB), 4343: int(2.0 * GiB)},
    )
    # model-a was told 1.25 GiB and holds 1.21: as told. model-b was told 1.0
    # and holds 2.0: over, by a GiB, and the log says so.
    monkeypatch.setenv("EMBED_MODEL_MEMORY", "model-a=1.25,model-b=1.0")
    reg = registry_module.EmbedderRegistry("model-a@1.0.0,model-b@1.0.0")
    with caplog.at_level(logging.WARNING, logger="rerank.models"):
        reg.preload()
    st = reg.status()["models"]
    assert st["model-a"]["footprint_check"] == "ok"
    assert abs(st["model-a"]["footprint_deviation_bytes"] - int(1.21 * GiB - 1.25 * GiB)) <= 1
    assert st["model-b"]["footprint_check"] == "over"
    assert st["model-b"]["footprint_deviation_bytes"] == int(2.0 * GiB) - int(1.0 * GiB)
    assert any("model-b holds 2.00 GiB" in r.getMessage() and "more than the 1.00 GiB" in r.getMessage()
               for r in caplog.records)


def test_the_plan_for_a_set_the_job_holds_is_the_cards_it_holds_it_on(registry_module, monkeypatch):
    """stage 2026-09-17: four models, the reranker and the translator at 9.02
    GiB on one 11 GiB card, the plan wanting two (capacity 9.0 with the
    headroom), and every restart holding a second card empty."""
    GiB = 1024**3
    used = {"bytes": 0}
    monkeypatch.setattr(
        registry_module.gpu_probe,
        "free_bytes_by_cuda_index",
        lambda: {0: (11 * GiB - used["bytes"], 11 * GiB), 1: (11 * GiB, 11 * GiB)},
    )

    class Proc:
        def __init__(self, pid):
            self.pid = pid

    real = registry_module._StubEmbedder
    pids = {"model-a": 1, "model-b": 2, "model-c": 3, "model-d": 4}
    held = {1: int(1.21 * GiB), 2: int(2.28 * GiB), 3: int(2.24 * GiB), 4: int(0.61 * GiB)}

    class WithWorkers(real):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            name = self.model_id.split("@")[0]
            self._procs = [Proc(pids[name])]
            used["bytes"] += held[pids[name]]

    monkeypatch.setattr(registry_module, "make_embedder", WithWorkers)
    monkeypatch.setattr(registry_module.gpu_probe, "process_memory_bytes", lambda idx: dict(held) if idx == 0 else {})
    reg = registry_module.EmbedderRegistry("model-a@1.0.0,model-b@1.0.0,model-c@1.0.0,model-d@1.0.0")
    for name, m in reg._models.items():
        m.estimate_bytes = held[pids[name]]
    # The models are placed while the reranker is still an estimate (its
    # reserve is what the loader nets, main.py), and it lands at 2.68 GiB
    # (with the translator it still loaded then) once they are on: the card ends at 9.02 GiB.
    reg.preload()
    used["bytes"] += int(2.68 * GiB)
    st = reg.status()["models"]
    assert all(m["state"] == "ready" and m["device"] == "cuda:0" for m in st.values()), st
    # The arithmetic alone: 2.68 + 6.34 = 9.02 > 9.0.
    needs = [m.memory_bytes for m in reg._models.values()]
    assert registry_module.placement.cards_needed(needs, 11 * GiB, int(2.68 * GiB)) == 2
    # The plan for the set as served: the one card it is on.
    plan = reg.plan(list(reg._models))
    assert plan["errors"] == {}
    assert plan["cards_needed"] == 1, plan
    # A set the job does not hold whole is still the arithmetic.
    plan = reg.plan(list(reg._models) + ["model-e@1.0.0"])
    assert plan["cards_needed"] == 2, plan


def test_the_reserve_nets_out_what_this_process_has_already_put_on_the_card(registry_module, monkeypatch):
    """The reranker's reserve used to be subtracted whole while the driver was
    already counting the bytes it stood for. As the load lands, the pending
    part shrinks, and a model is not refused the bytes twice."""
    import os

    GiB = 1024**3
    mine = {"bytes": 0}
    monkeypatch.setattr(
        registry_module.gpu_probe, "free_bytes_by_cuda_index", lambda: {0: (11 * GiB - mine["bytes"], 11 * GiB)}
    )
    monkeypatch.setattr(registry_module.gpu_probe, "process_memory_bytes", lambda idx: {os.getpid(): mine["bytes"]})
    own: dict[str, int] = {}
    reg = registry_module.EmbedderRegistry("model-a@1.0.0", own_reservations=own)
    reg.reserve_own("reranker", 3 * GiB)
    assert reg._own_pending_now() == 3 * GiB
    # Two of the three GiB have landed: the driver shows them used, and the
    # reserve only stands for the third.
    mine["bytes"] = 2 * GiB
    assert reg._own_pending_now() == 1 * GiB
    assert reg._cards()[0].free_bytes == 11 * GiB - 2 * GiB - 1 * GiB
    mine["bytes"] = 3 * GiB
    assert reg._own_pending_now() == 0
    reg.release_own("reranker")
    assert reg._own_pending_now() == 0


def test_preload_places_again_once_the_loads_are_measured(registry_module, monkeypatch):
    """stage, 2026-09-16: the first pass placed against estimates and against
    the reranker's reserve while its bytes were also landing on the card, and
    e5-large got "no card" on a card that measured 2.4 GiB free with
    everything loaded. The second pass runs when every load is measured and
    the reserve is gone, and places what was left over."""
    from rerank.readiness import Readiness

    GiB = 1024**3
    card = {"free": 11 * GiB}
    monkeypatch.setattr(
        registry_module.gpu_probe, "free_bytes_by_cuda_index", lambda: {0: (card["free"], 11 * GiB)}
    )

    class Proc:
        def __init__(self, pid):
            self.pid = pid

    real = registry_module._StubEmbedder

    class WithWorkers(real):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self._procs = [Proc(4242)]
            # The load lands: the card's free memory drops by what it holds.
            card["free"] -= 2 * GiB

    monkeypatch.setattr(registry_module, "make_embedder", WithWorkers)
    monkeypatch.setattr(registry_module.gpu_probe, "process_memory_bytes", lambda idx: {4242: 2 * GiB})
    monkeypatch.setattr(registry_module, "OWN_RESERVATION_WAIT_SECONDS", 2.0)

    own: dict[str, int] = {"reranker": 3 * GiB}
    reg = registry_module.EmbedderRegistry("model-a@1.0.0,model-b@1.0.0", own_reservations=own)
    # Estimated at 3 GiB each; measured 2. With the 3 GiB reserve and the 2 GiB
    # headroom the first pass takes model-a (11 - 3 - 2 >= 3) and refuses
    # model-b (11 - 3 - 3 - 2 < 3).
    for m in reg._models.values():
        m.estimate_bytes = 3 * GiB

    # The reranker finishes loading meanwhile: its bytes are on the card and
    # its reserve is released, as main.py does.
    def reranker_lands():
        time.sleep(0.3)
        card["free"] -= int(2.5 * GiB)
        own.pop("reranker")

    import threading
    import time

    threading.Thread(target=reranker_lands, daemon=True).start()
    readiness = Readiness([])
    reg.preload(readiness)
    st = reg.status()["models"]
    assert st["model-a"]["state"] == "ready"
    # Measured: 11 - 2.5 (reranker) - 2 (model-a) = 6.5 free, 2 headroom, 3 needed.
    assert st["model-b"]["state"] == "ready", st["model-b"]
    assert "waiting_reason" not in st["model-b"]
    assert [b.split("@")[0] for b in registry_module._StubEmbedder.built] == ["model-a", "model-b"]
    snap = readiness.snapshot()
    assert snap["status"] == "ready"
    assert all(s["done"] for s in snap["steps"])
    assert "on cuda:0" in [s for s in snap["steps"] if s["key"] == "model:model-b"][0]["detail"]


def test_a_model_without_a_card_still_closes_its_step(registry_module, monkeypatch):
    from rerank.readiness import Readiness

    GiB = 1024**3
    monkeypatch.setattr(
        registry_module.gpu_probe,
        "free_bytes_by_cuda_index",
        lambda: {0: (int(0.5 * GiB), 11 * GiB)},
    )
    readiness = Readiness([])
    reg = registry_module.EmbedderRegistry("model-a@1.0.0")
    reg.preload(readiness)
    snap = readiness.snapshot()
    assert snap["status"] == "ready", snap
    assert "not loaded" in snap["steps"][0]["detail"]


def test_preload_is_a_readiness_step_per_model(registry_module):
    from rerank.readiness import Readiness

    readiness = Readiness([("reranker", "loading the reranking model onto the GPU")])
    readiness.begin("reranker")
    readiness.complete("reranker")
    reg = registry_module.EmbedderRegistry("model-a@1.0.0,model-b@1.0.0")
    assert readiness.ready is True
    reg.preload(readiness)
    snap = readiness.snapshot()
    keys = [s["key"] for s in snap["steps"]]
    assert keys == ["reranker", "model:model-a", "model:model-b"]
    assert all(s["done"] for s in snap["steps"])
    assert "model-a on" in snap["steps"][1]["detail"]
    assert snap["status"] == "ready"
    assert all(m["state"] == "ready" for m in reg.status()["models"].values())


def test_a_card_delta_is_not_booked_when_a_neighbour_was_loading(registry_module, monkeypatch):
    """No per-process accounting (a pod with its own pid namespace): the
    card grew by two models while this one loaded, and that number must not
    become this model's footprint. The estimate stands."""
    import threading

    GiB = 1024**3
    free = {"v": 11 * GiB}
    monkeypatch.setattr(
        registry_module.gpu_probe, "free_bytes_by_cuda_index", lambda: {0: (free["v"], 11 * GiB)}
    )
    monkeypatch.setattr(registry_module.gpu_probe, "process_memory_bytes", lambda idx: None)
    real = registry_module._StubEmbedder
    gate = threading.Barrier(2, timeout=5)

    class Together(real):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            free["v"] -= 3 * GiB  # each load eats the card while the other is in flight
            gate.wait()

    monkeypatch.setattr(registry_module, "make_embedder", Together)
    reg = registry_module.EmbedderRegistry("model-a@1.0.0,model-b@1.0.0")
    reg.preload()
    st = reg.status()["models"]
    assert st["model-a"]["state"] == st["model-b"]["state"] == "ready"
    assert st["model-a"]["memory_bytes"] is None and st["model-b"]["memory_bytes"] is None


def test_a_card_delta_is_booked_when_the_model_loaded_alone(registry_module, monkeypatch):
    GiB = 1024**3
    free = {"v": 11 * GiB}
    monkeypatch.setattr(
        registry_module.gpu_probe, "free_bytes_by_cuda_index", lambda: {0: (free["v"], 11 * GiB)}
    )
    monkeypatch.setattr(registry_module.gpu_probe, "process_memory_bytes", lambda idx: None)
    real = registry_module._StubEmbedder

    class Eats(real):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            free["v"] -= 2 * GiB

    monkeypatch.setattr(registry_module, "make_embedder", Eats)
    reg = registry_module.EmbedderRegistry("model-a@1.0.0")
    reg.preload()
    assert reg.status()["models"]["model-a"]["memory_bytes"] == 2 * GiB


def test_placement_counts_what_this_process_is_loading_onto_the_first_card(registry_module, monkeypatch):
    """The reranker loads into the service process at the same time as the
    embedders are placed. Its bytes are not on the card yet, so the driver
    reports them free; the reservation is what keeps a model off them."""
    GiB = 1024**3
    monkeypatch.setattr(
        registry_module.gpu_probe,
        "free_bytes_by_cuda_index",
        lambda: {0: (7 * GiB, 11 * GiB), 1: (11 * GiB, 11 * GiB)},
    )
    own: dict[str, int] = {}
    reg = registry_module.EmbedderRegistry("model-a@1.0.0", own_reservations=own)
    reg._models["model-a"].estimate_bytes = 4 * GiB
    # Without the reservation the first card takes it (7 - 2 headroom >= 4).
    own["reranker"] = 2 * GiB
    with reg._lock:
        assert reg._place(reg._models["model-a"]) == ["cuda:1"], "handed the bytes the reranker is loading into"
    assert reg._reserved_bytes(reg._cards()) >= 2 * GiB
    own.pop("reranker")
    reg._set_state(reg._models["model-a"], "unloaded", device=None)
    with reg._lock:
        assert reg._place(reg._models["model-a"]) == ["cuda:0"]


@pytest.mark.real_pins
def test_the_embedders_are_loaded_with_their_pins(registry_module, monkeypatch):
    from gitlab_registry import Pin

    from rerank import models, pins

    pins._pins.cache_clear()
    monkeypatch.setenv("MODEL_PINS", f"model-a@1.0.0#42={'c' * 64}")
    seen = {}
    real = models.load_model_from_gitlab_with_ref

    def recording(model_name, version=None, **kw):
        seen[f"{model_name}@{version}"] = kw.get("pin")
        return real(model_name, version=version, **kw)

    monkeypatch.setattr(models, "load_model_from_gitlab_with_ref", recording)
    reg = models.EmbedderRegistry("model-a@1.0.0")
    assert seen == {"model-a@1.0.0": Pin(42, "c" * 64)}
    assert reg.identity()["source"] == "registry"
    pins._pins.cache_clear()
