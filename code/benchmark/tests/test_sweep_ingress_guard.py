"""The sweep's refusal to measure through an OpenShift route.

A sweep through the ingress is not a slower version of the same measurement,
it is a measurement of the ingress: the route cuts every request at 120 s, one
batched request of fifteen retrievers over 256 queries needs roughly 510 s on
the largest split, the pod is capped at one CPU, and nothing tells the service
when the client gives up -- so the retry ladder queues behind its own
wreckage. On 2026-09-21 that cost four hours and two runs, each missing a BM25
row whose published value is 0.9999.

The guard is asserted here rather than left to the CI job, because $
SEARCH_SERVICE_URL is a PROJECT-level variable: it is inherited by every job in
the project whether or not its author meant it to be, and --index-url defaults
from it.
"""

import importlib.util
from pathlib import Path

import pytest

SWEEP = Path(__file__).resolve().parents[1] / "scripts" / "sweep.py"


def _sweep_module():
    spec = importlib.util.spec_from_file_location("sweep_ingress_under_test", SWEEP)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Args:
    def __init__(self, index_url, allow_ingress=False):
        self.index_url = index_url
        self.allow_ingress = allow_ingress


class Parser:
    """Stands in for argparse, which would SystemExit and swallow the message."""

    def __init__(self):
        self.message = None

    def error(self, message):
        self.message = message
        raise SystemExit(2)


INGRESS = "https://search-service-semantic-search-stage.apps.example.org"


def test_an_openshift_route_is_refused():
    sweep = _sweep_module()
    parser = Parser()
    with pytest.raises(SystemExit):
        sweep._refuse_ingress(Args(INGRESS), parser)
    assert "refusing to measure through the OpenShift route" in parser.message
    # The message has to carry the way out, or it is just a wall.
    assert "SEARCH_SERVICE_URL" in parser.message


def test_every_environment_of_the_project_is_refused_not_just_stage():
    sweep = _sweep_module()
    for env in ("dev", "int", "stage"):
        parser = Parser()
        url = f"https://search-service-semantic-search-{env}.apps.example.org"
        with pytest.raises(SystemExit):
            sweep._refuse_ingress(Args(url), parser)
        assert parser.message, env


def test_localhost_is_what_the_slurm_stack_exports_and_must_pass():
    sweep = _sweep_module()
    parser = Parser()
    # the cluster launcher picks a free port and exports SEARCH_SERVICE_URL for it.
    sweep._refuse_ingress(Args("http://127.0.0.1:52343"), parser)
    assert parser.message is None


def test_no_url_at_all_is_an_in_process_run_and_not_this_guard_s_business():
    sweep = _sweep_module()
    parser = Parser()
    sweep._refuse_ingress(Args(None), parser)
    assert parser.message is None


def test_allow_ingress_overrides_and_the_manifest_is_what_records_it(capsys):
    sweep = _sweep_module()
    parser = Parser()
    sweep._refuse_ingress(Args(INGRESS, allow_ingress=True), parser)
    assert parser.message is None
    assert "cannot be published" in capsys.readouterr().out
