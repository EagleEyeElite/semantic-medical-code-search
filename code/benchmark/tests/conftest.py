"""Shared fixtures.

No test here skips itself. A test that needs something this machine may not
have carries a marker instead, and fails when it is selected without it:

    e2e   a running search-service: ``--service-url`` (or ``SSB_E2E_URL``).
          Deselected by default (pyproject addopts).
    gpu   a CUDA device.
    tfc   the tfc fat jar (vendor/tfc/) and a JVM; test_tfc_bridge
          also a real ClaML file (TFC_TEST_CLAML, TFC_TEST_CLAML_WHO).

    pytest -m e2e --service-url http://localhost:8080
"""

from __future__ import annotations

import os

import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--service-url",
        action="store",
        default=os.environ.get("SSB_E2E_URL"),
        help="Base URL of a running search-service to run the e2e regressions against.",
    )


@pytest.fixture(scope="session")
def service_url(request) -> str:
    url = request.config.getoption("--service-url")
    assert url, "the e2e regressions need a search-service: --service-url or SSB_E2E_URL"
    return url.rstrip("/")
