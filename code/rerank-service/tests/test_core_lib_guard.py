"""The per-request core-lib guard.

Vectors from two core-lib builds are not comparable, and the failure is silent:
every score comes back a plausible number. search-service checked this once, at
its own startup, and then served stage for six days against an embed service
that had been replaced underneath it.

The fix is not a better poll. Anything that touches this service on a timer
stops its idle timeout from ever firing, and it holds a GPU on a shared cluster.
So the expectation rides on the embed request that was happening anyway.
"""

import pytest
from fastapi import HTTPException

from rerank.core_lib_guard import require_core_lib


def test_no_expectation_enforces_nothing():
    """An older caller keeps working, rather than being refused for not asking."""
    require_core_lib(None, "50fecc6a")
    require_core_lib("", "50fecc6a")


def test_a_matching_commit_passes():
    require_core_lib("50fecc6a", "50fecc6a")


def test_a_different_commit_is_refused():
    with pytest.raises(HTTPException) as raised:
        require_core_lib("855e9fce", "50fecc6a")

    # 409, not 400: the request is well-formed and this service is healthy. What
    # is wrong is the pairing, and it is fixed by deploying a matching index or a
    # matching image, not by changing the request.
    assert raised.value.status_code == 409
    assert "855e9fce" in raised.value.detail
    assert "50fecc6a" in raised.value.detail


def test_a_service_that_cannot_say_is_refused_too():
    """Cannot be shown to match is the same operational answer as does not match."""
    with pytest.raises(HTTPException) as raised:
        require_core_lib("855e9fce", None)
    assert raised.value.status_code == 409
