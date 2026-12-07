"""Refuse to embed for an index built by different code.

Kept out of ``main`` deliberately: ``main`` imports core-lib, which is a heavy
native dependency installed separately in the image, so anything living there
cannot be exercised by a plain unit test. This is the one piece of logic in the
embed path that must be provably right, so it is a pure function taking both
commits and nothing else.
"""

from __future__ import annotations

from typing import Optional

from fastapi import HTTPException


def require_core_lib(expected: Optional[str], actual: Optional[str]) -> None:
    """Raise 409 unless the caller's index and this service share a core-lib.

    Vectors from two core-lib builds are not comparable, and the failure is
    silent: every score comes back a plausible number, in the right order of
    magnitude, and nothing in the response looks wrong. The per-field embedding
    fingerprints cannot catch it either — their version component comes from
    core-lib's pyproject, which read one value across changes that altered the
    bytes.

    CHECKED PER REQUEST, not once. search-service used to verify this at its own
    startup and then trust it; on 2026-09-02 that meant six days of stage serving
    document vectors from core-lib 855e9fc against query vectors from 50fecc6.
    This service is a SLURM job whose profile is re-registered independently of
    the deployment calling it, so there is no moment after which the answer stays
    true.

    A poll would have been the wrong fix: anything touching this service on a
    timer stops its idle timeout from firing, and it holds a GPU on a shared
    cluster. Riding on the embed request that was happening anyway costs nothing
    and cannot keep the job awake.

    ``expected`` empty means an older caller, or an index too old to record its
    commit: nothing is enforced, because refusing a caller for not asking would
    break every deployment that has not been rebuilt yet.

    ``actual`` empty is refused, though. An embedder that cannot identify its own
    code cannot be shown to match, and "cannot be shown to match" is the same
    operational answer as "does not match".
    """
    if not expected:
        return
    if expected == (actual or ""):
        return
    raise HTTPException(
        # 409, not 400: the request is well-formed and this service is healthy.
        # What is wrong is the pairing of an index with an image, and the fix is
        # a deployment change rather than a different request.
        status_code=409,
        detail=(
            f"CORE-LIB MISMATCH: the caller's index was built with {expected}, "
            f"this service embeds with {actual or 'an unreported commit'}. "
            "Document vectors and query vectors would come out of different code, "
            "so the scores would be meaningless rather than visibly wrong. Deploy "
            "an index built with this service's core-lib, or an image built with "
            "the index's."
        ),
    )
