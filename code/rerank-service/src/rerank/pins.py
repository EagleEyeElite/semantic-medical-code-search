"""The deployment's pins: which upload of each model this job may load.

``MODEL_PINS`` -- ``name@version#<package_id>=<sha256>``, comma-separated --
is the release's ``rerank.modelDigests`` (semantic-search deployment,
written by pin-release.py), handed to the job by register-rerank.sh and to
the benchmark's rig by its trigger. Every model the job loads -- embedders,
rerankers -- is held to it (gitlab-registry-lib ``pin=``): a
cached copy that is the pinned upload is served without asking the registry,
anything else is fetched and checked, and other bytes under the version are
refused (``PinMismatch``).

There is no unpinned mode. A job whose configuration names a model the pins
do not -- or that was given no pins at all -- refuses to start
(:func:`require`, called by ``rerank.serve`` before anything is imported or
loaded), and :func:`pin_for` refuses the same model again at its load.
"""

from __future__ import annotations

import os
from functools import lru_cache

from gitlab_registry import ModelRef, Pin, parse_pins


@lru_cache(maxsize=1)
def _pins() -> dict[str, Pin]:
    return parse_pins(os.environ.get("MODEL_PINS", ""))


def _specs(var: str) -> list[str]:
    return [s.strip() for s in os.environ.get(var, "").split(",") if s.strip()]


def configured_specs() -> list[str]:
    """Every model this job's configuration may load, as ``name@version``:
    EMBED_MODELS and RERANK_MODELS_ALLOWED (which RERANK_MODELS is a subset
    of). EMBED_MODELS is required; RERANK_MODELS_ALLOWED may be empty only for
    a job without a reranker."""
    if not _specs("EMBED_MODELS"):
        raise RuntimeError("EMBED_MODELS not set: a job states every model it loads")
    specs = _specs("EMBED_MODELS") + _specs("RERANK_MODELS_ALLOWED")
    unversioned = [s for s in specs if not s.partition("@")[2]]
    if unversioned:
        raise RuntimeError(f"{', '.join(unversioned)} without an @version: a pin names a version")
    return list(dict.fromkeys(specs))


def require() -> None:
    """Refuse to start unless every configured model is pinned."""
    pins = _pins()
    if not pins:
        raise RuntimeError(
            "MODEL_PINS is not set: this service loads pinned models only "
            "(the release's rerank.modelDigests, written by pin-release.py)"
        )
    unpinned = [s for s in configured_specs() if s not in pins]
    if unpinned:
        raise RuntimeError(
            f"{', '.join(unpinned)} not pinned (MODEL_PINS names {', '.join(sorted(pins))}); "
            "re-pin the release with pin-release.py"
        )


def pin_for(spec: str) -> Pin:
    """The pin for ``name@version``; a model nobody pinned is refused."""
    pin = _pins().get(spec)
    if pin is None:
        raise RuntimeError(
            f"{spec} is not among the models this deployment pins (MODEL_PINS: "
            f"{', '.join(sorted(_pins())) or 'none'}); refusing to load an upload nobody pinned"
        )
    return pin


def origin(ref: ModelRef) -> dict:
    """What /version says about where a model's bytes came from: ``cache``
    (the pinned copy, the registry not asked) or ``registry`` (fetched and
    held to the pin)."""
    return {"source": ref.source}
