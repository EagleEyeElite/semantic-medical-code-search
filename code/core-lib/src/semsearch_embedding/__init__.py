"""Semantic search embedding package for medical terminology."""

import functools
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .workers import prepare_workers


def __getattr__(name: str):
    """The wrappers, imported on first use rather than with the package.

    ``import semsearch_embedding`` used to cost the whole torch and
    sentence-transformers import (10 s). It is lazy so that
    :func:`prepare_workers` -- which a service calls first thing, to start
    the worker fork server -- can be reached without paying that, and the
    server's imports run beside the service's own instead of after them.
    ``from semsearch_embedding import EmbedderWrapper`` reads exactly as
    before; only the moment the import happens moved.
    """
    if name == "EmbedderWrapper":
        from .embedder import EmbedderWrapper

        return EmbedderWrapper
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

try:
    __version__ = version("core-lib")
except PackageNotFoundError:
    __version__ = "0.0.0-dev"

__all__ = [
    "EmbedderWrapper",
    "prepare_workers",
    "__version__",
    "core_lib_commit",
    "core_lib_info",
]


def core_lib_info() -> dict:
    """What identifies this core-lib build: its version and the commit it came from.

    Both, because they answer different questions and neither is redundant.

    ``commit`` is what actually distinguishes two builds today -- see
    ``core_lib_commit`` for why ``version`` cannot. ``version`` is recorded
    anyway: it is the number that SHOULD carry this meaning, it is embedded in
    every embedding fingerprint as ``core-lib@<version>``, and recording it means
    the day someone starts bumping it, the history already says which builds had
    which version.

    Returns ``{"version": str, "commit": str}``, plus ``"editable": True`` for
    an editable checkout (see ``core_lib_commit``), which nothing may publish;
    raises when the commit is unknowable.
    """
    info = {"version": __version__, "commit": core_lib_commit()}
    if _editable_checkout() is not None:
        info["editable"] = True
    return info


def core_lib_commit() -> str:
    """The commit this core-lib was installed from.

    Asked of the INSTALL, and only of the install. A pip or uv install from git
    writes PEP 610 direct_url.json into the dist-info recording the commit it
    resolved:

        {"url": "...core-lib.git", "vcs_info": {"commit_id": "855e9fc..."}}

    There is deliberately no environment-variable fallback. A fallback here would
    not be a convenience, it would be a way to answer confidently and wrongly:
    CORE_LIB_COMMIT can name one commit while a different one is installed, and
    the point of this function is to state what is actually running. That exact
    disagreement already happened -- a published image carried core-lib d3d1a5f7
    while every declaration in its Dockerfile said 855e9fc.

    An EDITABLE install answers from its checkout instead, for the local loop
    (deployment's dev-stack.sh): ``git rev-parse HEAD`` when the working tree
    is clean, ``<HEAD>+dirty.<12 hex>`` when ``src/`` or ``pyproject.toml``
    differ from it -- the hex is a hash of exactly those differences, so two
    processes running the same uncommitted tree (the index builder, the GPU
    service) report the same string and the guards still pair them, and any
    other tree does not. Asked once per process: the code was imported once.
    core_lib_info() marks such an answer ``editable``; nothing publishes it.

    Raises rather than returning None for the same reason: an install with no git
    provenance -- a wheel built elsewhere, an editable install outside a git
    checkout -- genuinely cannot answer, and a caller that needs the answer
    must fail rather than proceed without it.
    """
    checkout = _editable_checkout()
    if checkout is not None:
        return _checkout_commit(checkout)
    import json
    from importlib.metadata import distribution

    text = distribution("core-lib").read_text("direct_url.json")
    commit = ""
    if text:
        commit = json.loads(text).get("vcs_info", {}).get("commit_id", "").strip()
    if not commit:
        raise RuntimeError(
            "This core-lib was not installed from git, so it cannot say which commit it is. "
            "An editable checkout or a locally built wheel has no PEP 610 vcs_info. Install it "
            "from git (uv pip install 'core-lib @ git+<url>@<commit>') wherever the commit has "
            "to be recorded or verified."
        )
    return commit


#: What of an editable checkout makes a vector: the Python sources and the
#: dependencies. Docs and the java-module (search-service builds that) are not.
_FINGERPRINTED = ("src", "pyproject.toml")


@functools.cache
def _editable_checkout() -> "Path | None":
    """The checkout an editable core-lib was installed from (PEP 660 dir_info), else None."""
    import json
    from importlib.metadata import PackageNotFoundError, distribution
    from urllib.parse import unquote, urlparse

    try:
        text = distribution("core-lib").read_text("direct_url.json")
    except PackageNotFoundError:
        return None
    if not text:
        return None
    record = json.loads(text)
    if not record.get("dir_info", {}).get("editable"):
        return None
    url = urlparse(record.get("url", ""))
    return Path(unquote(url.path)) if url.scheme == "file" else None


@functools.cache
def _checkout_commit(checkout: Path) -> str:
    """HEAD of ``checkout``, with ``+dirty.<hash>`` of its uncommitted changes to _FINGERPRINTED."""
    import hashlib
    import subprocess

    def git(*args: str) -> bytes:
        return subprocess.run(["git", "-C", str(checkout), *args], check=True,
                              capture_output=True).stdout

    try:
        head = git("rev-parse", "HEAD").decode().strip()
        diff = git("diff", "HEAD", "--binary", "--", *_FINGERPRINTED)
        untracked = git("ls-files", "--others", "--exclude-standard", "-z",
                        "--", *_FINGERPRINTED).split(b"\0")
    except (OSError, subprocess.CalledProcessError) as e:
        raise RuntimeError(
            f"This core-lib is an editable install of {checkout}, which is not a git "
            f"checkout git can read ({e}); it cannot say which commit it is."
        ) from e
    untracked = sorted(p for p in untracked if p)
    if not diff and not untracked:
        return head
    h = hashlib.sha256(diff)
    for rel in untracked:
        h.update(b"\0" + rel + b"\0" + (checkout / rel.decode()).read_bytes())
    return f"{head}+dirty.{h.hexdigest()[:12]}"
