"""The image installs the private libraries by the commit in the Dockerfile,
not from uv.lock (they are stripped before `uv sync` and installed with a token
afterwards). So the tests, which run against the lock, say nothing about the
image unless the two name the same commit -- which is what this holds.

1c9962b2 bumped gitlab-registry-lib in uv.lock only: the suite passed, and the
image crashed at the first model it resolved (ModelRef had no sha256).
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_gitlab_registry_lib_in_the_image_is_the_one_in_the_lock():
    dockerfile = (ROOT / "Dockerfile").read_text()
    lock = (ROOT / "uv.lock").read_text()
    image = re.search(r"^ARG GITLAB_REGISTRY_LIB_COMMIT=([0-9a-f]+)$", dockerfile, re.M).group(1)
    locked = re.search(r"gitlab-registry-lib\.git#([0-9a-f]{40})", lock).group(1)
    assert len(image) >= 7
    assert locked.startswith(image), (
        f"the Dockerfile installs gitlab-registry-lib {image}, uv.lock (what the tests ran) has {locked[:8]}"
    )
