"""The app module imports none of the heavy libraries.

The port is bound once rerank.main is imported, and the job publishes no
endpoint before that: no handover, no progress, no load. With the heavy
libraries imported at module level that was 8-10 s of every start (stage, 2026-10-19:
"the container is starting" for 14 s of 25). The load threads import them.
"""

import os
import subprocess
import sys

HEAVY = ("torch", "transformers", "sentence_transformers", "sklearn")


def test_importing_the_app_imports_no_heavy_library():
    code = (
        "import sys, rerank.main; "
        f"print(','.join(m for m in {HEAVY!r} if m in sys.modules))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, check=True,
        env={**os.environ, "PYTHONPATH": "src"},
    ).stdout.strip()
    assert out == "", f"imported with the app: {out}"
