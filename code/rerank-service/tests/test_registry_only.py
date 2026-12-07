"""Every model comes from the GitLab model registry, and nothing else can.

This is a guarantee, not a habit: importing `rerank` switches the HuggingFace
Hub off for the process (src/rerank/__init__.py), so a model that was not
published cannot be loaded by ANY path through this service -- including a
from_pretrained call in code nobody has read lately. What is worth pinning is
that the switch is thrown and that it cannot be unset by configuration, since
an operator who sets HF_HUB_OFFLINE=0 is asking for exactly the thing it
prevents.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

SRC = str(Path(__file__).parent.parent / "src")
sys.path.insert(0, SRC)


def _in_fresh_process(code: str, env: dict | None = None) -> str:
    """Run `code` in a new interpreter: the offline switch is thrown at import,
    and this module's own import has already thrown it here."""
    e = {**os.environ, "PYTHONPATH": SRC}
    e.update(env or {})
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=e)
    assert out.returncode == 0, out.stderr
    return out.stdout.strip()


def test_importing_the_package_switches_the_hub_off():
    got = _in_fresh_process(
        "import os; import rerank; "
        "print(os.environ['HF_HUB_OFFLINE'], os.environ['TRANSFORMERS_OFFLINE'])",
        # Explicitly unset beforehand, so this proves the import sets them
        # rather than that the surrounding environment happened to.
        env={"HF_HUB_OFFLINE": "", "TRANSFORMERS_OFFLINE": ""},
    )
    assert got == "1 1"


def test_an_operator_cannot_switch_the_hub_back_on():
    # setdefault would let this through, which is why it is a plain assignment.
    got = _in_fresh_process(
        "import os; import rerank; print(os.environ['HF_HUB_OFFLINE'])",
        env={"HF_HUB_OFFLINE": "0"},
    )
    assert got == "1"


def test_the_service_names_every_model_it_loads_as_a_registry_spec():
    """Every pinned model is a spec (name@version), not a HuggingFace id.

    A HuggingFace id has a "/" in its name; a registry name does not. That is
    the shape preflight refuses in values/<env>.yaml, and these are the
    defaults it refuses in code.
    """
    got = _in_fresh_process(
        "import os\n"
        "os.environ.pop('RERANK_MODELS', None)\n"
        "from rerank import main\n"
        "print('\\n'.join(main.RERANK_SPECS))\n"
    ).splitlines()
    for spec in got:
        name, sep, version = spec.partition("@")
        assert sep and version, f"{spec} pins no version"
        assert "/" not in name, f"{spec} is a HuggingFace id, not a registry name"
