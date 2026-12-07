"""core_lib_commit() of an editable checkout: HEAD, or HEAD plus a hash of the uncommitted tree."""

import subprocess
from pathlib import Path

import pytest

import semsearch_embedding as se


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True,
                          text=True).stdout.strip()


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    repo = tmp_path / "core-lib"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "m.py").write_text("x = 1\n")
    (repo / "pyproject.toml").write_text("[project]\n")
    (repo / "AGENTS.md").write_text("docs\n")
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "init")
    return repo


def commit_of(repo: Path) -> str:
    se._checkout_commit.cache_clear()
    return se._checkout_commit(repo)


def test_clean_checkout_is_its_head(checkout: Path) -> None:
    assert commit_of(checkout) == _git(checkout, "rev-parse", "HEAD")


def test_docs_do_not_make_it_dirty(checkout: Path) -> None:
    (checkout / "AGENTS.md").write_text("other docs\n")
    (checkout / "NOTES.md").write_text("new\n")
    assert commit_of(checkout) == _git(checkout, "rev-parse", "HEAD")


def test_a_change_is_named_by_its_content(checkout: Path) -> None:
    head = _git(checkout, "rev-parse", "HEAD")
    (checkout / "src" / "m.py").write_text("x = 2\n")
    first = commit_of(checkout)
    assert first.startswith(head + "+dirty.") and len(first) == len(head) + 19
    # The same tree, asked again (another process): the same string.
    assert commit_of(checkout) == first
    (checkout / "src" / "m.py").write_text("x = 3\n")
    assert commit_of(checkout) != first
    (checkout / "src" / "m.py").write_text("x = 2\n")
    assert commit_of(checkout) == first


def test_an_untracked_source_counts(checkout: Path) -> None:
    (checkout / "src" / "new.py").write_text("y = 1\n")
    one = commit_of(checkout)
    assert "+dirty." in one
    (checkout / "src" / "new.py").write_text("y = 2\n")
    assert commit_of(checkout) != one


def test_not_a_checkout_raises(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="not a git checkout"):
        commit_of(tmp_path)
