"""A run is named after everything it measured (scripts/check-run-version.py).

The name has been <date>-<commit> (four sweeps on 2026-09-23 replaced each
other under one name) and <index>-<commit> (a release that changed only a
service needed a commit here to get a name of its own). Since 2026-10-20 the
index part is the index's content hash and every part is labelled. These are
the cases the rule has to get right now.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "check_run_version", Path(__file__).parent.parent / "scripts" / "check-run-version.py"
)
check_run_version = importlib.util.module_from_spec(_spec)
sys.modules["check_run_version"] = check_run_version
_spec.loader.exec_module(check_run_version)
check = check_run_version.check
run_name = check_run_version.run_name

INDEX = "66d7c6b4"
NAME = f"i{INDEX}-b5acf3cae-s8900a238-rec2e4011"


def manifest(index: str | None = INDEX, bench="5acf3cae5868c9a5", search="8900a238db35f871", rerank="ec2e4011fd9fa14b") -> dict:
    return {
        "index": {"version": index} if index else {},
        "benchmark": {"commit": bench} if bench else {},
        "service": {"commit": search} if search else {},
        "embed_service": {"commit": rerank} if rerank else {},
    }


def test_the_name_is_the_index_the_code_and_both_services_from_the_manifest():
    assert run_name(manifest()) == (NAME, None)
    assert check(manifest(), NAME) is None


def test_a_new_service_build_is_a_new_name_without_a_commit_here():
    # The whole point: rerank-service moved, nothing else did.
    other, _ = run_name(manifest(rerank="0badc0de11112222"))
    assert other != NAME and other.endswith("-r0badc0de")
    other, _ = run_name(manifest(search="0badc0de11112222"))
    assert other != NAME and "-s0badc0de-" in other


def test_a_name_that_is_not_what_the_rows_measured_is_refused():
    assert "measured" in check(manifest(), f"{INDEX}-5acf3cae-s8900a238-rec2e4011")  # the unlabelled shape
    assert check(manifest(), f"i{INDEX}-b5acf3cae-s8900a238-r00000000") is not None
    assert check(manifest(), "i11111111-b5acf3cae-s8900a238-rec2e4011") is not None


def test_an_index_version_that_is_not_a_content_hash_has_no_name():
    # <date>-<builder commit> named the build, not the bytes; it is gone.
    for old in ("2026.10.19-03265494", "66d7c6b409400da0", "66D7C6B4"):
        name, why = run_name(manifest(index=old))
        assert name is None and "sha256" in why


def test_a_manifest_missing_any_part_has_no_name():
    for broken in (manifest(index=None), manifest(bench=None), manifest(search=None), manifest(rerank=None)):
        name, why = run_name(broken)
        assert name is None and why
        assert check(broken, NAME) == why


def test_a_part_that_is_not_a_commit_is_not_a_name():
    name, why = run_name(manifest(rerank="dev"))
    assert name is None and "rerank-service" in why
