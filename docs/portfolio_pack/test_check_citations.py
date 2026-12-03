"""Tests for check_citations.py, using throwaway git repositories (no network, no ROS)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_citations as cc  # noqa: E402


def _repo(tmp: Path, name: str, files: dict[str, str]) -> tuple[Path, str]:
    root = tmp / name
    root.mkdir()
    run = lambda *a: subprocess.run(["git", "-C", str(root), *a], check=True, capture_output=True, text=True)
    run("init", "-q")
    run("config", "user.email", "t@example.invalid")
    run("config", "user.name", "test")
    for rel, body in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body)
    run("add", "-A")
    run("commit", "-q", "-m", "init")
    sha = run("rev-parse", "--short=7", "HEAD").stdout.strip()
    return root, sha


@pytest.fixture()
def repos(tmp_path):
    p, psha = _repo(tmp_path, "perception", {"a/b.py": "1\n2\n3\n4\n5\n"})
    t, tsha = _repo(tmp_path, "twin", {"twin.sh": "x\ny\n"})
    return {"P": p, "T": t}, psha, tsha


def test_parse_line_and_range_and_bare_sha():
    text = "see `P@abcdef1:x/y.py:12` and `T@1234abc:z.md:3-7`, commit `2e774b4`, number `1234567`"
    cites = cc.parse(text)
    assert [(c.repo, c.sha, c.path, c.first, c.last) for c in cites] == [
        ("P", "abcdef1", "x/y.py", 12, 12),
        ("T", "1234abc", "z.md", 3, 7),
        ("?", "2e774b4", "", 0, 0),
    ]


def test_valid_citations_pass(repos):
    r, psha, tsha = repos
    cites = cc.parse(f"`P@{psha}:a/b.py:2-5` `T@{tsha}:twin.sh:2` `{psha}`")
    assert cc.check(cites, r) == []


def test_line_past_end_fails(repos):
    r, psha, _ = repos
    errs = cc.check(cc.parse(f"`P@{psha}:a/b.py:4-6`"), r)
    assert len(errs) == 1 and "has 5 lines" in errs[0]


def test_missing_file_fails(repos):
    r, psha, _ = repos
    errs = cc.check(cc.parse(f"`P@{psha}:nope.py:1`"), r)
    assert len(errs) == 1 and "file not in that commit" in errs[0]


def test_unknown_commit_fails(repos):
    r, _, _ = repos
    errs = cc.check(cc.parse("`T@deadbee:twin.sh:1` and `fedcba9`"), r)
    assert len(errs) == 2


def test_wrong_repo_fails(repos):
    r, psha, _ = repos
    errs = cc.check(cc.parse(f"`T@{psha}:a/b.py:1`"), r)
    assert len(errs) == 1 and "commit not found" in errs[0]


def test_main_exit_status(repos, tmp_path):
    r, psha, tsha = repos
    good = tmp_path / "good.md"
    good.write_text(f"`P@{psha}:a/b.py:1` `T@{tsha}:twin.sh:1`\n")
    bad = tmp_path / "bad.md"
    bad.write_text(f"`P@{psha}:a/b.py:99`\n")
    base = ["--perception", str(r["P"]), "--twin", str(r["T"])]
    assert cc.main(base + [str(good)]) == 0
    assert cc.main(base + [str(bad)]) == 1
