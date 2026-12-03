#!/usr/bin/env python3
"""Check every code citation in the portfolio pack against git.

Citation forms checked (inside the Markdown files):

* ``P@<sha>:<path>:<line>`` or ``P@<sha>:<path>:<a>-<b>``: a line (range) in engr7001-perception at that commit.
* ``T@<sha>:<path>:<line>``: the same in engr7001-digital-twin.
* A bare commit SHA in backticks (7-40 hex chars, e.g. `2e774b4`): it must name a commit in either repository.

A citation fails when the commit, the file at that commit, or the line range does not exist.

Usage::

    python3 docs/portfolio_pack/check_citations.py [--perception PATH] [--twin PATH] [FILES...]

Defaults: this repository and ``../engr7001-digital-twin`` next to it; all ``*.md`` files in this folder.
Exit status 0 when every citation resolves, 1 otherwise.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

LINE_CITE = re.compile(r"\b([PT])@([0-9a-f]{7,40}):([A-Za-z0-9_./\-]+):(\d+)(?:-(\d+))?")
BARE_SHA = re.compile(r"`([0-9a-f]{7,40})`")


@dataclass(frozen=True)
class Citation:
    source: str      # markdown file
    lineno: int      # line in the markdown file
    repo: str        # "P", "T" or "?" (bare sha)
    sha: str
    path: str = ""
    first: int = 0
    last: int = 0


def parse(text: str, source: str = "<text>") -> list[Citation]:
    out: list[Citation] = []
    for n, line in enumerate(text.splitlines(), 1):
        spans = []
        for m in LINE_CITE.finditer(line):
            a = int(m.group(4))
            b = int(m.group(5)) if m.group(5) else a
            out.append(Citation(source, n, m.group(1), m.group(2), m.group(3), a, b))
            spans.append(m.span())
        for m in BARE_SHA.finditer(line):
            if any(s <= m.start() < e for s, e in spans):
                continue
            # Skip all-digit tokens (numbers in backticks are not SHAs).
            if m.group(1).isdigit():
                continue
            out.append(Citation(source, n, "?", m.group(1)))
    return out


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)


def commit_exists(repo: Path, sha: str) -> bool:
    return _git(repo, "cat-file", "-e", f"{sha}^{{commit}}").returncode == 0


def file_line_count(repo: Path, sha: str, path: str) -> int | None:
    r = _git(repo, "show", f"{sha}:{path}")
    if r.returncode != 0:
        return None
    return len(r.stdout.splitlines())


def check(cites: list[Citation], repos: dict[str, Path]) -> list[str]:
    errors: list[str] = []
    cache: dict[tuple[str, str, str], int | None] = {}
    for c in cites:
        where = f"{c.source}:{c.lineno}"
        if c.repo == "?":
            if not any(commit_exists(r, c.sha) for r in repos.values()):
                errors.append(f"{where}: commit {c.sha} not found in any repository")
            continue
        repo = repos[c.repo]
        if not commit_exists(repo, c.sha):
            errors.append(f"{where}: {c.repo}@{c.sha}: commit not found")
            continue
        key = (c.repo, c.sha, c.path)
        if key not in cache:
            cache[key] = file_line_count(repo, c.sha, c.path)
        n = cache[key]
        if n is None:
            errors.append(f"{where}: {c.repo}@{c.sha}:{c.path}: file not in that commit")
        elif not (1 <= c.first <= c.last <= n):
            errors.append(f"{where}: {c.repo}@{c.sha}:{c.path}:{c.first}-{c.last}: file has {n} lines")
    return errors


def main(argv: list[str] | None = None) -> int:
    here = Path(__file__).resolve().parent
    perception_root = here.parents[1]
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--perception", type=Path, default=perception_root)
    ap.add_argument("--twin", type=Path, default=perception_root.parent / "engr7001-digital-twin")
    ap.add_argument("files", nargs="*", type=Path)
    args = ap.parse_args(argv)
    files = args.files or sorted(here.glob("*.md"))
    cites: list[Citation] = []
    for f in files:
        cites.extend(parse(f.read_text(encoding="utf-8"), f.name))
    errors = check(cites, {"P": args.perception, "T": args.twin})
    n_line = sum(1 for c in cites if c.repo != "?")
    print(f"{len(cites)} citations in {len(files)} files ({n_line} file:line, {len(cites) - n_line} bare SHAs)")
    for e in errors:
        print("FAIL", e)
    print("OK" if not errors else f"{len(errors)} failed")
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
