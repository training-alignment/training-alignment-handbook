#!/usr/bin/env python3
"""Block internal or machine-identifying content from reaching the public repo.

Checks generic patterns (GPU model names, hosts, IPs, emails, driver
versions) plus the concrete terms in the untracked `.sanitize-denylist`
(one Python regex per line, `#` comments; matched case-insensitively unless
the line starts with `(?-i)`).

Usage:
  python scripts/sanitize_check.py          # staged changes (pre-commit)
  python scripts/sanitize_check.py --all    # every tracked file
  python scripts/sanitize_check.py --range origin/main..HEAD  # pre-push
Exit status 1 when anything matches.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DENYLIST = ROOT / ".sanitize-denylist"

GENERIC = {
    # A40 and A16 are exempt: the handbook's own public test machines.
    "GPU or accelerator model": r"\b(?!A40\b|A16\b)(?:[AHL]\d{2,3}[A-Z]?|GB\d{3}|B[12]\d{2}|RTX\s?\d{4}|MI\d{3}X?|Ascend\s?\d+|TPU\s?v\d)\b",
    "driver version": r"\bdriver\s+\d{3}\.\d+(?:\.\d+)?",
    "IPv4 address": r"\b(?:\d{1,3}\.){3}\d{1,3}\b",
    "email address": r"\b[A-Za-z0-9][\w.%+-]*@[A-Za-z0-9-]+\.[A-Za-z]{2,}\b",
    "host or node name": r"\b(?:node\d+|gpu-host|worker-\d+|utun\d+)\b",
}
# Lines allowed despite a generic hit (public facts, e.g. a citation's DOI).
ALLOW = [re.compile(p) for p in (r"noreply@anthropic\.com", r"doi\.org/",
                                  r"\b127\.0\.0\.1\b", r"(?i)cuda|cudnn|cublas")]
SELF = "scripts/sanitize_check.py"  # holds the generic patterns themselves


def load_denylist() -> dict[str, re.Pattern]:
    pats: dict[str, re.Pattern] = {}
    for name, rx in GENERIC.items():
        pats[name] = re.compile(rx)
    if DENYLIST.exists():
        for line in DENYLIST.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("(?-i)"):
                pats[f"internal term #{len(pats)}"] = re.compile(line[5:])
            else:
                pats[f"internal term #{len(pats)}"] = re.compile(line, re.I)
    else:
        print("warning: .sanitize-denylist missing; only generic checks run",
              file=sys.stderr)
    return pats


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True,
                          capture_output=True, text=True,
                          errors="replace").stdout


def added_lines(diff: str):
    path = None
    for line in diff.splitlines():
        if line.startswith("+++ "):
            path = line[6:] if line.startswith("+++ b/") else None
        elif line.startswith("+") and not line.startswith("+++") and path:
            yield path, line[1:]


def tracked_lines():
    for path in git("ls-files").splitlines():
        p = ROOT / path
        if not p.is_file():
            continue
        yield path, None  # the path itself
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for line in text.splitlines():
            yield path, line


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--all", action="store_true")
    g.add_argument("--range")
    args = ap.parse_args()
    pats = load_denylist()

    if args.all:
        items = tracked_lines()
    elif args.range:
        items = added_lines(git("diff", "--unified=0", args.range))
        msgs = git("log", "--format=%B", args.range)
        items = list(items) + [("<commit message>", l) for l in msgs.splitlines()]
    else:
        diff = git("diff", "--cached", "--unified=0")
        names = git("diff", "--cached", "--name-only", "--diff-filter=AR")
        items = list(added_lines(diff)) + [(n, None) for n in names.splitlines()]

    hits = 0
    for path, line in items:
        if path == SELF:
            continue
        text = path if line is None else line
        if any(a.search(text) for a in ALLOW):
            continue
        for name, rx in pats.items():
            m = rx.search(text)
            if m:
                hits += 1
                where = f"{path} (file name)" if line is None else path
                print(f"{where}: {name}: {m.group(0)!r}")
                break
    if hits:
        print(f"\n{hits} hit(s). Rewrite generically; see CLAUDE.md.",
              file=sys.stderr)
        return 1
    print("sanitize_check: clean")
    return 0


if __name__ == "__main__":
    sys.exit(main())
