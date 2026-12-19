# coding: utf-8
"""Fast-forward only the three reviewed mirrors; never check out their code."""
import argparse
from datetime import datetime, timezone
import os
import re
import subprocess


MIRRORS = (
    ("upstream-14790897", "master", "fork/14790897-v8.7"),
    ("upstream-tiaod", "master", "fork/tiaod-v8.3"),
    ("upstream-shoal-rat", "v9", "fork/shoal-rat-v9"),
)
URLS = {"origin": "https://github.com/MarkShawn007/Handright.git",
        "upstream": "https://github.com/Gsllchb/Handright.git"}
for remote, _, _ in MIRRORS:
    owner = remote.removeprefix("upstream-")
    URLS[remote] = f"https://github.com/{owner}/Handright.git"


def git(*args: str) -> str:
    # Remote diagnostics can contain credentials or untrusted commit text.
    try:
        return subprocess.check_output(
            ["git", "--no-replace-objects", *args], stderr=subprocess.PIPE,
            env=dict(os.environ, GIT_TERMINAL_PROMPT="0"), timeout=120,
            encoding="utf-8", errors="replace").rstrip("\n")
    except (subprocess.SubprocessError, OSError) as exc:
        raise RuntimeError(f"git {args[0]} failed (network, permissions or "
                           "repository state); check manually") from exc


def validate_remotes() -> None:
    if git("config", "--type=bool", "--default=false", "--get",
           "remote.origin.mirror") != "false":
        raise RuntimeError("mirror pushes are not allowed")
    for name, expected in URLS.items():
        for flag in ([], ["--push"]):
            url = git("remote", "get-url", "--all", *flag, name)
            if url not in (expected, expected.removesuffix(".git")):
                raise RuntimeError(f"unexpected or multiple URLs for {name}")


def head(remote: str, branch: str) -> str:
    ref = "refs/heads/" + branch
    row = git("ls-remote", "--heads", remote, ref)
    sha, _, actual = row.partition("\t")
    if actual != ref or not re.fullmatch("[0-9a-f]{40}", sha):
        raise RuntimeError(f"missing or invalid branch {remote}/{branch}")
    return sha


def changes(before: str, after: str) -> str:
    files = git("diff", "--no-ext-diff", "--no-renames", "--name-only",
                "-z", before, after).split("\0")[:-1]
    checks = {"full tests and API compatibility"}
    for path in files:
        if path.startswith("handright/hand/"):
            checks.add("handwriting segmentation and synthesis")
        elif path.startswith(("handright/_", "handright/paper",
                              "handright/effects", "handright/io")):
            checks.add("seeded image, layout and PDF comparison")
        elif path.startswith("handright/"):
            checks.add("CLI, Web and MCP smoke tests")
        elif path.startswith((".github/", "setup", "pyproject", "requirements")):
            checks.add("workflow review, build and minimum dependencies")
    count = git("rev-list", "--count", before + ".." + after)
    return (f"{count} commits, {len(files)} files; "
            f"check: {', '.join(sorted(checks))}")


def sync(remote: str, source: str, target: str, dry_run: bool) -> None:
    if (remote, source, target) not in MIRRORS:
        raise RuntimeError("unapproved mirror")
    print(f"{datetime.now(timezone.utc).isoformat()} "
          f"{remote}/{source} -> origin/{target}", flush=True)
    before = head("origin", target)
    tip = head(remote, source)
    print(f"  before={before} upstream={tip}")
    if tip == before:
        print(f"  unchanged after={before}")
        return
    for name, branch in (("origin", target), (remote, source)):
        git("fetch", "--no-tags", "--no-recurse-submodules",
            "--no-write-fetch-head", "--refmap=", name, "refs/heads/" + branch)
    try:
        git("merge-base", "--is-ancestor", before, tip)
    except RuntimeError:
        raise RuntimeError("divergence, rewind or incomplete history; "
                           "review the two histories manually") from None
    print("  " + changes(before, tip))
    if head(remote, source) != tip or head("origin", target) != before:
        raise RuntimeError("branch changed during fetch; re-evaluate")
    if dry_run:
        print(f"  dry-run: fast-forward possible; after={before}")
        return
    try:
        git("push", "--no-follow-tags", "--recurse-submodules=no", "origin",
            f"{tip}:refs/heads/{target}")
    except RuntimeError:
        current = head("origin", target)
        raise RuntimeError(f"push failed; after={current}; check concurrent "
                           "updates, network and permissions") from None
    current = head("origin", target)
    print(f"  after={current}")
    if current != tip or head(remote, source) != tip:
        raise RuntimeError("branch changed during push; re-evaluate")
    print("  fast-forward verified")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true",
                        help="inspect history without pushing")
    args = parser.parse_args()
    try:
        validate_remotes()
    except RuntimeError as exc:
        print(f"ERROR: {exc}")
        return 1
    failed = False
    for mapping in MIRRORS:
        try:
            sync(*mapping, args.dry_run)
        except RuntimeError as exc:
            failed = True
            print(f"ERROR: {exc}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
