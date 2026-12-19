# coding: utf-8
"""Exercise mirror policy in local repositories; do not contact GitHub."""
import sys

import pytest

from scripts import sync_upstreams as sync

git = sync.git
REMOTE, SOURCE, TARGET = sync.MIRRORS[0]


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "empty-config"))
    monkeypatch.setattr(sys, "argv", ["sync_upstreams.py"])
    git("init", "-b", "master")
    git("config", "user.name", "Mirror test")
    git("config", "user.email", "mirror@example.invalid")
    for name in sync.URLS:
        path = str(tmp_path / (name + ".git"))
        git("init", "--bare", path)
        git("remote", "add", name, path)
        monkeypatch.setitem(sync.URLS, name, path)
    git("config", "commit.gpgsign", "false")
    git("commit", "--allow-empty", "-m", "base")
    initial = git("rev-parse", "HEAD")
    git("push", "origin", "HEAD:refs/heads/master")
    for remote, branch, target in sync.MIRRORS:
        git("push", "origin", "HEAD:refs/heads/" + target)
        git("push", remote, "HEAD:refs/heads/" + branch)
    return initial


def advance(remote, branch):
    git("commit", "--allow-empty", "-m", "change on " + branch)
    git("push", remote, "HEAD:refs/heads/" + branch)
    return git("rev-parse", "HEAD")


def test_fast_forward_and_dry_run(repo, monkeypatch, capsys):
    tip = advance(REMOTE, SOURCE)
    monkeypatch.setattr(sys, "argv", ["sync", "--dry-run"])
    assert sync.main() == 0
    assert "fast-forward possible" in capsys.readouterr().out
    assert sync.head("origin", TARGET) == repo
    monkeypatch.setattr(sys, "argv", ["sync"])
    assert sync.main() == 0
    assert sync.head("origin", TARGET) == tip
    assert sync.head("origin", "master") == repo
    assert sync.head("origin", sync.MIRRORS[1][2]) == repo
    with pytest.raises(RuntimeError, match="unapproved"):
        sync.sync(REMOTE, SOURCE, "master", False)


def test_rewind_and_divergence(repo):
    local = advance("origin", TARGET)
    with pytest.raises(RuntimeError, match="rewind"):
        sync.sync(REMOTE, SOURCE, TARGET, False)
    git("switch", "--detach", repo)
    advance(REMOTE, SOURCE)
    with pytest.raises(RuntimeError, match="divergence"):
        sync.sync(REMOTE, SOURCE, TARGET, False)
    assert sync.head("origin", TARGET) == local


def test_fetch_failure_is_redacted(repo, monkeypatch, capsys):
    git("remote", "set-url", REMOTE, "local/private-value")
    monkeypatch.setitem(sync.URLS, REMOTE, "local/private-value")
    assert sync.main() == 1
    log = capsys.readouterr().out
    assert "ls-remote failed" in log and "private-value" not in log
    assert log.count("unchanged") == 2
    assert sync.head("origin", TARGET) == repo


def test_missing_and_wrong_remote(repo, capsys):
    with pytest.raises(RuntimeError, match="missing"):
        sync.head(REMOTE, "missing")
    git("remote", "set-url", "--push", "origin", "unused-credential")
    assert sync.main() == 1
    assert "unused-credential" not in capsys.readouterr().out
    assert sync.head("origin", TARGET) == repo


@pytest.mark.parametrize("stage", ["fetch", "push", "verify"])
def test_race_or_failed_push(repo, stage, monkeypatch):
    tip = advance(REMOTE, SOURCE)
    git("switch", "--detach", repo)
    git("commit", "--allow-empty", "-m", "concurrent work")
    other = git("rev-parse", "HEAD")

    def race(*args):
        if stage == "fetch" and args[0] == "fetch":
            git("push", "origin", "HEAD:refs/heads/" + TARGET)
        if args[0] == "push":
            if stage == "verify":
                return ""  # successful transport but ref does not match
            git("push", "origin", "HEAD:refs/heads/" + TARGET)
        return git(*args)

    monkeypatch.setattr(sync, "git", race)
    with pytest.raises(RuntimeError, match="changed|push failed"):
        sync.sync(REMOTE, SOURCE, TARGET, False)
    assert sync.head("origin", TARGET) == (repo if stage == "verify" else other)
    assert sync.head(REMOTE, SOURCE) == tip
