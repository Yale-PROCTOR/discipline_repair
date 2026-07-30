"""Workspace preparation and checkpointing."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

from dr_agent.artifacts import ARTIFACT_DIR
from dr_agent.command import run_command

logger = logging.getLogger(__name__)

GIT_DIR = ".git"

_EXCLUDED_FROM_COPY = ("target", GIT_DIR, ARTIFACT_DIR)
_EXCLUDED_WITH_HISTORY = ("target", ARTIFACT_DIR)

CHECKPOINT_MESSAGE = "dr-agent checkpoint"


class WorkspaceError(RuntimeError):
    """The output destination is unusable."""


def stage_copy(source: Path, destination: Path, *, keep_history: bool = False) -> None:
    """Copy a project tree, materialising symlinks and dropping build output.

    `keep_history` carries an existing repository across, so our checkpoints land
    on top of whatever the project already recorded and go out with it.  Copies
    made only to be thrown away -- the analyzer's staged tree -- do without.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    excluded = _EXCLUDED_WITH_HISTORY if keep_history else _EXCLUDED_FROM_COPY
    shutil.copytree(
        source,
        destination,
        symlinks=False,
        ignore=shutil.ignore_patterns(*excluded),
        dirs_exist_ok=True,
    )
    if keep_history:
        _drop_a_borrowed_gitdir(destination)


def _drop_a_borrowed_gitdir(project: Path) -> None:
    """Remove a `.git` that only points at a repository living elsewhere.

    A worktree or submodule has a `.git` file rather than a directory.  Copied,
    it still refers to the original, and our commits would land in someone
    else's repository.
    """
    borrowed = project / GIT_DIR
    if borrowed.is_file():
        borrowed.unlink()
        logger.info("dropped a %s pointing outside the project", GIT_DIR)


def check_destination(destination: Path) -> None:
    """Refuse a destination holding anything but this run's own artifacts."""
    existing = [
        entry
        for entry in (destination.iterdir() if destination.exists() else ())
        if entry.name != ARTIFACT_DIR
    ]
    if existing:
        raise WorkspaceError(f"output destination is not empty: {destination}")


def prepare_workspace(source: Path, destination: Path) -> Path:
    """Copy the input project to `destination` and return it."""
    if not (source / "Cargo.toml").exists():
        raise WorkspaceError(f"no Cargo.toml in input project: {source}")

    check_destination(destination)
    stage_copy(source, destination, keep_history=True)
    logger.info("prepared workspace %s from %s", destination, source)
    return destination


def deliver(workspace: Path, destination: Path) -> Path:
    """Copy the finished project out of the workspace, leaving build output behind."""
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        workspace,
        destination,
        symlinks=False,
        ignore=shutil.ignore_patterns("target"),
        dirs_exist_ok=True,
    )
    logger.info("delivered the repaired project to %s", destination)
    return destination


def init_checkpoint(project: Path) -> bool:
    """Initialise the undo buffer.  Returns False if git is unavailable.

    `git init` over an inherited repository re-initialises it without touching
    its history, so the baseline commit below simply extends what was there.
    """
    inherited = (project / GIT_DIR).is_dir()
    if not run_command(["git", "init"], cwd=project).ok:
        logger.warning("git init failed in %s; checkpointing disabled", project)
        return False
    logger.info(
        "checkpointing %s the project's own history",
        "on top of" if inherited else "without",
    )
    _configure_identity(project)
    _write_exclusions(project)
    return checkpoint(project, "dr-agent baseline")


def _write_exclusions(project: Path) -> None:
    """Keep the artifacts and the build output out of the checkpoints.

    `git add -A` will not stage an ignored path and `git clean -fd` carries no `-x`,
    so an excluded directory also survives a rollback -- which is what lets the
    evidence for a rejected attempt outlive it.  This must happen before the
    baseline commit: once a path is tracked, excluding it later has no effect.
    """
    exclude = project / ".git" / "info" / "exclude"
    exclude.parent.mkdir(parents=True, exist_ok=True)
    with exclude.open("a", encoding="utf-8") as handle:
        handle.write(f"\n/{ARTIFACT_DIR}/\n/target/\n")


def diff(project: Path) -> str:
    """The working-tree changes since the last checkpoint.

    `--intent-to-add` first, so a file the agent created shows up as an addition
    rather than as nothing at all.
    """
    run_command(["git", "add", "--all", "--intent-to-add"], cwd=project)
    return run_command(["git", "diff", "HEAD"], cwd=project).stdout


def checkpoint(project: Path, message: str = CHECKPOINT_MESSAGE) -> bool:
    """Commit the current tree state so it can be restored later."""
    if not run_command(["git", "add", "-A"], cwd=project).ok:
        return False
    committed = run_command(
        ["git", "commit", "--allow-empty", "-m", message], cwd=project
    )
    return committed.ok


def revert(project: Path) -> bool:
    """Discard every change made since the last checkpoint."""
    reset = run_command(["git", "reset", "--hard", "HEAD"], cwd=project)
    clean = run_command(["git", "clean", "-fd"], cwd=project)
    if not (reset.ok and clean.ok):
        logger.error("revert failed in %s: %s", project, reset.output or clean.output)
        return False
    return True


def _configure_identity(project: Path) -> None:
    """Set a local git identity so commits work without global configuration."""
    run_command(["git", "config", "user.email", "dr-agent@localhost"], cwd=project)
    run_command(["git", "config", "user.name", "dr-agent"], cwd=project)
