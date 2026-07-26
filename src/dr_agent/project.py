"""Workspace preparation and checkpointing."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

from dr_agent.command import run_command

logger = logging.getLogger(__name__)

_EXCLUDED_FROM_COPY = ("target", ".git")

CHECKPOINT_MESSAGE = "dr-agent checkpoint"


class WorkspaceError(RuntimeError):
    """The output destination is unusable."""


def stage_copy(source: Path, destination: Path) -> None:
    """Copy a project tree, materialising symlinks and dropping build output."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        source,
        destination,
        symlinks=False,
        ignore=shutil.ignore_patterns(*_EXCLUDED_FROM_COPY),
        dirs_exist_ok=True,
    )


def prepare_workspace(source: Path, destination: Path) -> Path:
    """Copy the input project to `destination` and return it."""
    if not (source / "Cargo.toml").exists():
        raise WorkspaceError(f"no Cargo.toml in input project: {source}")

    if destination.exists() and any(destination.iterdir()):
        raise WorkspaceError(f"output destination is not empty: {destination}")

    stage_copy(source, destination)
    logger.info("prepared workspace %s from %s", destination, source)
    return destination


def init_checkpoint(project: Path) -> bool:
    """Initialise the undo buffer.  Returns False if git is unavailable."""
    if not run_command(["git", "init"], cwd=project).ok:
        logger.warning("git init failed in %s; checkpointing disabled", project)
        return False
    _configure_identity(project)
    return checkpoint(project, "dr-agent baseline")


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
