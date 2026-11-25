"""Workspace preparation and checkpointing."""

from __future__ import annotations

import logging
import shutil
from collections.abc import Callable, Iterable
from pathlib import Path

from dr_agent.command import remaining_work_time, run_command

logger = logging.getLogger(__name__)

GIT_DIR = ".git"

_EXCLUDED_FROM_COPY = ("target", GIT_DIR)
_EXCLUDED_WITH_HISTORY = ("target",)

CHECKPOINT_MESSAGE = "dr-agent checkpoint"


class WorkspaceError(RuntimeError):
    """The output destination is unusable."""


def _copy_ignore(excluded: tuple[str, ...]) -> Callable[[str, list[str]], set[str]]:
    pattern_ignore = shutil.ignore_patterns(*excluded)

    def _ignore(directory: str, names: list[str]) -> set[str]:
        ignored = set(pattern_ignore(directory, names))
        dir_path = Path(directory).resolve()
        for name in names:
            p = Path(directory) / name
            if p.is_symlink():
                try:
                    target_resolved = p.resolve()
                    if target_resolved == dir_path or dir_path.is_relative_to(
                        target_resolved
                    ):
                        ignored.add(name)
                except Exception:
                    pass
        return ignored

    return _ignore


def stage_copy(source: Path, destination: Path, *, keep_history: bool = False) -> None:
    """Copy a project tree, materialising symlinks and dropping build output.

    `keep_history` carries an existing repository across, so our checkpoints land
    on top of whatever the project already recorded and go out with it.  Copies
    made only to be thrown away -- the analyzer's staged tree -- do without.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    excluded = _EXCLUDED_WITH_HISTORY if keep_history else _EXCLUDED_FROM_COPY

    def copy_file(src: str, dst: str) -> str:
        remaining_work_time()
        return shutil.copy2(src, dst)

    shutil.copytree(
        source,
        destination,
        symlinks=False,
        ignore=_copy_ignore(excluded),
        copy_function=copy_file,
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
    """Refuse a destination holding existing files."""
    if destination.exists() and any(destination.iterdir()):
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
    """Deliver the finished project to destination and remove the working copy."""
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        workspace,
        destination,
        symlinks=False,
        ignore=_copy_ignore(("target",)),
        dirs_exist_ok=True,
    )
    shutil.rmtree(workspace)
    logger.info("delivered the repaired project to %s", destination)
    return destination


def clean_workdir(workdir: Path, preserve: Path | None = None) -> None:
    """Sweep workdir clean, preserving `preserve` path if nested inside."""
    try:
        if not workdir.exists():
            return
        preserve_resolved = preserve.resolve() if preserve is not None else None
        items = list(workdir.iterdir())
    except Exception as error:
        logger.warning("failed to inspect workdir %s: %s", workdir, error)
        return
    for item in items:
        try:
            item_resolved = item.resolve()
            if preserve_resolved is not None and (
                item_resolved == preserve_resolved
                or preserve_resolved.is_relative_to(item_resolved)
            ):
                continue
            if item.is_dir() and not item.is_symlink():
                shutil.rmtree(item, ignore_errors=True)
            else:
                item.unlink(missing_ok=True)
        except Exception as error:
            logger.warning("failed to clean up %s: %s", item, error)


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
    """Keep build output and compiler leftovers out of the checkpoints.

    `git add -A` will not stage an ignored path and `git clean -fd` carries no `-x`,
    so an excluded directory also survives a rollback.  This must happen before the
    baseline commit: once a path is tracked, excluding it later has no effect.
    """
    patterns = ("/target/", "*.d", "*.o", "*.tmp")
    exclude = project / ".git" / "info" / "exclude"
    exclude.parent.mkdir(parents=True, exist_ok=True)
    with exclude.open("a", encoding="utf-8") as handle:
        handle.write("\n" + "\n".join(patterns) + "\n")

    gitignore = project / ".gitignore"
    existing = gitignore.read_text(encoding="utf-8") if gitignore.exists() else ""
    existing_lines = set(existing.splitlines())
    to_add = [p for p in patterns if p not in existing_lines]
    if to_add:
        with gitignore.open("a", encoding="utf-8") as handle:
            if existing and not existing.endswith("\n"):
                handle.write("\n")
            handle.write("\n".join(to_add) + "\n")


def diff(project: Path) -> str:
    """The working-tree changes since the last checkpoint.

    `--intent-to-add` first, so a file the agent created shows up as an addition
    rather than as nothing at all.  `--binary`, so the patch applies back to the
    same tree even when a binary file changed.
    """
    run_command(["git", "add", "--all", "--intent-to-add"], cwd=project)
    return run_command(["git", "diff", "--binary", "HEAD"], cwd=project).stdout


def changed_files(project: Path) -> list[str]:
    """Paths changed since the last checkpoint, created and deleted ones included."""
    run_command(["git", "add", "--all", "--intent-to-add"], cwd=project)
    changed = run_command(
        ["git", "diff", "--name-only", "--no-renames", "HEAD"], cwd=project
    ).stdout
    return sorted(line for line in changed.splitlines() if line)


def protected_among(paths: Iterable[str], protected: Iterable[str]) -> list[str]:
    """The `paths` covered by `protected`: an exact path, or a directory with `/`."""
    rules = tuple(protected)
    return sorted(
        path
        for path in paths
        if any(
            path.startswith(rule) if rule.endswith("/") else path == rule
            for rule in rules
        )
    )


def restore(project: Path, paths: Iterable[str]) -> None:
    """Return `paths` to their state at the last checkpoint.

    A path the checkpoint does not hold was created since, and is removed.
    """
    for path in paths:
        if run_command(["git", "checkout", "HEAD", "--", path], cwd=project).ok:
            continue
        run_command(
            ["git", "rm", "--cached", "--force", "--quiet", "--", path], cwd=project
        )
        (project / path).unlink(missing_ok=True)


def checkpoint(project: Path, message: str = CHECKPOINT_MESSAGE) -> bool:
    """Commit the current tree state so it can be restored later."""
    if not run_command(["git", "add", "-A"], cwd=project).ok:
        return False
    committed = run_command(
        ["git", "commit", "--allow-empty", "-m", message], cwd=project
    )
    return committed.ok


def head(project: Path) -> str | None:
    """The last checkpoint's commit, or None if there is none."""
    result = run_command(["git", "rev-parse", "HEAD"], cwd=project)
    if not result.ok:
        return None
    return result.stdout.strip() or None


def checkpoints_since(project: Path, revision: str) -> list[str]:
    """The messages of the checkpoints made after `revision`, oldest first."""
    log = run_command(
        ["git", "log", "--reverse", "--format=%s", f"{revision}..HEAD"], cwd=project
    )
    return log.stdout.splitlines() if log.ok else []


def committed_since(
    project: Path, revision: str, *, excluding: Iterable[str] = ()
) -> str:
    """The changes checkpointed after `revision`, as one patch, without the paths
    `excluding`.  Changes not yet checkpointed are left out; binary ones are kept."""
    pathspec = [".", *(f":(exclude){path}" for path in excluding)]
    return run_command(
        ["git", "diff", "--binary", revision, "HEAD", "--", *pathspec], cwd=project
    ).stdout


def apply(project: Path, patch: Path) -> bool:
    """Apply `patch`, as `diff` or `committed_since` wrote it, to the working tree."""
    applied = run_command(
        ["git", "apply", "--whitespace=nowarn", str(patch)], cwd=project
    )
    if not applied.ok:
        logger.error("%s does not apply in %s: %s", patch, project, applied.output)
    return applied.ok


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
    run_command(
        ["git", "config", "user.email", "discipline@proctor.local"], cwd=project
    )
    run_command(["git", "config", "user.name", "Discipline Repair Agent"], cwd=project)
