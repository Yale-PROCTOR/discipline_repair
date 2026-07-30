from __future__ import annotations

from pathlib import Path

import pytest

from dr_agent.artifacts import ARTIFACT_DIR
from dr_agent.command import run_command
from dr_agent.project import (
    WorkspaceError,
    checkpoint,
    deliver,
    diff,
    init_checkpoint,
    prepare_workspace,
    revert,
    stage_copy,
)


@pytest.fixture
def source(tmp_path: Path) -> Path:
    project = tmp_path / "input"
    (project / "src").mkdir(parents=True)
    (project / "Cargo.toml").write_text("[package]\nname = 'x'\n")
    (project / "src" / "lib.rs").write_text("fn main() {}\n")
    return project


class TestPrepareWorkspace:
    def test_copies_the_tree(self, source: Path, tmp_path: Path) -> None:
        workspace = prepare_workspace(source, tmp_path / "out")
        assert (workspace / "src" / "lib.rs").read_text() == "fn main() {}\n"

    def test_input_is_never_modified(self, source: Path, tmp_path: Path) -> None:
        """The component contract makes the input project read-only."""
        workspace = prepare_workspace(source, tmp_path / "out")
        (workspace / "src" / "lib.rs").write_text("changed\n")
        assert (source / "src" / "lib.rs").read_text() == "fn main() {}\n"

    def test_build_artifacts_are_not_copied(self, source: Path, tmp_path: Path) -> None:
        (source / "target").mkdir()
        (source / "target" / "big.bin").write_text("x" * 100)
        workspace = prepare_workspace(source, tmp_path / "out")
        assert not (workspace / "target").exists()

    def test_symlinked_content_is_materialised(
        self, source: Path, tmp_path: Path
    ) -> None:
        """Benchmarks symlink into the corpus, which must not be written through."""
        real = tmp_path / "elsewhere.rs"
        real.write_text("// real\n")
        (source / "src" / "linked.rs").symlink_to(real)

        workspace = prepare_workspace(source, tmp_path / "out")
        copied = workspace / "src" / "linked.rs"
        assert not copied.is_symlink()
        assert copied.read_text() == "// real\n"

    def test_rejects_a_non_empty_destination(
        self, source: Path, tmp_path: Path
    ) -> None:
        destination = tmp_path / "out"
        destination.mkdir()
        (destination / "stale.txt").write_text("x")
        with pytest.raises(WorkspaceError, match="not empty"):
            prepare_workspace(source, destination)

    def test_the_artifact_directory_does_not_count_as_occupied(
        self, source: Path, tmp_path: Path
    ) -> None:
        """The transcript starts before the copy, so the destination already has it."""
        destination = tmp_path / "out"
        (destination / ARTIFACT_DIR).mkdir(parents=True)
        assert prepare_workspace(source, destination) == destination

    def test_artifacts_are_not_copied_into_a_staged_tree(
        self, source: Path, tmp_path: Path
    ) -> None:
        """Otherwise every instrumentation pass duplicates the run's own evidence."""
        (source / ARTIFACT_DIR).mkdir()
        (source / ARTIFACT_DIR / "run.log").write_text("x")
        workspace = prepare_workspace(source, tmp_path / "out")
        assert not (workspace / ARTIFACT_DIR).exists()

    def test_rejects_a_project_without_a_manifest(self, tmp_path: Path) -> None:
        empty = tmp_path / "empty"
        empty.mkdir()
        with pytest.raises(WorkspaceError, match="Cargo.toml"):
            prepare_workspace(empty, tmp_path / "out")


class TestDeliver:
    def test_the_project_reaches_the_destination(
        self, source: Path, tmp_path: Path
    ) -> None:
        workspace = prepare_workspace(source, tmp_path / "staging")
        (workspace / "src" / "lib.rs").write_text("// repaired\n")

        out = deliver(workspace, tmp_path / "out")
        assert (out / "src" / "lib.rs").read_text() == "// repaired\n"

    def test_build_output_is_left_behind(self, source: Path, tmp_path: Path) -> None:
        workspace = prepare_workspace(source, tmp_path / "staging")
        (workspace / "target").mkdir()
        (workspace / "target" / "big.bin").write_text("x" * 100)

        out = deliver(workspace, tmp_path / "out")
        assert not (out / "target").exists()

    def test_it_lands_beside_the_run_artifacts(
        self, source: Path, tmp_path: Path
    ) -> None:
        """The transcript is already there when the project arrives."""
        workspace = prepare_workspace(source, tmp_path / "staging")
        destination = tmp_path / "out"
        (destination / ARTIFACT_DIR).mkdir(parents=True)
        (destination / ARTIFACT_DIR / "log.err").write_text("x")

        deliver(workspace, destination)
        assert (destination / ARTIFACT_DIR / "log.err").exists()
        assert (destination / "Cargo.toml").exists()


class TestCheckpointing:
    def test_revert_restores_the_checkpointed_tree(
        self, source: Path, tmp_path: Path
    ) -> None:
        workspace = prepare_workspace(source, tmp_path / "out")
        assert init_checkpoint(workspace)

        (workspace / "src" / "lib.rs").write_text("// a bad repair\n")
        (workspace / "src" / "stray.rs").write_text("// left behind\n")

        assert revert(workspace)
        assert (workspace / "src" / "lib.rs").read_text() == "fn main() {}\n"
        assert not (workspace / "src" / "stray.rs").exists()

    def test_accepted_work_survives_a_later_revert(
        self, source: Path, tmp_path: Path
    ) -> None:
        workspace = prepare_workspace(source, tmp_path / "out")
        init_checkpoint(workspace)

        (workspace / "src" / "lib.rs").write_text("// a good repair\n")
        assert checkpoint(workspace, "repair")

        (workspace / "src" / "lib.rs").write_text("// a bad follow-up\n")
        revert(workspace)
        assert (workspace / "src" / "lib.rs").read_text() == "// a good repair\n"


class TestArtifactSurvival:
    """Evidence lives inside the workspace, so `revert` must not be able to take it.

    The rejected attempts are exactly the ones worth reading afterwards.
    """

    def test_artifacts_survive_a_revert(self, source: Path, tmp_path: Path) -> None:
        workspace = prepare_workspace(source, tmp_path / "out")
        init_checkpoint(workspace)

        evidence = workspace / ARTIFACT_DIR / "iterations" / "01-x" / "prompt.md"
        evidence.parent.mkdir(parents=True)
        evidence.write_text("the prompt that was sent\n")

        (workspace / "src" / "lib.rs").write_text("// a bad repair\n")
        assert revert(workspace)

        assert evidence.read_text() == "the prompt that was sent\n"

    def test_build_output_is_never_committed(
        self, source: Path, tmp_path: Path
    ) -> None:
        """`cargo build` runs in the workspace, so `target/` exists by checkpoint."""
        workspace = prepare_workspace(source, tmp_path / "out")
        init_checkpoint(workspace)

        (workspace / "target").mkdir()
        (workspace / "target" / "big.bin").write_text("x" * 100)
        checkpoint(workspace, "repair")

        tracked = run_command(["git", "ls-files"], cwd=workspace).stdout
        assert "target" not in tracked

    def test_artifacts_are_never_committed(self, source: Path, tmp_path: Path) -> None:
        """A tracked artifact directory could not be excluded later."""
        workspace = prepare_workspace(source, tmp_path / "out")
        (workspace / ARTIFACT_DIR).mkdir()
        (workspace / ARTIFACT_DIR / "run.log").write_text("x")

        init_checkpoint(workspace)
        checkpoint(workspace, "repair")

        tracked = run_command(["git", "ls-files"], cwd=workspace).stdout
        assert ARTIFACT_DIR not in tracked


class TestInheritedHistory:
    """A project arriving with a repository keeps it, and our commits extend it.

    The delivered project carries the result, so an earlier stage's record of
    what it did is not thrown away by ours.
    """

    def test_an_existing_repository_comes_along(
        self, source: Path, tmp_path: Path
    ) -> None:
        _commit(source, "from an earlier stage")
        workspace = prepare_workspace(source, tmp_path / "out")
        assert (workspace / ".git").is_dir()

    def test_our_checkpoints_land_on_top_of_it(
        self, source: Path, tmp_path: Path
    ) -> None:
        _commit(source, "from an earlier stage")
        workspace = prepare_workspace(source, tmp_path / "out")
        assert init_checkpoint(workspace)

        log = run_command(["git", "log", "--format=%s"], cwd=workspace).stdout
        assert "dr-agent baseline" in log
        assert "from an earlier stage" in log

    def test_a_revert_cannot_reach_past_our_baseline(
        self, source: Path, tmp_path: Path
    ) -> None:
        """The inherited commits are history, not something we may roll back into."""
        _commit(source, "from an earlier stage")
        workspace = prepare_workspace(source, tmp_path / "out")
        init_checkpoint(workspace)

        (workspace / "src" / "lib.rs").write_text("// a bad repair\n")
        assert revert(workspace)
        assert (workspace / "src" / "lib.rs").read_text() == "fn main() {}\n"

    def test_a_project_without_one_still_gets_a_fresh_repository(
        self, source: Path, tmp_path: Path
    ) -> None:
        workspace = prepare_workspace(source, tmp_path / "out")
        assert init_checkpoint(workspace)

        log = run_command(["git", "log", "--format=%s"], cwd=workspace).stdout
        assert log.strip() == "dr-agent baseline"

    def test_a_gitdir_pointing_elsewhere_is_dropped(
        self, source: Path, tmp_path: Path
    ) -> None:
        """A worktree's `.git` is a file; copied, our commits would go to its repo."""
        elsewhere = tmp_path / "somebody-elses"
        elsewhere.mkdir()
        (source / ".git").write_text(f"gitdir: {elsewhere}\n")

        workspace = prepare_workspace(source, tmp_path / "out")
        assert not (workspace / ".git").exists()
        assert init_checkpoint(workspace)

    def test_the_analyzer_s_throwaway_copy_carries_no_history(
        self, source: Path, tmp_path: Path
    ) -> None:
        """It is instrumented and discarded, so the repository is dead weight."""
        _commit(source, "from an earlier stage")
        stage_copy(source, tmp_path / "staged")
        assert not (tmp_path / "staged" / ".git").exists()


def _commit(project: Path, message: str) -> None:
    for argv in (
        ["git", "init"],
        ["git", "config", "user.email", "earlier@localhost"],
        ["git", "config", "user.name", "earlier"],
        ["git", "add", "-A"],
        ["git", "commit", "-m", message],
    ):
        assert run_command(argv, cwd=project).ok, argv


class TestDiff:
    def test_an_edit_is_captured(self, source: Path, tmp_path: Path) -> None:
        workspace = prepare_workspace(source, tmp_path / "out")
        init_checkpoint(workspace)

        (workspace / "src" / "lib.rs").write_text("fn main() { todo!() }\n")
        assert "todo!()" in diff(workspace)

    def test_a_new_file_is_captured(self, source: Path, tmp_path: Path) -> None:
        """An agent may add a module; plain `git diff` would not mention it."""
        workspace = prepare_workspace(source, tmp_path / "out")
        init_checkpoint(workspace)

        (workspace / "src" / "helper.rs").write_text("pub fn from_base() {}\n")
        assert "helper.rs" in diff(workspace)

    def test_an_untouched_tree_has_no_diff(self, source: Path, tmp_path: Path) -> None:
        workspace = prepare_workspace(source, tmp_path / "out")
        init_checkpoint(workspace)
        assert diff(workspace) == ""
