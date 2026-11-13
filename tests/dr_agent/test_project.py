from __future__ import annotations

from pathlib import Path

import pytest

from dr_agent.command import run_command
from dr_agent.project import (
    WorkspaceError,
    changed_files,
    checkpoint,
    clean_workdir,
    committed_since,
    deliver,
    diff,
    head,
    init_checkpoint,
    prepare_workspace,
    protected_among,
    restore,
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

    def test_circular_symlinks_are_ignored(self, source: Path, tmp_path: Path) -> None:
        """Circular symlinks (e.g. translated_rust -> .) must not cause recursion."""
        (source / "translated_rust").symlink_to(".")
        (source / "self_link").symlink_to(source)

        workspace = prepare_workspace(source, tmp_path / "out")
        assert not (workspace / "translated_rust").exists()
        assert not (workspace / "self_link").exists()

    def test_legitimate_directories_are_copied(
        self, source: Path, tmp_path: Path
    ) -> None:
        """Legitimate directories (including named translated_rust) are preserved."""
        legit_dir = source / "translated_rust"
        legit_dir.mkdir()
        (legit_dir / "data.txt").write_text("hello\n")

        workspace = prepare_workspace(source, tmp_path / "out")
        assert (workspace / "translated_rust" / "data.txt").read_text() == "hello\n"

    def test_rejects_a_non_empty_destination(
        self, source: Path, tmp_path: Path
    ) -> None:
        destination = tmp_path / "out"
        destination.mkdir()
        (destination / "stale.txt").write_text("x")
        with pytest.raises(WorkspaceError, match="not empty"):
            prepare_workspace(source, destination)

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
        assert not workspace.exists()

    def test_working_copy_is_removed_after_delivery(
        self, source: Path, tmp_path: Path
    ) -> None:
        workspace = prepare_workspace(source, tmp_path / "staging")
        deliver(workspace, tmp_path / "out")
        assert not workspace.exists()

    def test_build_output_is_left_behind(self, source: Path, tmp_path: Path) -> None:
        workspace = prepare_workspace(source, tmp_path / "staging")
        (workspace / "target").mkdir()
        (workspace / "target" / "big.bin").write_text("x" * 100)

        out = deliver(workspace, tmp_path / "out")
        assert not (out / "target").exists()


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

    def test_checkpoint_records_configured_identity(
        self, source: Path, tmp_path: Path
    ) -> None:
        workspace = prepare_workspace(source, tmp_path / "out")
        init_checkpoint(workspace)

        author = run_command(
            ["git", "log", "-1", "--format=%an <%ae>"], cwd=workspace
        ).stdout.strip()
        assert author == "Discipline Repair Agent <discipline@proctor.local>"


class TestBuildOutputExclusion:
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

    def test_compiler_leftovers_are_in_gitignore_and_never_committed(
        self, source: Path, tmp_path: Path
    ) -> None:
        workspace = prepare_workspace(source, tmp_path / "out")
        init_checkpoint(workspace)

        gitignore = (workspace / ".gitignore").read_text(encoding="utf-8")
        assert "*.d" in gitignore
        assert "*.o" in gitignore
        assert "*.tmp" in gitignore

        (workspace / "leftover.d").write_text("dep")
        (workspace / "temp.o").write_text("obj")
        (workspace / "scratch.tmp").write_text("tmp")
        checkpoint(workspace, "add leftovers")

        tracked = run_command(["git", "ls-files"], cwd=workspace).stdout
        assert "leftover.d" not in tracked
        assert "temp.o" not in tracked
        assert "scratch.tmp" not in tracked


class TestCleanWorkdir:
    def test_clean_workdir_removes_all_entries(self, tmp_path: Path) -> None:
        workdir = tmp_path / "work"
        workdir.mkdir()
        (workdir / "rust").mkdir()
        (workdir / "rust" / "lib.rs").write_text("fn f() {}")
        (workdir / "stray.txt").write_text("hello")

        clean_workdir(workdir)
        assert workdir.exists()
        assert not list(workdir.iterdir())

    def test_clean_workdir_preserves_nested_artifacts(self, tmp_path: Path) -> None:
        workdir = tmp_path / "work"
        artifacts = workdir / "artifacts"
        artifacts.mkdir(parents=True)
        (artifacts / "stage_output.json").write_text("{}")
        (workdir / "rust").mkdir()
        (workdir / "rust" / "lib.rs").write_text("fn f() {}")
        (workdir / "stray.txt").write_text("hello")

        clean_workdir(workdir, preserve=artifacts)
        assert (artifacts / "stage_output.json").exists()
        assert not (workdir / "rust").exists()
        assert not (workdir / "stray.txt").exists()

    def test_clean_workdir_handles_nonexistent_dir(self, tmp_path: Path) -> None:
        clean_workdir(tmp_path / "nonexistent")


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

    def test_a_binary_change_applies_back(self, source: Path, tmp_path: Path) -> None:
        """Without `--binary`, git writes only "Binary files differ"."""
        workspace = prepare_workspace(source, tmp_path / "out")
        init_checkpoint(workspace)
        blob = bytes(range(256))
        (workspace / "data.bin").write_bytes(blob)
        patch = tmp_path / "attempt.diff"
        patch.write_text(diff(workspace))

        revert(workspace)
        assert run_command(["git", "apply", str(patch)], cwd=workspace).ok
        assert (workspace / "data.bin").read_bytes() == blob

    def test_committed_changes_keep_binary_files(
        self, source: Path, tmp_path: Path
    ) -> None:
        workspace = prepare_workspace(source, tmp_path / "out")
        init_checkpoint(workspace)
        start = head(workspace)
        assert start is not None
        (workspace / "data.bin").write_bytes(bytes(range(256)))
        checkpoint(workspace, "repair")
        assert "GIT binary patch" in committed_since(workspace, start)


class TestProtectedFiles:
    def test_changed_files_include_created_and_deleted(
        self, source: Path, tmp_path: Path
    ) -> None:
        workspace = prepare_workspace(source, tmp_path / "out")
        init_checkpoint(workspace)

        (workspace / "src" / "lib.rs").unlink()
        (workspace / "src" / "new.rs").write_text("\n")
        assert changed_files(workspace) == ["src/lib.rs", "src/new.rs"]

    def test_a_rule_names_a_file_or_a_directory(self) -> None:
        paths = ["opencode.json", "test_vectors/1.json", "test_vectors_old.json"]
        rules = ("opencode.json", "test_vectors/")
        assert protected_among(paths, rules) == [
            "opencode.json",
            "test_vectors/1.json",
        ]

    def test_restore_undoes_edits_deletions_and_creations(
        self, source: Path, tmp_path: Path
    ) -> None:
        workspace = prepare_workspace(source, tmp_path / "out")
        (workspace / "keep.txt").write_text("original\n")
        (workspace / "gone.txt").write_text("original\n")
        init_checkpoint(workspace)

        (workspace / "keep.txt").write_text("tampered\n")
        (workspace / "gone.txt").unlink()
        (workspace / "added.txt").write_text("planted\n")
        restore(workspace, changed_files(workspace))

        assert (workspace / "keep.txt").read_text() == "original\n"
        assert (workspace / "gone.txt").read_text() == "original\n"
        assert not (workspace / "added.txt").exists()
        assert changed_files(workspace) == []
