from __future__ import annotations

from pathlib import Path

import pytest

from dr_agent.project import (
    WorkspaceError,
    checkpoint,
    init_checkpoint,
    prepare_workspace,
    revert,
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

    def test_rejects_a_project_without_a_manifest(self, tmp_path: Path) -> None:
        empty = tmp_path / "empty"
        empty.mkdir()
        with pytest.raises(WorkspaceError, match="Cargo.toml"):
            prepare_workspace(empty, tmp_path / "out")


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
