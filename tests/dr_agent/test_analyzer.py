"""Tests for the `ptr_offset_analyzer` adapter.

The tool itself is never run: `run_command` is monkeypatched with a stand-in that
reproduces what the real one does to the tree it is pointed at.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

from dr_agent import analyzer as analyzer_mod
from dr_agent.analyzer import (
    IMPORT_LINE,
    LOG_NAME,
    PtrOffsetAnalyzer,
    build_report,
    enclosing_function,
    parse_log,
)
from dr_agent.command import CommandResult
from dr_agent.instrument import InstrumentationError

BACKTRACE = (
    "   0: <*mut u8 as runtime::RawPtrLoggerExt<u8>>::tracking_offset\n"
    "             at /opt/analyzer/runtime/src/lib.rs:55:35\n"
    "   1: neg_offset_bin::lz_copy\n"
    "             at /tmp/staged/src/main.rs:26:26\n"
    "   2: neg_offset_bin::main\n"
    "             at /tmp/staged/src/main.rs:50:25\n"
    "   3: <fn() as core::ops::function::FnOnce<()>>::call_once\n"
    "             at /rustup/core/src/ops/function.rs:250:5\n"
)


def record(
    line: int, col: int, value: int = -9, bt: str = BACKTRACE
) -> dict[str, object]:
    return {"file": "src/main.rs", "line": line, "col": col, "value": value, "bt": bt}


class TestParseLog:
    def test_reads_one_record_per_line(self) -> None:
        text = "\n".join(json.dumps(record(26, 26)) for _ in range(3))
        assert len(parse_log(text)) == 3

    def test_blank_lines_are_ignored(self) -> None:
        assert len(parse_log(f"\n{json.dumps(record(26, 26))}\n\n")) == 1

    def test_an_unreadable_line_does_not_lose_the_rest(self) -> None:
        """The log is appended to as the program runs and can be cut short."""
        text = f'{json.dumps(record(26, 26))}\n{{"file": "src/ma\n'
        assert len(parse_log(text)) == 1

    def test_a_non_object_line_is_skipped(self) -> None:
        assert parse_log("[1, 2, 3]") == []


class TestEnclosingFunction:
    def test_the_frame_at_the_site_names_the_function(self) -> None:
        assert (
            enclosing_function(BACKTRACE, file="src/main.rs", line=26, column=26)
            == "lz_copy"
        )

    def test_a_site_at_another_location_picks_its_own_frame(self) -> None:
        assert (
            enclosing_function(BACKTRACE, file="src/main.rs", line=50, column=25)
            == "main"
        )

    def test_an_unmatched_location_is_not_guessed(self) -> None:
        """A wrong attribution would merge two sites under one key."""
        assert (
            enclosing_function(BACKTRACE, file="src/main.rs", line=1, column=1) is None
        )

    def test_an_empty_backtrace_is_not_an_error(self) -> None:
        assert enclosing_function("", file="src/main.rs", line=26, column=26) is None


class TestBuildReport:
    def test_hits_are_counted_per_site(self) -> None:
        """The tool logs a line per dynamic hit, not per site."""
        report = build_report([record(26, 26)] * 32)
        assert len(report.occurrences) == 1
        assert report.occurrences[0].extra["hits"] == 32

    def test_a_site_reporting_several_values_is_still_one_site(self) -> None:
        report = build_report([record(26, 26, -9), record(26, 26, -4)])
        assert len(report.occurrences) == 1

    def test_lines_are_mapped_back_onto_the_pristine_source(self) -> None:
        """The rewriter prepends an import, so every reported line is one too high."""
        report = build_report([record(26, 26)], shifted=["src/main.rs"])
        assert report.occurrences[0].span.line == 25

    def test_an_uninstrumented_file_keeps_its_lines(self) -> None:
        report = build_report([record(26, 26)], shifted=["src/other.rs"])
        assert report.occurrences[0].span.line == 26

    def test_absolute_paths_are_made_relative_to_the_project(self) -> None:
        raw = record(26, 26) | {"file": "/tmp/staged/src/main.rs"}
        report = build_report([raw], root=Path("/tmp/staged"))
        assert report.occurrences[0].file == Path("src/main.rs")

    def test_the_function_comes_from_the_backtrace(self) -> None:
        report = build_report([record(26, 26)])
        assert report.occurrences[0].function == "lz_copy"

    def test_sites_are_ordered_positionally(self) -> None:
        """The tool does not order its output; prompts must be reproducible."""
        report = build_report([record(50, 25), record(26, 26), record(30, 13)])
        assert [o.span.line for o in report.occurrences] == [26, 30, 50]

    def test_sites_sharing_a_function_and_column_get_distinct_ordinals(self) -> None:
        bt = BACKTRACE.replace(":26:26", ":30:26")
        report = build_report([record(26, 26), record(30, 26, bt=bt)])
        assert [o.ordinal for o in report.occurrences] == [0, 1]
        assert len({o.key() for o in report.occurrences}) == 2

    def test_a_record_without_a_location_is_skipped(self) -> None:
        report = build_report([{"file": "src/main.rs", "value": -9}, record(26, 26)])
        assert len(report.occurrences) == 1

    def test_the_backtrace_is_not_carried_into_the_prompt(self) -> None:
        """`prompts` renders every extra, and a backtrace per site would swamp it."""
        assert set(build_report([record(26, 26)]).occurrences[0].extra) == {"hits"}


class FakeTool:
    """Stands in for the analyzer binary, reproducing what it does to a tree.

    `cargo check` rewrites the staged sources; `cargo run` writes the log into the
    directory it was invoked from.
    """

    def __init__(
        self,
        *,
        records: Sequence[Mapping[str, object]] = (),
        check_exit: int = 0,
        run_exit: int = 0,
        rewrite: bool = True,
    ) -> None:
        self._records = list(records)
        self._check_exit = check_exit
        self._run_exit = run_exit
        self._rewrite = rewrite
        self.calls: list[tuple[tuple[str, ...], Path | None, dict[str, str]]] = []

    def __call__(
        self,
        argv: Sequence[str],
        *,
        cwd: Path | None = None,
        timeout_s: float | None = None,
        env: Mapping[str, str] | None = None,
    ) -> CommandResult:
        args = tuple(argv)
        self.calls.append((args, cwd, dict(env or {})))
        phase = args[1]

        if phase == "check":
            if self._rewrite:
                self._instrument(Path(args[-1]).parent)
            return CommandResult(argv=args, exit_code=self._check_exit)

        if phase == "run":
            if self._run_exit == 0 and self._records:
                assert cwd is not None
                (cwd / LOG_NAME).write_text(
                    "".join(json.dumps(r) + "\n" for r in self._records)
                )
            return CommandResult(argv=args, exit_code=self._run_exit)

        return CommandResult(argv=args, exit_code=0)

    @staticmethod
    def _instrument(project: Path) -> None:
        for source in project.rglob("*.rs"):
            text = source.read_text()
            if ".offset(" in text:
                source.write_text(
                    f"{IMPORT_LINE}\n{text.replace('.offset(', '.tracking_offset(')}"
                )

    def phase(self, name: str) -> tuple[tuple[str, ...], Path | None, dict[str, str]]:
        return next(call for call in self.calls if call[0][1] == name)


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """A crate shaped like the analyzer's obstacles: build.rs, a pin, stale output."""
    root = tmp_path / "input"
    (root / "src").mkdir(parents=True)
    (root / "Cargo.toml").write_text('[package]\nname = "demo"\n')
    (root / "src" / "main.rs").write_text(
        "fn main() {}\nunsafe fn walk(p: *const u8) { p.offset(-1); }\n"
    )
    (root / "build.rs").write_text("fn main() {}\n")
    (root / "rust-toolchain").write_text("nightly-2025-06-23")
    (root / "target").mkdir()
    (root / "target" / "stale.rs").write_text("junk")
    return root


@pytest.fixture
def tool(monkeypatch: pytest.MonkeyPatch) -> FakeTool:
    fake = FakeTool(records=[record(3, 35)])
    monkeypatch.setattr(analyzer_mod, "run_command", fake)
    return fake


class TestAnalyzer:
    def test_the_project_is_never_modified(self, project: Path, tool: FakeTool) -> None:
        """The tool rewrites what it instruments, so it must not see the workspace."""
        before = (project / "src" / "main.rs").read_text()
        PtrOffsetAnalyzer(Path("/opt/analyzer")).report(project)
        assert (project / "src" / "main.rs").read_text() == before
        assert (project / "build.rs").exists()

    def test_obstacles_are_dropped_from_the_copy(
        self, project: Path, tool: FakeTool
    ) -> None:
        PtrOffsetAnalyzer(Path("/opt/analyzer")).report(project)
        staged = Path(tool.phase("check")[0][-1]).parent
        assert not (staged / "build.rs").exists()
        assert not (staged / "rust-toolchain").exists()
        assert not (staged / "target").exists()

    def test_the_reported_site_is_mapped_back_to_the_pristine_source(
        self, project: Path, tool: FakeTool
    ) -> None:
        report = PtrOffsetAnalyzer(Path("/opt/analyzer")).report(project)
        assert len(report.occurrences) == 1
        assert report.occurrences[0].span.line == 2

    def test_the_environment_is_inherited_not_replaced(
        self, project: Path, tool: FakeTool
    ) -> None:
        """`run_command` replaces the environment wholesale when given one."""
        PtrOffsetAnalyzer(Path("/opt/analyzer")).report(project)
        env = tool.phase("check")[2]
        assert "PATH" in env
        assert env["RUSTUP_TOOLCHAIN"] == "nightly"
        assert "libruntime.rlib" in env["RUSTFLAGS"]

    def test_only_the_rewrite_pass_installs_the_wrapper(
        self, project: Path, tool: FakeTool
    ) -> None:
        PtrOffsetAnalyzer(Path("/opt/analyzer")).report(project)
        assert "RUSTC_WORKSPACE_WRAPPER" in tool.phase("check")[2]
        assert "RUSTC_WORKSPACE_WRAPPER" not in tool.phase("run")[2]

    def test_both_phases_run_outside_the_project(
        self, project: Path, tool: FakeTool
    ) -> None:
        """The log lands in the cwd, and is appended to rather than replaced."""
        PtrOffsetAnalyzer(Path("/opt/analyzer")).report(project)
        for phase in ("check", "run"):
            cwd = tool.phase(phase)[1]
            assert cwd is not None
            assert not cwd.is_relative_to(project)

    def test_a_failing_rewrite_pass_is_tolerated(
        self, project: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The plugin halts before codegen, which cargo reports as a failure."""
        fake = FakeTool(records=[record(3, 35)], check_exit=101)
        monkeypatch.setattr(analyzer_mod, "run_command", fake)
        report = PtrOffsetAnalyzer(Path("/opt/analyzer")).report(project)
        assert len(report.occurrences) == 1

    def test_a_failing_program_is_an_error(
        self, project: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Without a run there is no evidence, and no evidence is not a clean report."""
        monkeypatch.setattr(analyzer_mod, "run_command", FakeTool(run_exit=101))
        with pytest.raises(InstrumentationError, match="instrumented program failed"):
            PtrOffsetAnalyzer(Path("/opt/analyzer")).report(project)

    def test_no_log_after_a_successful_run_is_a_clean_report(
        self, project: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A repaired project executes no negative offset and writes nothing."""
        monkeypatch.setattr(analyzer_mod, "run_command", FakeTool(records=[]))
        assert PtrOffsetAnalyzer(Path("/opt/analyzer")).report(project).is_clean

    def test_the_tool_is_built_once_across_calls(
        self, project: Path, tool: FakeTool
    ) -> None:
        instrumentation = PtrOffsetAnalyzer(Path("/opt/analyzer"))
        instrumentation.report(project)
        instrumentation.report(project)
        assert sum(1 for call in tool.calls if call[0][1] == "build") == 2

    def test_a_broken_tool_build_is_an_error(
        self, project: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def failing(argv: Sequence[str], **_: object) -> CommandResult:
            return CommandResult(argv=tuple(argv), exit_code=101, stderr="no rustc-dev")

        monkeypatch.setattr(analyzer_mod, "run_command", failing)
        with pytest.raises(InstrumentationError, match="instrumenter"):
            PtrOffsetAnalyzer(Path("/opt/analyzer")).report(project)

    def test_the_raw_log_is_copied_out_before_the_tree_is_discarded(
        self, project: Path, tool: FakeTool, tmp_path: Path
    ) -> None:
        kept = tmp_path / "instrument"
        PtrOffsetAnalyzer(Path("/opt/analyzer"), artifacts=kept).report(project)
        assert (kept / "001" / LOG_NAME).read_text().count("\n") == 1
        assert (kept / "001" / "rewritten.txt").read_text() == "src/main.rs"

    def test_a_failed_run_still_leaves_its_output(
        self, project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The failing pass is the one worth reading, so it must be written first."""
        monkeypatch.setattr(
            analyzer_mod, "run_command", FakeTool(run_exit=101, rewrite=False)
        )
        kept = tmp_path / "instrument"
        with pytest.raises(InstrumentationError):
            PtrOffsetAnalyzer(Path("/opt/analyzer"), artifacts=kept).report(project)
        assert (kept / "001" / "run.out").exists()

    def test_a_kept_workspace_survives_the_run(
        self, project: Path, tool: FakeTool, tmp_path: Path
    ) -> None:
        work_root = tmp_path / "work"
        PtrOffsetAnalyzer(Path("/opt/analyzer"), work_root=work_root).report(project)
        assert (work_root / "instrument-001" / "project" / "Cargo.toml").exists()
