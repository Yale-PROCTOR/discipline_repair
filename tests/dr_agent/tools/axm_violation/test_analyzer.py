"""Tests for the `axm_violation_analyzer` adapter.

The tool itself is never run: `run_command` is monkeypatched with a stand-in that
reproduces what the real one does to the tree it is pointed at.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

import dr_agent.tools.axm_violation.analyzer as analyzer_mod
from dr_agent.command import CommandResult
from dr_agent.instrument import InstrumentationError
from dr_agent.tools.axm_violation.analyzer import (
    AxmViolationAnalyzer,
    build_report,
    enclosing_function,
    format_report,
    parse_log,
)
from dr_agent.tools.axm_violation.discipline import AxmViolationOccurrence

BACKTRACE = (
    "   0: runtime::engine::Engine::read\n"
    "             at /opt/analyzer/runtime/src/lib.rs:55:35\n"
    "   1: axm_bin::process\n"
    "             at /tmp/staged/src/main.rs:26:26\n"
    "   2: axm_bin::main\n"
    "             at /tmp/staged/src/main.rs:50:25\n"
    "   3: <fn() as core::ops::function::FnOnce<()>>::call_once\n"
    "             at /rustup/core/src/ops/function.rs:250:5\n"
)


def record(
    line: int,
    col: int,
    access: str = "read",
    by_site: str = "src/main.rs:20:5",
    tag_id: int = 2,
    by_tag: int = 1,
    bt: str = BACKTRACE,
) -> dict[str, object]:
    return {
        "file": "src/main.rs",
        "line": line,
        "col": col,
        "access": access,
        "by_site": by_site,
        "tag_id": tag_id,
        "by_tag": by_tag,
        "bt": bt,
    }


class TestParseLog:
    def test_reads_one_record_per_line(self) -> None:
        text = "\n".join(json.dumps(record(26, 26)) for _ in range(3))
        assert len(parse_log(text)) == 3

    def test_blank_lines_are_ignored(self) -> None:
        assert len(parse_log(f"\n{json.dumps(record(26, 26))}\n\n")) == 1

    def test_an_unreadable_line_does_not_lose_the_rest(self) -> None:
        text = f'{json.dumps(record(26, 26))}\n{{"file": "src/ma\n'
        assert len(parse_log(text)) == 1

    def test_a_non_object_line_is_skipped(self) -> None:
        assert parse_log("[1, 2, 3]") == []


class TestEnclosingFunction:
    def test_recovers_symbol_reporting_the_site(self) -> None:
        assert (
            enclosing_function(BACKTRACE, file="src/main.rs", line=26, column=26)
            == "process"
        )

    def test_returns_none_when_no_frame_matches(self) -> None:
        assert (
            enclosing_function(BACKTRACE, file="src/main.rs", line=99, column=1) is None
        )

    def test_closure_suffixes_are_stripped(self) -> None:
        bt = (
            "   0: axm_bin::worker::{{closure}}\n"
            "             at /tmp/staged/src/worker.rs:10:5\n"
        )
        assert (
            enclosing_function(bt, file="src/worker.rs", line=10, column=5) == "worker"
        )


class TestBuildReport:
    def test_aggregates_multiple_hits_on_same_site(self) -> None:
        records = [record(26, 26), record(26, 26), record(30, 10)]
        report = build_report(records)
        assert len(report.occurrences) == 2

        first = report.occurrences[0]
        assert isinstance(first, AxmViolationOccurrence)
        assert first.span.line == 26
        assert first.extra["hits"] == 2
        assert first.access == "read"
        assert first.by_site == "src/main.rs:20:5"

        second = report.occurrences[1]
        assert second.span.line == 30
        assert second.extra["hits"] == 1

    def test_parses_combined_site_field(self) -> None:
        records = [
            {
                "site": "src/main.rs:45:12",
                "access": "write",
                "by_site": "src/main.rs:40:8",
                "tag_id": 3,
                "by_tag": 2,
            }
        ]
        report = build_report(records)
        assert len(report.occurrences) == 1
        occ = report.occurrences[0]
        assert isinstance(occ, AxmViolationOccurrence)
        assert occ.span.line == 45
        assert occ.span.column == 12
        assert occ.access == "write"

    def test_skips_invalid_record_without_crashing(self) -> None:
        records = [{"foo": "bar"}, record(26, 26)]
        report = build_report(records)
        assert len(report.occurrences) == 1

    def test_formats_report_output(self) -> None:
        records = [record(26, 26)]
        report = build_report(records)
        formatted = format_report(report)
        assert "AXM Violation Report: 1 occurrence(s)" in formatted
        assert "access: read" in formatted
        assert "by: src/main.rs:20:5" in formatted

    def test_formats_empty_report(self) -> None:
        report = build_report([])
        assert "All AXM violations resolved!" in format_report(report)
        assert "resolved! (0 occurrences)" in format_report(report, function="foo")


class FakeHarness:
    """Simulates rustc/cargo/testinfra execution for analyzer tests."""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self.commands: list[list[str]] = []
        self.envs: list[Mapping[str, str] | None] = []
        self.compile_ok = True
        self.test_ok = True
        self.records_to_log: list[dict[str, object]] = []

    def __call__(
        self,
        argv: Sequence[str],
        *,
        cwd: Path,
        env: Mapping[str, str] | None = None,
        timeout_s: float | None = None,
    ) -> CommandResult:
        del cwd, timeout_s
        self.commands.append(list(argv))
        self.envs.append(env)

        # 1. Building the instrumenter / runtime tools
        if (
            len(argv) >= 2
            and argv[0] == "cargo"
            and argv[1] == "build"
            and ("instrumenter" in str(argv) or "runtime" in str(argv))
        ):
            return CommandResult(argv=tuple(argv), exit_code=0, stdout="", stderr="")

        # 2. Phase A: compile target project
        if len(argv) >= 2 and argv[0] == "cargo" and argv[1] == "build":
            if not self.compile_ok:
                return CommandResult(
                    argv=tuple(argv),
                    exit_code=101,
                    stdout="",
                    stderr="cargo build error",
                )
            return CommandResult(
                argv=tuple(argv), exit_code=0, stdout="Compiling...", stderr=""
            )

        # 3. Phase B: test execution
        if any("testinfra" in arg for arg in argv):
            if not self.test_ok:
                return CommandResult(
                    argv=tuple(argv), exit_code=1, stdout="", stderr="tests failed"
                )
            if env and "ANALYZER_LOG_FILE" in env:
                log_file = Path(env["ANALYZER_LOG_FILE"])
                log_file.parent.mkdir(parents=True, exist_ok=True)
                lines = [json.dumps(r) for r in self.records_to_log]
                log_file.write_text("\n".join(lines), encoding="utf-8")
            return CommandResult(
                argv=tuple(argv), exit_code=0, stdout="All tests passed", stderr=""
            )

        return CommandResult(argv=tuple(argv), exit_code=0, stdout="", stderr="")


class TestAxmViolationAnalyzer:
    def test_compile_only_skips_dynamic_phase(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        harness = FakeHarness(tmp_path)
        monkeypatch.setattr(analyzer_mod, "run_command", harness)

        project = tmp_path / "project"
        project.mkdir()
        (project / "Cargo.toml").write_text("[package]\nname = 'test'")

        analyzer = AxmViolationAnalyzer(root=tmp_path / "analyzer")
        report = analyzer.report(project, compile_only=True)

        assert report.is_clean
        # Only cargo build calls, no testinfra
        assert not any("testinfra" in " ".join(cmd) for cmd in harness.commands)

    def test_reports_occurrences_from_log(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        harness = FakeHarness(tmp_path)
        harness.records_to_log = [record(26, 26), record(26, 26)]
        monkeypatch.setattr(analyzer_mod, "run_command", harness)

        project = tmp_path / "project"
        project.mkdir()
        (project / "Cargo.toml").write_text("[package]\nname = 'test'")

        analyzer = AxmViolationAnalyzer(root=tmp_path / "analyzer")
        report = analyzer.report(project)

        assert len(report.occurrences) == 1
        assert report.occurrences[0].extra["hits"] == 2

    def test_compile_failure_raises_instrumentation_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        harness = FakeHarness(tmp_path)
        harness.compile_ok = False
        monkeypatch.setattr(analyzer_mod, "run_command", harness)

        project = tmp_path / "project"
        project.mkdir()
        (project / "Cargo.toml").write_text("[package]\nname = 'test'")

        analyzer = AxmViolationAnalyzer(root=tmp_path / "analyzer")
        with pytest.raises(
            InstrumentationError, match="instrumented compilation failed"
        ):
            analyzer.report(project)

    def test_sets_target_dir_isolation_in_env(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        harness = FakeHarness(tmp_path)
        monkeypatch.setattr(analyzer_mod, "run_command", harness)

        project = tmp_path / "project"
        project.mkdir()
        (project / "Cargo.toml").write_text("[package]\nname = 'test'")

        analyzer = AxmViolationAnalyzer(root=tmp_path / "analyzer")
        analyzer.report(project, compile_only=True)

        # Check cargo build environment
        compile_env = harness.envs[2]
        assert compile_env is not None
        assert "target/instrumented" in compile_env["CARGO_TARGET_DIR"]
        assert "instrumenter" in compile_env["RUSTC_WORKSPACE_WRAPPER"]


class TestMain:
    def test_help_invocation(self) -> None:
        with pytest.raises(SystemExit) as exc:
            analyzer_mod.main(["--help"])
        assert exc.value.code == 0

    def test_cli_compile_only_execution(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        harness = FakeHarness(tmp_path)
        monkeypatch.setattr(analyzer_mod, "run_command", harness)

        project = tmp_path / "project"
        project.mkdir()
        (project / "Cargo.toml").write_text("[package]\nname = 'test'")

        output_json = tmp_path / "report.json"
        exit_code = analyzer_mod.main(
            [
                "--rust-project",
                str(project),
                "--compile-only",
                "--output",
                str(output_json),
            ]
        )
        assert exit_code == 0
        assert output_json.exists()
        loaded = json.loads(output_json.read_text())
        assert loaded["occurrences"] == []
