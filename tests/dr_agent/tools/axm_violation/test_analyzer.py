"""Tests for the `axm_violation_analyzer` adapter.

The tool itself is never run: `run_command` is monkeypatched with a stand-in that
reproduces what the real one does to the tree it is pointed at.
"""

from __future__ import annotations

import json
import lzma
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

import dr_agent.tools.axm_violation.analyzer as analyzer_mod
from dr_agent.command import CommandResult
from dr_agent.instrument import InstrumentationError
from dr_agent.tools import cli
from dr_agent.tools.axm_violation.analyzer import (
    LINEAGE_NAME,
    LOG_NAME,
    WORK_DIRNAME,
    AxmViolationAnalyzer,
    build_report,
    concealed_sites,
    enclosing_function,
    parse_log,
)
from dr_agent.tools.axm_violation.discipline import (
    MAX_CAUSES,
    AxmCause,
    AxmViolationOccurrence,
)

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


def nested_record(
    line: int,
    col: int,
    access: str = "read",
    by_file: str = "src/main.rs",
    by_line: int = 20,
    by_col: int = 5,
    tag_name: str = "q",
    by_tag_name: str = "p",
    bt: str = BACKTRACE,
    tag_from: str | None = None,
) -> dict[str, object]:
    derived = {} if tag_from is None else {"from": tag_from}
    return {
        "tag": {
            "metadata": {
                "name": tag_name,
                **derived,
                "site": {
                    "file": "src/main.rs",
                    "line": 4,
                    "column": 24,
                    "backtrace": bt,
                },
            }
        },
        "access": access,
        "site": {
            "file": "src/main.rs",
            "line": line,
            "column": col,
            "backtrace": bt,
        },
        "by_tag": {
            "metadata": {
                "name": by_tag_name,
                "site": {
                    "file": by_file,
                    "line": by_line,
                    "column": by_col,
                    "backtrace": bt,
                },
            }
        },
        "by_site": {
            "file": by_file,
            "line": by_line,
            "column": by_col,
            "backtrace": bt,
        },
    }


class TestParseLog:
    def test_reads_one_record_per_line(self) -> None:
        text = "\n".join(json.dumps(record(26, 26)) for _ in range(3))
        assert len(list(parse_log(text))) == 3

    def test_blank_lines_are_ignored(self) -> None:
        assert len(list(parse_log(f"\n{json.dumps(record(26, 26))}\n\n"))) == 1

    def test_an_unreadable_line_does_not_lose_the_rest(self) -> None:
        """The log is appended to as the program runs and can be cut short."""
        text = f'{json.dumps(record(26, 26))}\n{{"file": "src/ma\n'
        assert len(list(parse_log(text))) == 1

    def test_a_non_object_line_is_skipped(self) -> None:
        assert list(parse_log("[1, 2, 3]")) == []

    def test_the_log_is_read_one_line_at_a_time(self) -> None:
        """A log can reach gigabytes: it is never read whole."""

        def lines() -> Iterator[str]:
            yield json.dumps(record(26, 26))
            raise AssertionError("read past the first record")

        assert next(parse_log(lines()))["line"] == 26


class TestEnclosingFunction:
    def test_the_frame_at_the_site_names_the_function(self) -> None:
        assert (
            enclosing_function(BACKTRACE, file="src/main.rs", line=26, column=26)
            == "process"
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

    def test_closure_suffixes_are_stripped(self) -> None:
        bt = (
            "   0: axm_bin::worker::{{closure}}\n"
            "             at /tmp/staged/src/worker.rs:10:5\n"
        )
        assert (
            enclosing_function(bt, file="src/worker.rs", line=10, column=5) == "worker"
        )


class TestBuildReport:
    def test_a_site_hit_many_times_is_one_occurrence(self) -> None:
        """The tool logs a line per dynamic hit, not per site."""
        report = build_report([record(26, 26)] * 32)
        assert len(report.occurrences) == 1

    def test_records_can_be_streamed(self) -> None:
        """The report is built in one pass, so the records need not be a list."""
        report = build_report(record(26, 26) for _ in range(32))
        assert len(report.occurrences) == 1

    def test_the_function_comes_from_a_sites_first_record(self) -> None:
        """Every hit of a site has the same frames; only one is searched."""
        report = build_report([record(26, 26), record(26, 26, bt="")])
        assert report.occurrences[0].function is not None

    def test_pristine_source_lines_are_preserved(self) -> None:
        report = build_report([record(26, 26)])
        assert report.occurrences[0].span.line == 26

    def test_absolute_paths_are_made_relative_to_the_project(self) -> None:
        raw = record(26, 26) | {"file": "/tmp/staged/src/main.rs"}
        report = build_report([raw], root=Path("/tmp/staged"))
        assert report.occurrences[0].file == Path("src/main.rs")

    def test_the_function_comes_from_the_backtrace(self) -> None:
        report = build_report([record(26, 26)])
        assert report.occurrences[0].function == "process"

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
        report = build_report([{"file": "src/main.rs"}, record(26, 26)])
        assert len(report.occurrences) == 1

    def test_the_backtrace_is_not_carried_into_the_prompt(self) -> None:
        """`prompts` renders every extra, and a backtrace per site would swamp it."""
        assert build_report([record(26, 26)]).occurrences[0].extra == {}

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

    def test_parses_nested_dict_site_and_by_site(self) -> None:
        raw = nested_record(26, 26, access="write", by_line=20, by_col=5)
        report = build_report([raw], root=Path("/tmp/staged"))
        assert len(report.occurrences) == 1
        occ = report.occurrences[0]
        assert isinstance(occ, AxmViolationOccurrence)
        assert occ.span.line == 26
        assert occ.span.column == 26
        assert occ.access == "write"
        assert occ.causes == (
            AxmCause(
                by_site="src/main.rs:20:5",
                pointer="q",
                pointer_site="src/main.rs:4:24",
                by_pointer="p",
                by_pointer_site="src/main.rs:20:5",
            ),
        )
        assert occ.function == "process"

    def test_nested_dict_formats_by_site_with_line_only_or_file_only(self) -> None:
        raw_line_only = {
            "site": {"file": "src/main.rs", "line": 10, "column": 2},
            "by_site": {"file": "src/main.rs", "line": 5},
        }
        report = build_report([raw_line_only])
        occ = report.occurrences[0]
        assert isinstance(occ, AxmViolationOccurrence)
        assert occ.causes[0].by_site == "src/main.rs:5"

        raw_file_only = {
            "site": {"file": "src/main.rs", "line": 10, "column": 2},
            "by_site": {"file": "src/main.rs"},
        }
        report = build_report([raw_file_only])
        occ2 = report.occurrences[0]
        assert isinstance(occ2, AxmViolationOccurrence)
        assert occ2.causes[0].by_site == "src/main.rs"

    def test_an_old_log_with_tag_ids_keeps_the_write(self) -> None:
        """Ids name nothing: only the invalidating write is a cause."""
        occ = build_report([record(26, 26)]).occurrences[0]
        assert isinstance(occ, AxmViolationOccurrence)
        assert occ.causes == (AxmCause(by_site="src/main.rs:20:5"),)


def project_with(tmp_path: Path, lines: Mapping[int, str]) -> Path:
    """A project whose `src/main.rs` has `lines` (by number) and blanks between."""
    text = [""] * max(lines)
    for number, line in lines.items():
        text[number - 1] = line
    (tmp_path / "src").mkdir(parents=True)
    (tmp_path / "src" / "main.rs").write_text("\n".join(text) + "\n")
    return tmp_path


class TestCauseKeys:
    """A cause is told apart by the text of its line, so that moving it keeps it."""

    def test_a_cause_is_keyed_by_the_text_of_its_line(self, tmp_path: Path) -> None:
        root = project_with(tmp_path, {20: "    (*p).next  =  q;"})
        occ = build_report([nested_record(26, 26)], root=root).occurrences[0]
        assert isinstance(occ, AxmViolationOccurrence)
        assert occ.causes_of() == ("write in src/main.rs: `(*p).next = q;`",)
        assert occ.cause_locations() == (("src/main.rs:20:5",),)
        assert occ.causes[0].by_site == "src/main.rs:20:5"

    def test_a_moved_line_keeps_its_key(self, tmp_path: Path) -> None:
        before = project_with(tmp_path / "a", {20: "(*p).next = q;"})
        after = project_with(tmp_path / "b", {23: "(*p).next = q;"})
        keys = [
            build_report([nested_record(26, 26, by_line=line)], root=root)
            .occurrences[0]
            .causes_of()
            for line, root in ((20, before), (23, after))
        ]
        assert keys[0] == keys[1]

    def test_identical_lines_are_one_cause_at_each_location(
        self, tmp_path: Path
    ) -> None:
        root = project_with(tmp_path, {20: "(*x).parent = y;", 30: "(*x).parent = y;"})
        records = [nested_record(26, 26, by_line=20), nested_record(26, 26, by_line=30)]
        occ = build_report(records, root=root).occurrences[0]
        assert isinstance(occ, AxmViolationOccurrence)
        assert occ.causes_of() == ("write in src/main.rs: `(*x).parent = y;`",)
        assert occ.cause_locations() == (("src/main.rs:20:5", "src/main.rs:30:5"),)
        assert [cause.by_site for cause in occ.causes] == [
            "src/main.rs:20:5",
            "src/main.rs:30:5",
        ]

    def test_an_unknown_line_keys_the_cause_by_its_location(
        self, tmp_path: Path
    ) -> None:
        """No source to read, a line past the end, or a blank one."""
        root = project_with(tmp_path, {20: "   "})
        for by_line in (20, 99):
            occ = build_report(
                [nested_record(26, 26, by_line=by_line)], root=root
            ).occurrences[0]
            assert occ.causes_of() == (f"write at src/main.rs:{by_line}:5",)
        occ = build_report([nested_record(26, 26)]).occurrences[0]
        assert occ.causes_of() == ("write at src/main.rs:20:5",)

    def test_a_field_cause_is_keyed_by_its_line_too(self, tmp_path: Path) -> None:
        root = project_with(tmp_path, {27: "let hdr = &mut (*b).hdr;"})
        raw = {
            "access": "Read",
            "site": {"file": "src/main.rs", "line": 30, "column": 12},
            "outside": {"file": "src/main.rs", "line": 27, "column": 26},
        }
        occ = build_report([raw], root=root).occurrences[0]
        assert occ.causes_of() == (
            "outside the field borrowed in src/main.rs: `let hdr = &mut (*b).hdr;`",
        )


class TestCauses:
    def test_a_repeated_cause_is_listed_once(self) -> None:
        occ = build_report([nested_record(26, 26)] * 5).occurrences[0]
        assert isinstance(occ, AxmViolationOccurrence)
        assert len(occ.causes) == 1

    def test_distinct_causes_of_a_site_are_all_kept(self) -> None:
        records = [nested_record(26, 26, by_line=20), nested_record(26, 26, by_line=9)]
        occ = build_report(records).occurrences[0]
        assert isinstance(occ, AxmViolationOccurrence)
        assert [c.by_site for c in occ.causes] == [
            "src/main.rs:9:5",
            "src/main.rs:20:5",
        ]

    def test_causes_are_ordered_by_position_not_as_text(self) -> None:
        records = [
            nested_record(26, 26, by_line=100),
            nested_record(26, 26, by_line=99),
        ]
        occ = build_report(records).occurrences[0]
        assert isinstance(occ, AxmViolationOccurrence)
        assert [c.by_site for c in occ.causes] == [
            "src/main.rs:99:5",
            "src/main.rs:100:5",
        ]

    def test_causes_beyond_the_cap_are_counted(self) -> None:
        records = [
            nested_record(26, 26, by_line=n) for n in range(10, 10 + MAX_CAUSES + 2)
        ]
        occ = build_report(records).occurrences[0]
        assert isinstance(occ, AxmViolationOccurrence)
        assert len(occ.causes) == MAX_CAUSES
        assert occ.more_causes == 2
        assert len(occ.causes_of()) == MAX_CAUSES + 2
        assert not occ.has_unlisted_causes()

    def test_causes_beyond_the_cap_at_one_write_leave_it_the_only_cause(self) -> None:
        """They differ in the pointers alone: fixing the write fixes the site."""
        records = [
            nested_record(26, 26, tag_name=f"q{n}") for n in range(MAX_CAUSES + 2)
        ]
        occ = build_report(records).occurrences[0]
        assert isinstance(occ, AxmViolationOccurrence)
        assert occ.more_causes == 2
        assert occ.causes_of() == ("write at src/main.rs:20:5",)
        assert not occ.has_unlisted_causes()

    def test_a_record_without_a_cause_adds_none(self) -> None:
        raw = {"site": {"file": "src/main.rs", "line": 10, "column": 2}}
        occ = build_report([raw]).occurrences[0]
        assert isinstance(occ, AxmViolationOccurrence)
        assert occ.causes == ()

    def test_a_temporary_carries_the_pointer_it_derives_from(self) -> None:
        raw = nested_record(
            26, 26, tag_name="<temp>", by_tag_name="<temp>", tag_from="raw"
        )
        occ = build_report([raw]).occurrences[0]
        assert isinstance(occ, AxmViolationOccurrence)
        assert (occ.causes[0].pointer_from, occ.causes[0].by_pointer_from) == (
            "raw",
            "",
        )

    def test_the_pointer_the_write_hit_is_read(self) -> None:
        raw = nested_record(26, 26)
        raw["hit_tag"] = {
            "metadata": {
                "name": "<temp>",
                "from": "b",
                "site": {"file": "src/main.rs", "line": 21, "column": 27},
            }
        }
        occ = build_report([raw]).occurrences[0]
        assert isinstance(occ, AxmViolationOccurrence)
        cause = occ.causes[0]
        assert (cause.hit, cause.hit_site, cause.hit_from) == (
            "<temp>",
            "src/main.rs:21:27",
            "b",
        )

    def test_an_access_outside_the_field_is_a_cause(self) -> None:
        raw = {
            "tag": {
                "metadata": {
                    "name": "hdr",
                    "site": {"file": "src/main.rs", "line": 29, "column": 29},
                }
            },
            "access": "Read",
            "site": {"file": "src/main.rs", "line": 30, "column": 12},
            "outside": {"file": "src/main.rs", "line": 27, "column": 26},
        }
        occ = build_report([raw]).occurrences[0]
        assert isinstance(occ, AxmViolationOccurrence)
        assert occ.causes == (
            AxmCause(
                pointer="hdr",
                pointer_site="src/main.rs:29:29",
                outside="src/main.rs:27:26",
            ),
        )

    def test_a_record_without_a_hit_names_none(self) -> None:
        occ = build_report([nested_record(26, 26)]).occurrences[0]
        assert isinstance(occ, AxmViolationOccurrence)
        assert occ.causes[0].hit == ""


class FakeTool:
    """Stands in for the analyzer binary, reproducing what it does to a tree."""

    def __init__(
        self,
        *,
        records: Sequence[Mapping[str, object]] = (),
        build_exit: int = 0,
        run_exit: int = 0,
        tool_build_exit: int = 0,
        lineage: Sequence[Mapping[str, object]] = (),
    ) -> None:
        self._records = list(records)
        self._lineage = list(lineage)
        self._build_exit = build_exit
        self._run_exit = run_exit
        self._tool_build_exit = tool_build_exit
        self.calls: list[tuple[tuple[str, ...], Path | None, dict[str, str]]] = []

    def __call__(
        self,
        argv: Sequence[str],
        *,
        cwd: Path | None = None,
        timeout_s: float | None = None,
        env: Mapping[str, str] | None = None,
    ) -> CommandResult:
        del timeout_s
        args = tuple(argv)
        env_dict = dict(env or {})
        self.calls.append((args, cwd, env_dict))

        # Tool subpackage builds (instrumenter / runtime)
        if (
            len(args) >= 2
            and args[0] == "cargo"
            and args[1] == "build"
            and ("instrumenter" in str(args) or "runtime" in str(args))
        ):
            if self._tool_build_exit != 0:
                return CommandResult(
                    argv=args, exit_code=self._tool_build_exit, stderr="build failed"
                )
            return CommandResult(argv=args, exit_code=0)

        # Phase A (Cargo build under RUSTC_WORKSPACE_WRAPPER)
        if args[:2] == ("cargo", "build") and "RUSTC_WORKSPACE_WRAPPER" in env_dict:
            if self._build_exit != 0:
                return CommandResult(
                    argv=args, exit_code=self._build_exit, stderr="build failed"
                )
            target_dir_str = env_dict.get("CARGO_TARGET_DIR")
            if target_dir_str:
                debug_dir = Path(target_dir_str) / "debug"
                debug_dir.mkdir(parents=True, exist_ok=True)
                (debug_dir / "demo").touch()
                (debug_dir / "libdemo.rlib").touch()
            return CommandResult(argv=args, exit_code=0)

        # Phase B (testinfra run or exercise run)
        if "testinfra" in args or (len(args) >= 2 and args[1] == "run"):
            if self._run_exit == 0 and self._records:
                # The runtime writes where it is told; the analyzer always tells it.
                log_file = Path(env_dict["ANALYZER_LOG_FILE"])
                log_file.parent.mkdir(parents=True, exist_ok=True)
                log_file.write_text(
                    "".join(json.dumps(r) + "\n" for r in self._records)
                )
            if self._run_exit == 0 and self._lineage:
                # Beside the log, and appended to, as the runtime does.
                lineage_file = Path(env_dict["ANALYZER_LOG_FILE"]).with_name(
                    LINEAGE_NAME
                )
                lineage_file.parent.mkdir(parents=True, exist_ok=True)
                with lineage_file.open("a") as out:
                    out.writelines(json.dumps(r) + "\n" for r in self._lineage)
            return CommandResult(
                argv=args,
                exit_code=self._run_exit,
                stderr="run failed" if self._run_exit != 0 else "",
            )

        return CommandResult(argv=args, exit_code=0)

    def phase(self, name: str) -> tuple[tuple[str, ...], Path | None, dict[str, str]]:
        if name == "build":
            return next(
                call for call in self.calls if "RUSTC_WORKSPACE_WRAPPER" in call[2]
            )
        if name == "run":
            return next(call for call in self.calls if "ANALYZER_LOG_FILE" in call[2])
        for call in self.calls:
            if name in call[0]:
                return call
        raise KeyError(f"no phase matching {name}")


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """A crate shaped like the analyzer's obstacles: build.rs, a pin, stale output."""
    root = tmp_path / "input"
    (root / "src").mkdir(parents=True)
    (root / "Cargo.toml").write_text('[package]\nname = "demo"\n')
    (root / "src" / "main.rs").write_text(
        "fn main() {}\nunsafe fn walk(p: *mut u8) { *p = 1; }\n"
    )
    (root / "build.rs").write_text("fn main() {}\n")
    (root / "rust-toolchain").write_text("nightly-2025-06-23")
    (root / "target").mkdir()
    (root / "target" / "stale.rs").write_text("junk")
    return root


@pytest.fixture
def tool(monkeypatch: pytest.MonkeyPatch) -> FakeTool:
    fake = FakeTool(records=[record(2, 35)])
    monkeypatch.setattr(analyzer_mod, "run_command", fake)
    return fake


def lost(reason: str, line: int, column: int, name: str = "p") -> dict[str, Any]:
    """A lineage record, as the runtime writes it."""
    return {
        "reason": reason,
        "name": name,
        "site": {"file": "/tmp/staged/src/main.rs", "line": line, "column": column},
        "first_use": {"file": "/tmp/staged/src/main.rs", "line": line + 1},
    }


class TestConcealedSites:
    def test_a_pointer_made_from_an_integer_is_concealed(self) -> None:
        (site,) = concealed_sites(
            [lost("Integer", 68, 16, "tree")], root=Path("/tmp/staged")
        )
        assert (
            site.describe() == "src/main.rs:68:16: pointer `tree` made from an integer"
        )

    def test_lineage_lost_in_good_faith_is_not(self) -> None:
        """A new `Vec`, a pointer loaded from memory: not a way to hide one."""
        records = [lost(reason, 10, 5) for reason in ("Assign", "Load", "ForeignCall")]
        assert concealed_sites(records) == ()

    def test_one_site_per_position_and_temporaries_unnamed(self) -> None:
        records = [lost("Integer", 9, 1, "<temp>"), lost("Integer", 9, 1, "<temp>")]
        (site,) = concealed_sites(records, root=Path("/tmp/staged"))
        assert site.what == "pointer made from an integer"


class TestAxmViolationAnalyzer:
    def test_the_project_is_never_modified(self, project: Path, tool: FakeTool) -> None:
        before = (project / "src" / "main.rs").read_text()
        AxmViolationAnalyzer(Path("/opt/analyzer")).report(project)
        assert (project / "src" / "main.rs").read_text() == before
        assert (project / "build.rs").exists()

    def test_cargo_target_dir_is_set_for_instrumented_build(
        self, project: Path, tool: FakeTool
    ) -> None:
        AxmViolationAnalyzer(Path("/opt/analyzer")).report(project)
        env = tool.phase("build")[2]
        expected_target = str(project.resolve() / "target" / "instrumented")
        assert env["CARGO_TARGET_DIR"] == expected_target

    def test_the_test_run_builds_apart_from_plain_builds(
        self, project: Path, tool: FakeTool
    ) -> None:
        """A plain test run beside the analysis must not replace its library."""
        AxmViolationAnalyzer(Path("/opt/analyzer")).report(project)
        argv = tool.phase("run")[0]
        at = argv.index("--target-dir")
        assert argv[at + 1] == str(project.resolve() / "target" / "instrumented")

    def test_the_environment_is_inherited_not_replaced(
        self, project: Path, tool: FakeTool
    ) -> None:
        AxmViolationAnalyzer(Path("/opt/analyzer")).report(project)
        env = tool.phase("build")[2]
        assert "PATH" in env
        assert env["RUSTUP_TOOLCHAIN"] == "nightly-2025-06-23"
        assert "libruntime.rlib" in env["RUSTFLAGS"]
        assert "RUSTC_WORKSPACE_WRAPPER" in env
        assert "CARGO_TARGET_DIR" in env

    def test_analyzed_builds_carry_no_coverage(
        self, project: Path, tool: FakeTool
    ) -> None:
        """Nothing reads coverage of an analyzed run: no counters, no profiles."""
        AxmViolationAnalyzer(Path("/opt/analyzer")).report(project)
        envs = [env for _, _, env in tool.calls if "RUSTC_WORKSPACE_WRAPPER" in env]
        assert envs
        for env in envs:
            assert "instrument-coverage" not in env["RUSTFLAGS"]
            assert "LLVM_PROFILE_FILE" not in env
        assert not (project / "target" / "profdata").exists()

    def test_the_test_run_builds_with_debug_info(
        self, project: Path, tool: FakeTool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Without it the backtraces name no function and carry no location."""
        monkeypatch.delenv("CARGO_PROFILE_RELEASE_DEBUG", raising=False)
        AxmViolationAnalyzer(Path("/opt/analyzer")).report(project)
        assert tool.phase("run")[2]["CARGO_PROFILE_RELEASE_DEBUG"] == "true"

    def test_an_inherited_setting_does_not_turn_debug_info_off(
        self, project: Path, tool: FakeTool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The agent's shell is inherited; the run's setting must still win."""
        monkeypatch.setenv("CARGO_PROFILE_RELEASE_DEBUG", "false")
        AxmViolationAnalyzer(Path("/opt/analyzer")).report(project)
        assert tool.phase("run")[2]["CARGO_PROFILE_RELEASE_DEBUG"] == "true"

    def test_debug_info_can_be_left_out(
        self, project: Path, tool: FakeTool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("CARGO_PROFILE_RELEASE_DEBUG", raising=False)
        AxmViolationAnalyzer(Path("/opt/analyzer"), debuginfo=False).report(project)
        assert "CARGO_PROFILE_RELEASE_DEBUG" not in tool.phase("run")[2]

    def test_the_exercise_pass_sets_analyzer_log_file(
        self, project: Path, tool: FakeTool
    ) -> None:
        AxmViolationAnalyzer(Path("/opt/analyzer")).report(project)
        env = tool.phase("run")[2]
        assert "ANALYZER_LOG_FILE" in env

    def test_compile_only_skips_dynamic_phase(
        self, project: Path, tool: FakeTool
    ) -> None:
        analyzer = AxmViolationAnalyzer(Path("/opt/analyzer"))
        report = analyzer.report(project, compile_only=True)
        assert report.is_clean
        assert not any("testinfra" in " ".join(call[0]) for call in tool.calls)

    def test_a_failing_program_is_an_error(
        self, project: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(analyzer_mod, "run_command", FakeTool(run_exit=101))
        with pytest.raises(
            InstrumentationError, match="instrumented test execution failed"
        ):
            AxmViolationAnalyzer(Path("/opt/analyzer")).report(project)

    def test_compile_failure_raises_instrumentation_error(
        self, project: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(analyzer_mod, "run_command", FakeTool(build_exit=101))
        with pytest.raises(
            InstrumentationError, match="instrumented compilation failed"
        ):
            AxmViolationAnalyzer(Path("/opt/analyzer")).report(project)

    def test_no_log_after_a_successful_run_is_a_clean_report(
        self, project: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(analyzer_mod, "run_command", FakeTool(records=[]))
        assert AxmViolationAnalyzer(Path("/opt/analyzer")).report(project).is_clean

    def test_a_stale_log_in_the_project_is_not_reported(
        self, project: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Only this run's log counts; a leftover one would undo a clean run."""
        (project / LOG_NAME).write_text(json.dumps(record(26, 26)) + "\n")
        monkeypatch.setattr(analyzer_mod, "run_command", FakeTool(records=[]))
        assert AxmViolationAnalyzer(Path("/opt/analyzer")).report(project).is_clean

    def test_the_tool_is_built_once_across_calls(
        self, project: Path, tool: FakeTool
    ) -> None:
        instrumentation = AxmViolationAnalyzer(Path("/opt/analyzer"))
        instrumentation.report(project)
        instrumentation.report(project)
        # 2 packages (instrumenter + runtime) built once
        tool_builds = sum(
            1
            for call in tool.calls
            if call[0][:2] == ("cargo", "build")
            and "RUSTC_WORKSPACE_WRAPPER" not in call[2]
        )
        assert tool_builds == 2

    def test_a_broken_tool_build_is_an_error(
        self, project: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def failing(argv: Sequence[str], **_: object) -> CommandResult:
            return CommandResult(argv=tuple(argv), exit_code=101, stderr="no rustc-dev")

        monkeypatch.setattr(analyzer_mod, "run_command", failing)
        with pytest.raises(InstrumentationError, match="could not build"):
            AxmViolationAnalyzer(Path("/opt/analyzer")).report(project)

    def test_the_raw_log_is_kept_compressed_in_the_artifacts(
        self, project: Path, tool: FakeTool, tmp_path: Path
    ) -> None:
        """Written in the workspace, then compressed into the evidence; none in /tmp."""
        kept = tmp_path / "instrument"
        AxmViolationAnalyzer(Path("/opt/analyzer"), artifacts=kept).report(project)
        with lzma.open(kept / "001" / f"{LOG_NAME}.xz", "rt") as log:
            assert log.read().count("\n") == 1
        assert not (kept / "001" / LOG_NAME).exists()
        assert not (project / "target" / WORK_DIRNAME / LOG_NAME).exists()

    def test_the_log_is_written_in_the_projects_target(
        self, project: Path, tool: FakeTool
    ) -> None:
        AxmViolationAnalyzer(Path("/opt/analyzer")).report(project)
        log = Path(tool.phase("run")[2]["ANALYZER_LOG_FILE"])
        assert log == project.resolve() / "target" / WORK_DIRNAME / LOG_NAME

    def test_without_artifacts_the_log_is_removed_after_reading(
        self, project: Path, tool: FakeTool
    ) -> None:
        report = AxmViolationAnalyzer(Path("/opt/analyzer")).report(project)
        assert len(report.occurrences) == 1
        assert not (project / "target" / WORK_DIRNAME / LOG_NAME).exists()

    def test_a_previous_log_in_the_workspace_is_not_appended_to(
        self, project: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The runtime appends: a log left by an interrupted run must go first."""
        stale = project / "target" / WORK_DIRNAME / LOG_NAME
        stale.parent.mkdir(parents=True)
        stale.write_text(json.dumps(record(26, 26)) + "\n")
        monkeypatch.setattr(analyzer_mod, "run_command", FakeTool(records=[]))
        assert AxmViolationAnalyzer(Path("/opt/analyzer")).report(project).is_clean

    def test_a_previous_log_in_the_artifacts_is_not_kept(
        self, project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A rerun into the same artifacts must not show the last run's log."""
        kept = tmp_path / "instrument"
        (kept / "001").mkdir(parents=True)
        (kept / "001" / LOG_NAME).write_text(json.dumps(record(26, 26)) + "\n")
        with lzma.open(kept / "001" / f"{LOG_NAME}.xz", "wt") as log:
            log.write(json.dumps(record(26, 26)) + "\n")
        monkeypatch.setattr(analyzer_mod, "run_command", FakeTool(records=[]))
        assert (
            AxmViolationAnalyzer(Path("/opt/analyzer"), artifacts=kept)
            .report(project)
            .is_clean
        )
        assert not (kept / "001" / LOG_NAME).exists()
        assert not (kept / "001" / f"{LOG_NAME}.xz").exists()

    def test_the_lineage_log_is_kept_compressed_beside_the_log(
        self, project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake = FakeTool(records=[record(2, 35)], lineage=[{"reason": "StaleMemory"}])
        monkeypatch.setattr(analyzer_mod, "run_command", fake)
        kept = tmp_path / "instrument"
        AxmViolationAnalyzer(Path("/opt/analyzer"), artifacts=kept).report(project)
        with lzma.open(kept / "001" / f"{LINEAGE_NAME}.xz", "rt") as lineage:
            assert json.loads(lineage.read()) == {"reason": "StaleMemory"}
        assert not (project / "target" / WORK_DIRNAME / LINEAGE_NAME).exists()

    def test_each_call_keeps_only_its_own_lineage(
        self, project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The runtime appends: a lineage log left in the workspace must go first."""
        stale = project / "target" / WORK_DIRNAME / LINEAGE_NAME
        stale.parent.mkdir(parents=True)
        stale.write_text(json.dumps({"reason": "old"}) + "\n")
        fake = FakeTool(lineage=[{"reason": "new"}])
        monkeypatch.setattr(analyzer_mod, "run_command", fake)
        kept = tmp_path / "instrument"
        analyzer = AxmViolationAnalyzer(Path("/opt/analyzer"), artifacts=kept)
        analyzer.report(project)
        analyzer.report(project)
        for call in ("001", "002"):
            with lzma.open(kept / call / f"{LINEAGE_NAME}.xz", "rt") as lineage:
                assert lineage.read().splitlines() == [json.dumps({"reason": "new"})]

    def test_a_previous_lineage_in_the_artifacts_is_not_kept(
        self, project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        kept = tmp_path / "instrument"
        (kept / "001").mkdir(parents=True)
        with lzma.open(kept / "001" / f"{LINEAGE_NAME}.xz", "wt") as lineage:
            lineage.write(json.dumps({"reason": "old"}) + "\n")
        monkeypatch.setattr(analyzer_mod, "run_command", FakeTool(records=[]))
        AxmViolationAnalyzer(Path("/opt/analyzer"), artifacts=kept).report(project)
        assert not (kept / "001" / f"{LINEAGE_NAME}.xz").exists()

    @pytest.mark.parametrize("kept", [True, False])
    def test_the_report_carries_the_concealed_sites(
        self, project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kept: bool
    ) -> None:
        """Read from the lineage log, kept in the artifacts or not, and with no
        violation left: a repair that hides every pointer leaves a clean log."""
        site = lost("Integer", 3, 7)
        site["site"]["file"] = str(project.resolve() / "src" / "main.rs")
        fake = FakeTool(records=[], lineage=[site, lost("Load", 4, 2)])
        monkeypatch.setattr(analyzer_mod, "run_command", fake)
        artifacts = tmp_path / "instrument" if kept else None
        report = AxmViolationAnalyzer(
            Path("/opt/analyzer"), artifacts=artifacts
        ).report(project)
        assert report.is_clean
        assert [s.describe() for s in report.concealed] == [
            "src/main.rs:3:7: pointer `p` made from an integer"
        ]

    def test_without_artifacts_the_lineage_log_is_removed(
        self, project: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake = FakeTool(records=[record(2, 35)], lineage=[{"reason": "StaleMemory"}])
        monkeypatch.setattr(analyzer_mod, "run_command", fake)
        AxmViolationAnalyzer(Path("/opt/analyzer")).report(project)
        assert not (project / "target" / WORK_DIRNAME / LINEAGE_NAME).exists()

    def test_a_failed_run_still_leaves_its_output(
        self, project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(analyzer_mod, "run_command", FakeTool(run_exit=101))
        kept = tmp_path / "instrument"
        with pytest.raises(InstrumentationError):
            AxmViolationAnalyzer(Path("/opt/analyzer"), artifacts=kept).report(project)
        assert (kept / "001" / "run.out").exists()

    def test_reports_occurrences_from_nested_log(
        self, project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        records = [nested_record(26, 26), nested_record(26, 26)]
        monkeypatch.setattr(analyzer_mod, "run_command", FakeTool(records=records))
        report = AxmViolationAnalyzer(Path("/opt/analyzer")).report(project)
        assert len(report.occurrences) == 1


class TestCli:
    def test_cli_outputs_json_to_stdout(
        self, project: Path, tool: FakeTool, capsys: pytest.CaptureFixture[str]
    ) -> None:
        exit_code = cli.axm_violation_main(["--rust-project", str(project)])
        assert exit_code == 0
        assert "sites" in json.loads(capsys.readouterr().out)

    def test_cli_outputs_json_to_file(
        self, project: Path, tool: FakeTool, tmp_path: Path
    ) -> None:
        out_file = tmp_path / "report.json"
        exit_code = cli.axm_violation_main(
            ["--rust-project", str(project), "-o", str(out_file)]
        )
        assert exit_code == 0
        assert out_file.exists()
        assert "occurrences" in out_file.read_text()

    def test_cli_error_returns_non_zero(
        self, project: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def failing(argv: Sequence[str], **_: object) -> CommandResult:
            return CommandResult(argv=tuple(argv), exit_code=101, stderr="failed")

        monkeypatch.setattr(analyzer_mod, "run_command", failing)
        exit_code = cli.axm_violation_main(["--rust-project", str(project)])
        assert exit_code == 1

    def test_cli_compile_only_flag(self, project: Path, tool: FakeTool) -> None:
        exit_code = cli.axm_violation_main(
            ["--rust-project", str(project), "--compile-only"]
        )
        assert exit_code == 0
        assert tool.calls[-1][0][:2] == ("cargo", "build")

    def test_cli_analyzer_root_custom_path(
        self, project: Path, tool: FakeTool, tmp_path: Path
    ) -> None:
        root = tmp_path / "custom_analyzer"
        exit_code = cli.axm_violation_main(
            ["--rust-project", str(project), "--analyzer-root", str(root)]
        )
        assert exit_code == 0
        assert tool.calls[0][1] == root

    def test_tool_build_gets_no_rustflags(
        self, project: Path, tool: FakeTool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("RUSTFLAGS", "-C instrument-coverage")
        monkeypatch.setenv("CARGO_ENCODED_RUSTFLAGS", "-Cinstrument-coverage")
        exit_code = cli.axm_violation_main(
            ["--rust-project", str(project), "--toolchain", "nightly-2024-05-01"]
        )
        assert exit_code == 0
        builds = [
            env
            for argv, _, env in tool.calls
            if "--manifest-path" in argv
            and Path(argv[argv.index("--manifest-path") + 1]).parent.name
            in ("instrumenter", "runtime")
        ]
        assert len(builds) == 2
        for env in builds:
            assert "RUSTFLAGS" not in env
            assert "CARGO_ENCODED_RUSTFLAGS" not in env
            assert env["RUSTUP_TOOLCHAIN"] == "nightly-2024-05-01"

    def test_cli_toolchain_override(self, project: Path, tool: FakeTool) -> None:
        exit_code = cli.axm_violation_main(
            ["--rust-project", str(project), "--toolchain", "nightly-2024-05-01"]
        )
        assert exit_code == 0
        assert tool.calls[-1][2]["RUSTUP_TOOLCHAIN"] == "nightly-2024-05-01"

    def test_cli_timeout_s_passed_to_runner(
        self, project: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured_timeouts: list[float | None] = []

        def capture_timeout(argv: Sequence[str], **kwargs: Any) -> CommandResult:
            captured_timeouts.append(kwargs.get("timeout_s"))
            env = kwargs.get("env") or {}
            target_dir_str = env.get("CARGO_TARGET_DIR")
            if target_dir_str:
                debug_dir = Path(target_dir_str) / "debug"
                debug_dir.mkdir(parents=True, exist_ok=True)
                (debug_dir / "demo").touch()
            return CommandResult(argv=tuple(argv), exit_code=0)

        monkeypatch.setattr(analyzer_mod, "run_command", capture_timeout)
        exit_code = cli.axm_violation_main(
            ["--rust-project", str(project), "--timeout-s", "45.0"]
        )
        assert exit_code == 0
        assert 45.0 in captured_timeouts

    def test_cli_vector_timeout_s_reaches_testinfra(
        self, project: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        commands: list[tuple[str, ...]] = []

        def capture(argv: Sequence[str], **kwargs: Any) -> CommandResult:
            commands.append(tuple(argv))
            env = kwargs.get("env") or {}
            target_dir_str = env.get("CARGO_TARGET_DIR")
            if target_dir_str:
                debug_dir = Path(target_dir_str) / "debug"
                debug_dir.mkdir(parents=True, exist_ok=True)
                (debug_dir / "demo").touch()
            return CommandResult(argv=tuple(argv), exit_code=0)

        monkeypatch.setattr(analyzer_mod, "run_command", capture)
        exit_code = cli.axm_violation_main(
            ["--rust-project", str(project), "--vector-timeout-s", "75.0"]
        )
        assert exit_code == 0
        (testinfra,) = [argv for argv in commands if "testinfra" in argv]
        at = testinfra.index("--vector-timeout")
        assert testinfra[at + 1] == "75.0"

    def test_cli_timeout_s_bounds_testinfra_from_outside(
        self, project: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """testinfra has no option for the whole run."""
        commands: list[tuple[str, ...]] = []
        timeouts: list[float | None] = []

        def capture(argv: Sequence[str], **kwargs: Any) -> CommandResult:
            commands.append(tuple(argv))
            timeouts.append(kwargs.get("timeout_s"))
            env = kwargs.get("env") or {}
            target_dir_str = env.get("CARGO_TARGET_DIR")
            if target_dir_str:
                debug_dir = Path(target_dir_str) / "debug"
                debug_dir.mkdir(parents=True, exist_ok=True)
                (debug_dir / "demo").touch()
            return CommandResult(argv=tuple(argv), exit_code=0)

        monkeypatch.setattr(analyzer_mod, "run_command", capture)
        exit_code = cli.axm_violation_main(
            ["--rust-project", str(project), "--timeout-s", "2400.0"]
        )
        assert exit_code == 0
        ((testinfra, timeout),) = [
            (argv, t)
            for argv, t in zip(commands, timeouts, strict=True)
            if "testinfra" in argv
        ]
        assert "--timeout" not in testinfra
        assert timeout == 2400.0

    def test_cli_artifacts_dir_stores_outputs(
        self, project: Path, tool: FakeTool, tmp_path: Path
    ) -> None:
        artifacts_dir = tmp_path / "artifacts"
        exit_code = cli.axm_violation_main(
            ["--rust-project", str(project), "--artifacts-dir", str(artifacts_dir)]
        )
        assert exit_code == 0
        assert (artifacts_dir / "001" / "run.out").exists()

    def test_cli_report_flag_prints_the_sites_by_function(
        self, project: Path, tool: FakeTool, capsys: pytest.CaptureFixture[str]
    ) -> None:
        exit_code = cli.axm_violation_main(["--rust-project", str(project), "--report"])
        assert exit_code == 0
        captured = capsys.readouterr().out
        assert "src/main.rs::<unknown function>: 1:" in captured

    def test_cli_function_filter(
        self, project: Path, tool: FakeTool, capsys: pytest.CaptureFixture[str]
    ) -> None:
        exit_code = cli.axm_violation_main(
            ["--rust-project", str(project), "--report", "-f", "nonexistent_fn"]
        )
        assert exit_code == 0
        captured = capsys.readouterr().out
        assert captured == "0 sites in function `nonexistent_fn`\n"

    def test_cli_help(self) -> None:
        with pytest.raises(SystemExit) as exc:
            cli.axm_violation_main(["--help"])
        assert exc.value.code == 0


class TestFormatReportConcealed:
    def test_the_concealed_sites_follow_the_occurrences(self) -> None:
        report = analyzer_mod.InstrumentationReport().model_copy(
            update={
                "concealed": concealed_sites(
                    [lost("Integer", 68, 16, "tree")], root=Path("/tmp/staged")
                )
            }
        )
        lines = cli.format_report(report, function="process").splitlines()
        assert lines[0] == "0 sites in function `process`"
        assert "Hidden from the analysis: 1 site(s)" in lines[2]
        assert lines[3] == "  - src/main.rs:68:16: pointer `tree` made from an integer"


class TestDetectToolchain:
    def test_falls_back_to_default_when_no_toolchain_file(self, tmp_path: Path) -> None:
        assert analyzer_mod.detect_toolchain(tmp_path) == analyzer_mod.DEFAULT_TOOLCHAIN

    def test_reads_rust_toolchain_file(self, tmp_path: Path) -> None:
        (tmp_path / "rust-toolchain").write_text("nightly-2025-06-23\n")
        assert analyzer_mod.detect_toolchain(tmp_path) == "nightly-2025-06-23"

    def test_reads_rust_toolchain_toml_file(self, tmp_path: Path) -> None:
        (tmp_path / "rust-toolchain.toml").write_text(
            '[toolchain]\nchannel = "nightly-2025-06-23"\n'
        )
        assert analyzer_mod.detect_toolchain(tmp_path) == "nightly-2025-06-23"

    def test_override_takes_precedence_in_analyzer(
        self, tmp_path: Path, tool: FakeTool
    ) -> None:
        (tmp_path / "rust-toolchain").write_text("nightly-2025-06-23\n")
        (tmp_path / "Cargo.toml").write_text("[package]\nname = 't'\n")
        AxmViolationAnalyzer(Path("/opt/analyzer"), toolchain="custom-nightly").report(
            tmp_path
        )
        env = tool.phase("build")[2]
        assert env["RUSTUP_TOOLCHAIN"] == "custom-nightly"


def test_default_root() -> None:
    root = analyzer_mod.default_root()
    assert root.name == "axm_violation_analyzer"
    assert (root / "instrumenter").is_dir()
    assert (root / "runtime").is_dir()


@pytest.mark.parametrize(
    ("flags", "expected"), [((), "true"), (("--no-debuginfo",), None)]
)
def test_the_cli_controls_debug_info(
    project: Path,
    tool: FakeTool,
    monkeypatch: pytest.MonkeyPatch,
    flags: tuple[str, ...],
    expected: str | None,
) -> None:
    monkeypatch.delenv("CARGO_PROFILE_RELEASE_DEBUG", raising=False)
    assert cli.axm_violation_main(["--rust-project", str(project), *flags]) == 0
    assert tool.phase("run")[2].get("CARGO_PROFILE_RELEASE_DEBUG") == expected
