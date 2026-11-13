from __future__ import annotations

import json
from pathlib import Path

import pytest

from dr_agent.instrument import (
    InstrumentationError,
    ReplayInstrumentation,
    calls_kept,
    keep_log,
    load_report,
    open_log,
    parse_report,
)
from dr_agent.models import InstrumentationReport
from dr_agent.tools.axm_violation.discipline import AxmCause, AxmViolationOccurrence
from dr_agent.tools.base import Occurrence, Span
from dr_agent.tools.ptr_offset.discipline import PtrOffsetOccurrence

ENTRY = {"file": "src/lib.rs", "span": 81, "value": -558}


class TestParsing:
    """The tool is undelivered, so parsing is forgiving on purpose."""

    def test_bare_list(self) -> None:
        assert len(parse_report([ENTRY]).occurrences) == 1

    def test_object_with_occurrences(self) -> None:
        report = parse_report({"occurrences": [ENTRY], "tool_version": "0.1"})
        assert len(report.occurrences) == 1
        assert report.raw is not None
        assert report.raw["tool_version"] == "0.1"

    def test_renamed_container_key_still_parses(self) -> None:
        """A rename upstream should not take us out entirely."""
        assert len(parse_report({"findings": [ENTRY]}).occurrences) == 1

    def test_a_written_report_replays_its_concealed_sites(self) -> None:
        site = {"file": "src/lib.rs", "line": 3, "column": 7, "what": "pointer"}
        written = InstrumentationReport.model_validate(
            {"occurrences": [], "concealed": [site]}
        )
        replayed = parse_report(json.loads(written.model_dump_json()))
        assert replayed.concealed == written.concealed

    def test_empty_report(self) -> None:
        assert parse_report({"occurrences": []}).is_clean

    def test_object_without_any_list_is_an_error(self) -> None:
        with pytest.raises(InstrumentationError, match="no occurrence list"):
            parse_report({"tool_version": "0.1"})

    def test_unsupported_payload_is_an_error(self) -> None:
        with pytest.raises(InstrumentationError, match="unsupported"):
            parse_report("not a report")

    def test_a_replayed_axm_site_keeps_its_causes(self) -> None:
        """A replayed run indexes and summarises causes as a live one does."""
        site = AxmViolationOccurrence(
            file=Path("src/a.rs"),
            span=Span(line=3, column=9),
            causes=(AxmCause(by_site="src/a.rs:1:5"),),
            cause_keys=("write at src/a.rs:1:5",),
        )
        written = InstrumentationReport(occurrences=(site,)).model_dump_json()
        (replayed,) = parse_report(
            json.loads(written), AxmViolationOccurrence
        ).occurrences
        assert replayed == site
        assert replayed.causes_of() == ("write at src/a.rs:1:5",)

    def test_an_entry_the_tool_rejects_is_kept_plain(self) -> None:
        """ptr-offset requires a value; a report without one still loads."""
        entry = {"file": "src/lib.rs", "span": 81}
        (site,) = parse_report([entry], PtrOffsetOccurrence).occurrences
        assert type(site) is Occurrence

    def test_load_from_file(self, tmp_path: Path) -> None:
        path = tmp_path / "report.json"
        path.write_text(json.dumps({"occurrences": [ENTRY]}))
        assert len(load_report(path).occurrences) == 1


class TestReplay:
    def test_advances_through_the_sequence(self, tmp_path: Path) -> None:
        first = InstrumentationReport(occurrences=(Occurrence.model_validate(ENTRY),))
        replay = ReplayInstrumentation([first, InstrumentationReport()])
        assert not replay.report(tmp_path).is_clean
        assert replay.report(tmp_path).is_clean

    def test_last_report_is_sticky(self, tmp_path: Path) -> None:
        """A single report models 'nothing changed': a failed repair looks like this."""
        only = InstrumentationReport(occurrences=(Occurrence.model_validate(ENTRY),))
        replay = ReplayInstrumentation([only])
        for _ in range(3):
            assert not replay.report(tmp_path).is_clean
        assert replay.calls == 3

    def test_rejects_an_empty_script(self) -> None:
        with pytest.raises(ValueError, match="at least one report"):
            ReplayInstrumentation([])

    def test_from_files(self, tmp_path: Path) -> None:
        path = tmp_path / "a.json"
        path.write_text(json.dumps([ENTRY]))
        replay = ReplayInstrumentation.from_files([path])
        assert len(replay.report(tmp_path).occurrences) == 1


class TestKeptLogs:
    """Analyzer logs repeat whole lines and can reach gigabytes: kept compressed."""

    LINES = "".join(f'{{"file": "src/main.rs", "line": {n % 3}}}\n' for n in range(500))

    def test_keeping_is_lossless(self, tmp_path: Path) -> None:
        log = tmp_path / "work" / "LOG.jsonl"
        log.parent.mkdir()
        log.write_text(self.LINES)
        (tmp_path / "kept").mkdir()
        kept = keep_log(log, tmp_path / "kept")
        assert kept == tmp_path / "kept" / "LOG.jsonl.xz"
        with open_log(kept) as lines:
            assert lines.read() == self.LINES

    def test_the_log_is_moved_not_copied(self, tmp_path: Path) -> None:
        log = tmp_path / "LOG.jsonl"
        log.write_text(self.LINES)
        (tmp_path / "kept").mkdir()
        kept = keep_log(log, tmp_path / "kept")
        assert not log.exists()
        assert kept.stat().st_size < len(self.LINES)
        assert [p.name for p in kept.parent.iterdir()] == [kept.name]

    def test_a_log_as_written_reads_the_same(self, tmp_path: Path) -> None:
        log = tmp_path / "LOG.jsonl"
        log.write_text(self.LINES)
        with open_log(log) as lines:
            assert next(lines) == '{"file": "src/main.rs", "line": 0}\n'


def test_an_analyzer_numbers_its_calls_after_those_kept(tmp_path: Path) -> None:
    """A resumed run keeps the stopped run's logs beside its own."""
    assert calls_kept(None) == 0
    assert calls_kept(tmp_path / "absent") == 0
    for name in ("001", "002", "007", "notes"):
        (tmp_path / name).mkdir()
    assert calls_kept(tmp_path) == 7
