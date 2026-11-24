"""Tests for the analyzer commands' shared command line."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from dr_agent.models import ConcealedSite, InstrumentationReport
from dr_agent.tools import cli
from dr_agent.tools.axm_violation.discipline import AxmCause, AxmViolationOccurrence
from dr_agent.tools.base import Span
from dr_agent.tools.ptr_offset.discipline import PtrOffsetOccurrence
from dr_agent.tools.sites import render, site_document

WRITE = AxmCause(by_site="src/a.rs:3:5")
OTHER = AxmCause(by_site="src/a.rs:9:5")


def _axm(line: int, *causes: AxmCause, function: str = "f") -> AxmViolationOccurrence:
    return AxmViolationOccurrence(
        file=Path("src/a.rs"),
        span=Span(line=line, column=9),
        function=function,
        causes=causes,
    )


def _run(report: InstrumentationReport, *argv: str) -> int:
    class Fake:
        def __init__(self, **_: Any) -> None:
            pass

        def report(
            self,
            project: Path,
            *,
            compile_only: bool = False,
            evidence: Path | None = None,
        ) -> InstrumentationReport:
            del project, compile_only, evidence
            return report

    return cli.run(
        ["--rust-project", "/project", *argv],
        name="axm-violation-analyzer",
        description="",
        analyzer=Fake,
        default_toolchain="nightly",
    )


def test_by_default_the_site_document_goes_to_stdout(
    capsys: pytest.CaptureFixture[str],
) -> None:
    report = InstrumentationReport(occurrences=(_axm(10, WRITE),))
    assert _run(report) == 0
    document = json.loads(capsys.readouterr().out)
    assert document == site_document(report, observed="by the check")


def test_the_check_prints_a_summary_and_writes_the_rest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    start = InstrumentationReport(
        occurrences=(_axm(10, WRITE), _axm(11, WRITE), _axm(12, OTHER))
    )
    since = tmp_path / "sites.json"
    since.write_text(render(site_document(start, observed="at the start")))
    now = InstrumentationReport(occurrences=(_axm(12, OTHER),))
    sites, log = tmp_path / "check.json", tmp_path / "check.log"

    argv = ["--since", str(since), "--sites", str(sites), "--log-file", str(log)]
    assert _run(now, *argv) == 0

    out, err = capsys.readouterr()
    assert out.splitlines() == [
        "1 site, 3 at the start of this attempt: fewer, as the gate requires.",
        "Causes gone:",
        "  write at src/a.rs:3:5: only cause of 2 of its 2 sites",
        "New causes: none.",
        "Causes now, the only cause of the most sites first:",
        "  write at src/a.rs:9:5: only cause of 1 of its 1 site",
        f"The whole list: {sites}",
    ]
    assert err == ""
    assert json.loads(sites.read_text())["count"] == 1
    assert log.exists()


def test_without_a_start_list_the_summary_says_so(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "sites.json"
    assert _run(InstrumentationReport(), "--since", str(missing)) == 0
    assert capsys.readouterr().out.splitlines() == [
        "0 sites.",
        f"(Not compared: cannot read {missing}.)",
    ]


def test_the_raw_report_still_goes_to_output(tmp_path: Path) -> None:
    """dr-agent records and replays this form; evaluate.py reads it."""
    report = InstrumentationReport(occurrences=(_axm(10, WRITE),))
    out = tmp_path / "report.json"
    assert _run(report, "-o", str(out)) == 0
    assert InstrumentationReport.model_validate_json(out.read_text()).occurrences


def test_a_failed_run_names_its_log(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    class Failing:
        def __init__(self, **_: Any) -> None:
            pass

        def report(
            self,
            project: Path,
            *,
            compile_only: bool = False,
            evidence: Path | None = None,
        ) -> Any:
            raise RuntimeError("cargo build failed")

    log = tmp_path / "check.log"
    argv = ["--rust-project", "/project", "--log-file", str(log)]
    code = cli.run(
        argv, name="x", description="", analyzer=Failing, default_toolchain="n"
    )
    assert code == 1
    assert capsys.readouterr().err == f"Error: cargo build failed (log: {log})\n"


class TestReport:
    def test_sites_by_function_each_as_described(self) -> None:
        report = InstrumentationReport(
            occurrences=(_axm(10, WRITE), _axm(20, WRITE, function="g"))
        )
        lines = cli.format_report(report).splitlines()
        assert lines[0] == "2 sites in 2 function(s)"
        assert "src/a.rs::f: 1:" in lines
        assert "  - src/a.rs:10:9: invalid read" in lines
        assert "      caused by the write at src/a.rs:3:5" in lines

    def test_filtered_to_a_function(self) -> None:
        report = InstrumentationReport(
            occurrences=(_axm(10, WRITE), _axm(20, WRITE, function="g"))
        )
        text = cli.format_report(report, function="g")
        assert text.splitlines()[0] == "1 site in function `g`"
        assert "src/a.rs:10:9" not in text

    def test_a_ptr_offset_site_names_value_and_method(self) -> None:
        site = PtrOffsetOccurrence(
            file=Path("src/a.rs"),
            span=Span(line=26, column=26),
            value=-1,
            method="sub",
            function="lz_copy",
        )
        text = cli.format_report(InstrumentationReport(occurrences=(site,)))
        assert text.endswith("  - src/a.rs:26:26: offset value `-1` via `sub`")

    def test_hidden_sites_follow(self) -> None:
        hidden = ConcealedSite(
            file=Path("src/a.rs"), line=7, column=13, what="pointer `p` from an int"
        )
        text = cli.format_report(InstrumentationReport(concealed=(hidden,)))
        assert text.splitlines()[0] == "0 sites in 0 function(s)"
        assert text.endswith("  - src/a.rs:7:13: pointer `p` from an int")
