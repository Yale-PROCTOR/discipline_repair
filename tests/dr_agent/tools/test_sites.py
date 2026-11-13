"""Tests for the site document every view of the sites shares."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from dr_agent.models import ConcealedSite, InstrumentationReport, RepairTarget
from dr_agent.tools.axm_violation.discipline import AxmCause, AxmViolationOccurrence
from dr_agent.tools.base import Span
from dr_agent.tools.ptr_offset.discipline import PtrOffsetOccurrence
from dr_agent.tools.sites import Snapshot, compare, render, site_document, summary


def _site(file: str, line: int, function: str) -> PtrOffsetOccurrence:
    return PtrOffsetOccurrence(
        file=Path(file), span=Span(line=line, column=5), value=-1, function=function
    )


def _document(*occurrences: Any, **fields: Any) -> dict[str, Any]:
    report = InstrumentationReport(occurrences=occurrences, **fields)
    return site_document(report, observed="now")


def test_sites_are_listed_by_file_in_order() -> None:
    document = _document(
        _site("src/b.rs", 9, "g"), _site("src/a.rs", 20, "f"), _site("src/a.rs", 4, "f")
    )
    assert document["count"] == 3
    assert [site["site"] for site in document["sites"]] == [
        "src/a.rs:4:5",
        "src/a.rs:20:5",
        "src/b.rs:9:5",
    ]
    assert "causes" not in document
    assert "hidden" not in document
    assert "target" not in document


def test_hidden_sites_are_listed_with_what_is_hidden() -> None:
    hidden = ConcealedSite(
        file=Path("src/a.rs"),
        line=7,
        column=13,
        what="pointer `p` made from an integer",
    )
    document = _document(concealed=(hidden,))
    assert document["count"] == 0
    assert document["hidden"] == [
        {"site": "src/a.rs:7:13", "what": "pointer `p` made from an integer"}
    ]


def _axm(line: int, *causes: AxmCause, more: int = 0) -> AxmViolationOccurrence:
    return AxmViolationOccurrence(
        file=Path("src/report.rs"),
        span=Span(line=line, column=9),
        function="total",
        causes=causes,
        more_causes=more,
    )


WRITE_19 = AxmCause(by_site="src/model.rs:19:5", pointer="item")
WRITE_95 = AxmCause(by_site="src/model.rs:95:9", hit_site="src/model.rs:91:9")
OUTSIDE_46 = AxmCause(outside="src/model.rs:46:23")


def test_the_cause_index_puts_the_cause_with_most_sole_sites_first() -> None:
    """A site goes away once every cause of it is fixed: `only_cause_of` counts
    those one fix removes, and a site with unlisted causes is never one of them."""
    document = _document(
        _axm(8, WRITE_95, WRITE_95),  # one distinct cause
        _axm(19, WRITE_19),
        _axm(20, WRITE_19, more=1),
        _axm(31, WRITE_19, OUTSIDE_46),
        _axm(42, OUTSIDE_46),
        _axm(53, OUTSIDE_46),
    )
    assert document["causes"] == [
        {
            "cause": "outside the field borrowed at src/model.rs:46:23",
            "only_cause_of": 2,
            "sites": ["src/report.rs:31:9", "src/report.rs:42:9", "src/report.rs:53:9"],
        },
        {
            "cause": "write at src/model.rs:19:5",
            "only_cause_of": 1,
            "sites": ["src/report.rs:19:9", "src/report.rs:20:9", "src/report.rs:31:9"],
        },
        {
            "cause": "write at src/model.rs:95:9",
            "only_cause_of": 1,
            "sites": ["src/report.rs:8:9"],
        },
    ]


def test_a_cause_target_names_its_causes() -> None:
    """The target says which entries of `causes` it is, before its file and sites."""
    site = _axm(19, WRITE_19)
    report = InstrumentationReport(occurrences=(site,))
    target = RepairTarget(
        file=Path("src/model.rs"),
        function=None,
        occurrences=(site,),
        causes=("write at src/model.rs:19:5",),
    )
    document = site_document(report, observed="now", target=target)
    assert document["target"] == {
        "causes": ["write at src/model.rs:19:5"],
        "file": "src/model.rs",
        "sites": ["src/report.rs:19:9"],
    }
    assert list(document["target"])[0] == "causes"


def test_causes_listed_by_location_count_beyond_the_listed_ones() -> None:
    """A site whose unlisted causes are at the same write still has one cause;
    one with a cause the analyzer did not locate is not counted."""
    complete = _axm(20, WRITE_19, more=5).model_copy(
        update={"cause_keys": ("write at src/model.rs:19:5",)}
    )
    unlocated = _axm(21, WRITE_19).model_copy(
        update={"cause_keys": ("write at src/model.rs:19:5", "")}
    )
    document = _document(complete, unlocated)
    assert document["causes"] == [
        {
            "cause": "write at src/model.rs:19:5",
            "only_cause_of": 1,
            "sites": ["src/report.rs:20:9", "src/report.rs:21:9"],
        }
    ]
    assert "cause_keys" not in document["sites"][0]


def test_an_axm_site_keeps_only_what_the_analyzer_recorded() -> None:
    record = _axm(20, WRITE_19, more=2).record()
    assert record == {
        "site": "src/report.rs:20:9",
        "function": "total",
        "access": "read",
        "causes": [{"by_site": "src/model.rs:19:5", "pointer": "item"}],
        "more_causes": 2,
    }
    assert "more_causes" not in _axm(20, WRITE_19).record()


# Comparing two views ------------------------------------------------------------------

HIDDEN_7 = ConcealedSite(
    file=Path("src/a.rs"), line=7, column=13, what="pointer `p` made from an integer"
)


def test_a_document_compares_as_the_report_it_was_rendered_from() -> None:
    """The check compares the start document with a report: both must agree."""
    report = InstrumentationReport(
        occurrences=(_axm(19, WRITE_19), _axm(42, OUTSIDE_46)), concealed=(HIDDEN_7,)
    )
    document = json.loads(render(site_document(report, observed="now")))
    assert Snapshot.of_document(document) == Snapshot.of(report)


def _keyed(
    line: int, at: str, text: str = "(*x).parent = y;"
) -> AxmViolationOccurrence:
    """A site whose cause is keyed by the text of its line, now at `at`."""
    return _axm(line, AxmCause(by_site=at)).model_copy(
        update={
            "cause_keys": (f"write in src/model.rs: `{text}`",),
            "cause_sites": ((at,),),
        }
    )


def test_a_cause_keyed_by_its_line_is_named_and_identified_in_the_index() -> None:
    document = _document(_keyed(19, "src/model.rs:30:5"))
    assert document["causes"] == [
        {
            "cause": "write at src/model.rs:30:5: `(*x).parent = y;`",
            "id": "write in src/model.rs: `(*x).parent = y;`",
            "only_cause_of": 1,
            "sites": ["src/report.rs:19:9"],
        }
    ]


def test_a_moved_cause_is_neither_gone_nor_new() -> None:
    """Lines added above the write move it; the check compares a document."""
    start = json.loads(
        render(
            site_document(
                InstrumentationReport(
                    occurrences=(
                        _keyed(19, "src/model.rs:30:5"),
                        _keyed(20, "src/model.rs:8:5", "a = b;"),
                    )
                ),
                observed="now",
            )
        )
    )
    now = Snapshot.of(
        InstrumentationReport(occurrences=(_keyed(19, "src/model.rs:33:5"),))
    )
    progress = compare(Snapshot.of_document(start), now)
    assert progress.causes_gone == ("write in src/model.rs: `a = b;`",)
    assert progress.causes_new == ()
    lines = summary(now, progress, since="the start").splitlines()
    assert (
        "  write at src/model.rs:8:5: `a = b;`: only cause of 1 of its 1 site" in lines
    )
    assert lines[-1] == (
        "  write at src/model.rs:33:5: `(*x).parent = y;`: "
        "only cause of 1 of its 1 site"
    )


def test_the_comparison_gives_the_gate_its_reasons() -> None:
    before = Snapshot.of(InstrumentationReport(occurrences=(_axm(19, WRITE_19),)))
    after = Snapshot.of(
        InstrumentationReport(occurrences=(_axm(19, WRITE_95),), concealed=(HIDDEN_7,))
    )
    progress = compare(before, after)
    assert progress.reasons() == [
        "the number of sites did not drop: 1 before, 1 after",
        (
            "1 site(s) now hidden from the analysis, which cannot check what is "
            "reached through them: src/a.rs:7:13: pointer `p` made from an integer"
        ),
    ]
    assert progress.causes_gone == ("write at src/model.rs:19:5",)
    assert progress.causes_new == ("write at src/model.rs:95:9",)


def test_the_summary_says_what_the_gate_would_say() -> None:
    before = Snapshot.of(InstrumentationReport(occurrences=(_axm(19, WRITE_19),)))
    after = Snapshot.of(
        InstrumentationReport(occurrences=(_axm(19, WRITE_95),), concealed=(HIDDEN_7,))
    )
    assert summary(after, compare(before, after), since="the start").splitlines() == [
        "1 site, 1 at the start: the gate requires fewer than 1.",
        "Causes gone:",
        "  write at src/model.rs:19:5: only cause of 1 of its 1 site",
        "New causes:",
        "  write at src/model.rs:95:9: only cause of 1 of its 1 site",
        "Causes now, the only cause of the most sites first:",
        "  write at src/model.rs:95:9: only cause of 1 of its 1 site",
        (
            "Newly hidden from the analysis, which the gate rejects: "
            "src/a.rs:7:13: pointer `p` made from an integer"
        ),
    ]


def test_a_summary_names_a_few_causes_and_counts_the_rest() -> None:
    writes = [AxmCause(by_site=f"src/model.rs:{n}:5") for n in range(1, 9)]
    now = Snapshot.of(
        InstrumentationReport(
            occurrences=tuple(_axm(n, w) for n, w in enumerate(writes))
        )
    )
    lines = summary(now).splitlines()
    assert lines[0] == "8 sites."
    assert len([line for line in lines if line.startswith("  write")]) == 5
    assert lines[-1] == "  and 3 more in `causes`"


def test_without_causes_a_summary_has_no_cause_lines() -> None:
    now = Snapshot.of(InstrumentationReport(occurrences=(_site("src/a.rs", 4, "f"),)))
    progress = compare(now, Snapshot.of(InstrumentationReport()))
    assert summary(Snapshot.of(InstrumentationReport()), progress).splitlines() == [
        "0 sites, 1 at the start: fewer, as the gate requires.",
    ]
