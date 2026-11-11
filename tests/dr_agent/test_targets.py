from __future__ import annotations

from pathlib import Path

from dr_agent.models import InstrumentationReport, RepairTarget
from dr_agent.targets import build_targets, group_occurrences, select_target
from dr_agent.tools.base import Occurrence


def occurrence(
    file: str = "src/lib.rs",
    span: object = 1,
    value: int = -1,
    function: str | None = None,
) -> Occurrence:
    payload: dict[str, object] = {"file": file, "span": span, "value": value}
    if function is not None:
        payload["function"] = function
    return Occurrence.model_validate(payload)


class TestGrouping:
    def test_sites_in_one_function_form_a_single_target(self) -> None:
        """The dequantize_granule case: interacting sites must be repaired together."""
        targets = group_occurrences(
            [
                occurrence(span=81, value=576, function="dequantize_granule"),
                occurrence(span=82, value=-558, function="dequantize_granule"),
            ]
        )
        assert len(targets) == 1
        assert len(targets[0].occurrences) == 2
        assert targets[0].label == "src/lib.rs::dequantize_granule"

    def test_different_functions_are_separate_targets(self) -> None:
        targets = group_occurrences(
            [
                occurrence(span=141, function="cp_ptr"),
                occurrence(span=494, function="cp_inflate"),
            ]
        )
        assert {target.function for target in targets} == {"cp_ptr", "cp_inflate"}

    def test_different_files_are_separate_targets(self) -> None:
        targets = group_occurrences(
            [occurrence(file="src/lib.rs"), occurrence(file="src/other.rs")]
        )
        assert len(targets) == 2

    def test_grouping_degrades_to_file_level_without_function_names(self) -> None:
        """Source analysis does not exist yet, so absent function names are normal."""
        targets = group_occurrences([occurrence(span=81), occurrence(span=141)])
        assert len(targets) == 1
        assert targets[0].function is None
        assert targets[0].label == "src/lib.rs::<file>"

    def test_named_and_unnamed_occurrences_do_not_merge(self) -> None:
        targets = group_occurrences(
            [occurrence(span=81, function="foo"), occurrence(span=141)]
        )
        assert len(targets) == 2


class TestFileScope:
    def test_a_file_is_one_target_whatever_its_functions(self) -> None:
        targets = group_occurrences(
            [
                occurrence(span=141, function="cp_ptr"),
                occurrence(span=494, function="cp_inflate"),
                occurrence(span=600),
            ],
            scope="file",
        )
        assert len(targets) == 1
        assert targets[0].function is None
        assert targets[0].label == "src/lib.rs::<file>"
        assert len(targets[0].occurrences) == 3

    def test_files_stay_apart(self) -> None:
        targets = group_occurrences(
            [
                occurrence(file="src/lib.rs", function="f"),
                occurrence(file="src/other.rs", function="f"),
            ],
            scope="file",
        )
        assert [target.label for target in targets] == [
            "src/lib.rs::<file>",
            "src/other.rs::<file>",
        ]

    def test_build_targets_passes_the_scope_on(self) -> None:
        report = InstrumentationReport(
            occurrences=(occurrence(function="a"), occurrence(function="b"))
        )
        assert len(build_targets(report, scope="file")) == 1
        assert len(build_targets(report, scope="function")) == 2


class TestDeterminism:
    def test_target_order_does_not_depend_on_report_order(self) -> None:
        """An unstable tool ordering would make prompts and tests irreproducible."""
        entries = [
            occurrence(file="src/z.rs", function="z"),
            occurrence(file="src/a.rs", function="a"),
            occurrence(file="src/m.rs", function="m"),
        ]
        forward = [target.label for target in group_occurrences(entries)]
        backward = [target.label for target in group_occurrences(reversed(entries))]
        assert forward == backward

    def test_occurrences_within_a_target_are_positionally_ordered(self) -> None:
        targets = group_occurrences(
            [
                occurrence(span={"line": 82, "column": 1}, function="f"),
                occurrence(span={"line": 81, "column": 5}, function="f"),
            ]
        )
        assert [o.span.line for o in targets[0].occurrences] == [81, 82]


class TestSelection:
    def test_build_targets_reads_a_report(self) -> None:
        report = InstrumentationReport(occurrences=(occurrence(function="f"),))
        assert len(build_targets(report)) == 1

    def test_abandoned_targets_are_skipped(self) -> None:
        """An abandoned target must not consume the remaining budget."""
        targets = group_occurrences(
            [occurrence(function="a"), occurrence(function="b")]
        )
        chosen = select_target(targets, exclude={"src/lib.rs::a"})
        assert chosen is not None
        assert chosen.function == "b"

    def test_none_when_everything_is_abandoned(self) -> None:
        targets = group_occurrences([occurrence(function="a")])
        assert select_target(targets, exclude={"src/lib.rs::a"}) is None

    def test_none_for_an_empty_report(self) -> None:
        assert select_target(build_targets(InstrumentationReport())) is None


class TestToolTargets:
    """A tool's own targets come first; the sites they leave out are grouped."""

    def test_own_targets_first_and_the_rest_by_file_for_another_scope(self) -> None:
        a, b, c = (occurrence(span=n, function=f"f{n}") for n in (1, 2, 3))
        report = InstrumentationReport(occurrences=(a, b, c))
        own = RepairTarget(
            file=Path("src/lib.rs"), function=None, occurrences=(a,), causes=("x",)
        )
        targets = build_targets(report, scope="cause", own=(own,))
        assert targets[0] is own
        assert [t.label for t in targets[1:]] == ["src/lib.rs::<file>"]
        assert targets[1].occurrences == (b, c)

    def test_without_own_targets_the_cause_scope_groups_by_file(self) -> None:
        report = InstrumentationReport(occurrences=(occurrence(function="f"),))
        (target,) = build_targets(report, scope="cause")
        assert target.label == "src/lib.rs::<file>"
