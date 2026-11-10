"""Tests for repair prompt rendering."""

from __future__ import annotations

from pathlib import Path

from dr_agent.models import (
    BuildResult,
    GateDecision,
    GateVerdict,
    InstrumentationReport,
    RepairTarget,
    TestOutcome,
    TestResult,
)
from dr_agent.prompts import (
    PREVIOUS_DIFF_FILE,
    PREVIOUS_REMAINING_FILE,
    PreviousAttempt,
    render_occurrences,
    render_remaining,
    render_repair_prompt,
)
from dr_agent.tools.base import Span
from dr_agent.tools.ptr_offset.discipline import PtrOffsetOccurrence


def test_render_prompt_basic(tmp_path: Path) -> None:
    target = RepairTarget(
        file=Path("src/lib.rs"),
        function="cp_block",
        occurrences=(
            PtrOffsetOccurrence(
                file=Path("src/lib.rs"),
                span=Span(line=494, column=27),
                value=-1,
                function="cp_block",
                extra={"pointer": "dst"},
            ),
        ),
    )
    prompt = render_repair_prompt(
        target,
        workspace=tmp_path,
        attempt=1,
        instructions="# Custom Tool Instructions\n",
    )
    assert "# Custom Tool Instructions" in prompt
    assert f"Workspace: `{tmp_path}`" in prompt
    assert "Function: `cp_block`" in prompt
    assert "1 occurrence observed at runtime" in prompt
    assert "`.prompts/occurrences.md`" in prompt
    assert "line=494" not in prompt
    assert "## Verification Tools:" not in prompt
    assert "reports what remains" not in prompt
    assert (
        "line=494,column=27 -- offset value `-1` (pointer='dst')"
        in render_occurrences(target)
    )


def test_render_prompt_with_verification_scripts(tmp_path: Path) -> None:
    scripts_dir = tmp_path / ".scripts"
    scripts_dir.mkdir()
    (scripts_dir / "run_tests.sh").touch()

    target = RepairTarget(
        file=Path("src/lib.rs"),
        function="cp_block",
        occurrences=(
            PtrOffsetOccurrence(
                file=Path("src/lib.rs"),
                span=Span(line=494, column=27),
                value=-1,
                function="cp_block",
            ),
        ),
    )
    prompt = render_repair_prompt(
        target,
        workspace=tmp_path,
        attempt=1,
        instructions="# Custom Tool Instructions\n",
        verification_cmd=".scripts/custom_check.sh --function cp_block",
    )
    assert "## Verification Tools:" in prompt
    assert ".scripts/run_tests.sh" in prompt
    assert ".scripts/custom_check.sh --function cp_block" in prompt


def test_render_prompt_with_rejection_feedback(tmp_path: Path) -> None:
    target = RepairTarget(
        file=Path("src/lib.rs"),
        function="cp_block",
        occurrences=(
            PtrOffsetOccurrence(
                file=Path("src/lib.rs"),
                span=Span(line=494, column=27),
                value=-1,
                function="cp_block",
            ),
        ),
    )
    previous = GateVerdict(
        decision=GateDecision.REJECT,
        reasons=("test suite failed: 2 test(s) failed",),
        build=BuildResult(ok=True, exit_code=0),
        tests=TestResult(outcome=TestOutcome.FAILED, failures_count=2),
    )
    prompt = render_repair_prompt(
        target,
        workspace=tmp_path,
        attempt=2,
        instructions="# Custom Tool Instructions\n",
        previous=PreviousAttempt(verdict=previous, patch="", remaining=None),
    )
    assert "# Previous attempt (#1) was rejected" in prompt
    assert "- test suite failed: 2 test(s) failed" in prompt
    assert "It changed nothing" in prompt


def _site(file: str, line: int, function: str) -> PtrOffsetOccurrence:
    return PtrOffsetOccurrence(
        file=Path(file), span=Span(line=line, column=5), value=-1, function=function
    )


REJECTED = GateVerdict(
    decision=GateDecision.REJECT,
    reasons=("the number of sites did not drop: 2 before, 2 after",),
    build=BuildResult(ok=True, exit_code=0),
    tests=TestResult(outcome=TestOutcome.PASSED),
)


def test_a_retry_is_pointed_at_the_rejected_change(tmp_path: Path) -> None:
    remaining = InstrumentationReport(occurrences=(_site("src/lib.rs", 3, "f"),))
    previous = PreviousAttempt(
        verdict=REJECTED,
        patch="diff --git a/src/lib.rs b/src/lib.rs\n",
        remaining=remaining,
    )
    prompt = render_repair_prompt(
        _file_target("f"),
        workspace=tmp_path,
        attempt=2,
        instructions="",
        previous=previous,
    )
    assert f"Its change is in `{PREVIOUS_DIFF_FILE}`." in prompt
    assert f"`{PREVIOUS_REMAINING_FILE}`" in prompt
    assert f"git apply {PREVIOUS_DIFF_FILE}" in prompt
    assert previous.files() == {
        PREVIOUS_DIFF_FILE: previous.patch,
        PREVIOUS_REMAINING_FILE: render_remaining(remaining),
    }


def test_without_a_report_after_it_only_the_change_is_given(tmp_path: Path) -> None:
    """A build failure leaves no report: the prompt does not name a missing file."""
    previous = PreviousAttempt(verdict=REJECTED, patch="diff\n", remaining=None)
    prompt = render_repair_prompt(
        _file_target("f"),
        workspace=tmp_path,
        attempt=2,
        instructions="",
        previous=previous,
    )
    assert PREVIOUS_REMAINING_FILE not in prompt
    assert list(previous.files()) == [PREVIOUS_DIFF_FILE]


def test_remaining_sites_are_listed_by_file_in_order() -> None:
    text = render_remaining(
        InstrumentationReport(
            occurrences=(
                _site("src/b.rs", 9, "g"),
                _site("src/a.rs", 20, "f"),
                _site("src/a.rs", 4, "f"),
            )
        )
    )
    assert "3 sites, in every file" in text
    a, b = text.index("## `src/a.rs`"), text.index("## `src/b.rs`")
    assert a < text.index("line=4,") < text.index("line=20,") < b


def _file_target(*functions: str | None) -> RepairTarget:
    return RepairTarget(
        file=Path("src/lib.rs"),
        function=None,
        occurrences=tuple(
            PtrOffsetOccurrence(
                file=Path("src/lib.rs"),
                span=Span(line=10 * index, column=1),
                value=-1,
                function=function,
            )
            for index, function in enumerate(functions, start=1)
        ),
    )


def test_a_file_target_lists_the_functions_it_covers(tmp_path: Path) -> None:
    prompt = render_repair_prompt(
        _file_target("cp_ptr", "cp_block", "cp_ptr"),
        workspace=tmp_path,
        attempt=1,
        instructions="",
    )
    assert "Functions: `cp_block`, `cp_ptr`" in prompt
    assert "Function: `" not in prompt


def test_a_file_target_without_names_lists_none(tmp_path: Path) -> None:
    prompt = render_repair_prompt(
        _file_target(None, None), workspace=tmp_path, attempt=1, instructions=""
    )
    assert "Function" not in prompt


def test_the_prompt_stays_short_however_many_occurrences_there_are(
    tmp_path: Path,
) -> None:
    target = _file_target(*["f"] * 500)
    prompt = render_repair_prompt(
        target,
        workspace=tmp_path,
        attempt=1,
        instructions="",
        verification_cmd=".scripts/check.sh",
    )
    assert "500 occurrences observed at runtime" in prompt
    assert "`.scripts/check.sh` reports what remains" in prompt
    assert len(prompt) < 2000
    assert render_occurrences(target).count("\n- ") == 500
