"""Tests for repair prompt rendering."""

from __future__ import annotations

import json
from pathlib import Path

from dr_agent.models import (
    AgentRun,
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
    PREVIOUS_SITES_FILE,
    SITES_FILE,
    PreviousAttempt,
    render_previous_sites,
    render_repair_prompt,
    render_sites,
)
from dr_agent.tools.axm_violation.discipline import AxmViolationOccurrence
from dr_agent.tools.base import Span
from dr_agent.tools.ptr_offset.discipline import PtrOffsetOccurrence


def _whole(target: RepairTarget, *others: PtrOffsetOccurrence) -> InstrumentationReport:
    """The project's report: the target's sites and `others`."""
    return InstrumentationReport(occurrences=(*target.occurrences, *others))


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
        report=_whole(target),
        workspace=tmp_path,
        attempt=1,
        instructions="# Custom Tool Instructions\n",
    )
    assert "# Custom Tool Instructions" in prompt
    assert f"Workspace: `{tmp_path}`" in prompt
    assert "Function: `cp_block`" in prompt
    assert "1 site of this target, of 1 in the project" in prompt
    assert f"`{SITES_FILE}`" in prompt
    assert "line=494" not in prompt
    assert "## Verification Tools:" not in prompt
    assert "reports what remains" not in prompt
    assert json.loads(render_sites(_whole(target), target)) == {
        "observed": "at runtime, while the test suite ran, before your changes",
        "target": {
            "file": "src/lib.rs",
            "function": "cp_block",
            "sites": ["src/lib.rs:494:27"],
        },
        "count": 1,
        "sites": [
            {
                "site": "src/lib.rs:494:27",
                "function": "cp_block",
                "value": -1,
                "pointer": "dst",
            }
        ],
    }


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
        report=_whole(target),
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
        report=_whole(target),
        workspace=tmp_path,
        attempt=2,
        instructions="# Custom Tool Instructions\n",
        previous=PreviousAttempt(verdict=previous, patch="", remaining=None),
    )
    assert "# Previous attempt (#1) was rejected" in prompt
    assert "- test suite failed: 2 test(s) failed" in prompt
    assert "It changed nothing" in prompt


def test_a_workspace_under_git_says_what_its_history_holds(tmp_path: Path) -> None:
    """Earlier repairs are commits there, not what this attempt has to fix."""

    def prompt() -> str:
        return render_repair_prompt(
            _file_target("f"),
            report=_whole(_file_target("f")),
            workspace=tmp_path,
            attempt=1,
            instructions="",
        )

    assert "git history" not in prompt()
    (tmp_path / ".git").mkdir()
    assert "the repairs accepted earlier in this run" in prompt()


class TestAnAttemptThatChangedNothing:
    """What the retry is told depends on how the agent's run ended."""

    def prompt(self, tmp_path: Path, agent: AgentRun | None) -> str:
        previous = PreviousAttempt(
            verdict=REJECTED, patch="", remaining=None, agent=agent
        )
        return render_repair_prompt(
            _file_target("f"),
            report=_whole(_file_target("f")),
            workspace=tmp_path,
            attempt=2,
            instructions="",
            previous=previous,
        )

    def test_one_that_ended_by_itself_took_an_approach(self, tmp_path: Path) -> None:
        prompt = self.prompt(tmp_path, AgentRun(binary="fake", exit_code=0))
        assert "It changed nothing: take another approach." in prompt

    def test_one_cut_short_by_an_error_did_not(self, tmp_path: Path) -> None:
        prompt = self.prompt(tmp_path, AgentRun(binary="fake", exit_code=1))
        assert "It ended with an error without leaving a change" in prompt
        assert "tells nothing about its approach" in prompt
        assert "It changed nothing" not in prompt

    def test_one_out_of_time_is_told_to_change_sooner(self, tmp_path: Path) -> None:
        agent = AgentRun(binary="fake", exit_code=124, timed_out=True)
        prompt = self.prompt(tmp_path, agent)
        assert "It ran out of time without leaving a change" in prompt
        assert "make your first change sooner" in prompt

    def test_without_the_run_nothing_is_presumed(self, tmp_path: Path) -> None:
        assert "It changed nothing" in self.prompt(tmp_path, None)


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
        report=_whole(_file_target("f")),
        workspace=tmp_path,
        attempt=2,
        instructions="",
        previous=previous,
    )
    assert f"Its change is in `{PREVIOUS_DIFF_FILE}`." in prompt
    assert f"`{PREVIOUS_SITES_FILE}`" in prompt
    assert f"git apply {PREVIOUS_DIFF_FILE}" in prompt
    assert previous.files() == {
        PREVIOUS_DIFF_FILE: previous.patch,
        PREVIOUS_SITES_FILE: render_previous_sites(remaining),
    }


def test_without_a_report_after_it_only_the_change_is_given(tmp_path: Path) -> None:
    """A build failure leaves no report: the prompt does not name a missing file."""
    previous = PreviousAttempt(verdict=REJECTED, patch="diff\n", remaining=None)
    prompt = render_repair_prompt(
        _file_target("f"),
        report=_whole(_file_target("f")),
        workspace=tmp_path,
        attempt=2,
        instructions="",
        previous=previous,
    )
    assert PREVIOUS_SITES_FILE not in prompt
    assert list(previous.files()) == [PREVIOUS_DIFF_FILE]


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
        report=_whole(_file_target("cp_ptr", "cp_block", "cp_ptr")),
        workspace=tmp_path,
        attempt=1,
        instructions="",
    )
    assert "Functions: `cp_block`, `cp_ptr`" in prompt
    assert "Function: `" not in prompt


def test_a_file_target_without_names_lists_none(tmp_path: Path) -> None:
    target = _file_target(None, None)
    prompt = render_repair_prompt(
        target, report=_whole(target), workspace=tmp_path, attempt=1, instructions=""
    )
    assert "Function" not in prompt


def test_the_prompt_stays_short_however_many_occurrences_there_are(
    tmp_path: Path,
) -> None:
    target = _file_target(*["f"] * 500)
    prompt = render_repair_prompt(
        target,
        report=_whole(target),
        workspace=tmp_path,
        attempt=1,
        instructions="",
        verification_cmd=".scripts/check.sh",
    )
    assert "500 sites of this target, of 500 in the project" in prompt
    assert "`.scripts/check.sh` reports what remains" in prompt
    assert len(prompt) < 2500
    assert len(json.loads(render_sites(_whole(target), target))["sites"]) == 500


def test_the_site_list_covers_the_whole_project_and_names_the_target(
    tmp_path: Path,
) -> None:
    """The gate counts every site: the prompt and the list do too."""
    target = _file_target("f")
    elsewhere = _site("src/other.rs", 3, "g")
    prompt = render_repair_prompt(
        target,
        report=_whole(target, elsewhere),
        workspace=tmp_path,
        attempt=1,
        instructions="",
    )
    assert "1 site of this target, of 2 in the project" in prompt
    assert "accepted when it leaves fewer than 2 sites" in prompt
    assert "is then judged on the files as they are" in prompt
    # Tool-neutral: what only some tools record is explained by their instructions.
    assert "`causes`" not in prompt
    assert "`hidden`" not in prompt
    document = json.loads(render_sites(_whole(target, elsewhere), target))
    assert document["count"] == 2
    assert document["target"] == {"file": "src/lib.rs", "sites": ["src/lib.rs:10:1"]}
    assert [site["site"] for site in document["sites"]] == [
        "src/lib.rs:10:1",
        "src/other.rs:3:5",
    ]


def test_a_retry_gets_the_check_summary_of_the_rejected_attempt(
    tmp_path: Path,
) -> None:
    """The site reasons are in the summary, in the check's words; the others stay."""
    start = InstrumentationReport(
        occurrences=(_site("src/lib.rs", 3, "f"), _site("src/lib.rs", 4, "f"))
    )
    after = InstrumentationReport(occurrences=(_site("src/lib.rs", 3, "f"),))
    verdict = REJECTED.model_copy(
        update={
            "reasons": ("tests failed: 1 vector failed",),
            "tests": TestResult(outcome=TestOutcome.FAILED, failures_count=1),
        }
    )
    target = _file_target("f")
    prompt = render_repair_prompt(
        target,
        report=_whole(target),
        workspace=tmp_path,
        attempt=2,
        instructions="",
        previous=PreviousAttempt(
            verdict=verdict, patch="diff\n", remaining=after, start=start
        ),
    )
    assert "- tests failed: 1 vector failed" in prompt
    assert (
        "What the check reported after it:\n\n```\n"
        "1 site, 2 at the start of that attempt: fewer, as the gate requires.\n```"
    ) in prompt


def test_a_site_reason_is_given_once(tmp_path: Path) -> None:
    same = InstrumentationReport(occurrences=(_site("src/lib.rs", 3, "f"),))
    target = _file_target("f")
    prompt = render_repair_prompt(
        target,
        report=_whole(target),
        workspace=tmp_path,
        attempt=2,
        instructions="",
        previous=PreviousAttempt(
            verdict=REJECTED.model_copy(
                update={
                    "reasons": ("the number of sites did not drop: 1 before, 1 after",)
                }
            ),
            patch="diff\n",
            remaining=same,
            start=same,
        ),
    )
    assert "the number of sites did not drop" not in prompt
    assert (
        "1 site, 1 at the start of that attempt: the gate requires fewer than 1."
        in prompt
    )


def _axm_site(line: int, *keys: str) -> AxmViolationOccurrence:
    return AxmViolationOccurrence(
        file=Path("src/report.rs"),
        span=Span(line=line, column=9),
        cause_keys=keys,
    )


def test_a_cause_target_names_its_cause_and_what_fixing_it_removes(
    tmp_path: Path,
) -> None:
    write = "write at src/model.rs:19:5"
    sites = (_axm_site(1, write), _axm_site(2, write, "write at src/model.rs:9:5"))
    target = RepairTarget(
        file=Path("src/model.rs"), function=None, occurrences=sites, causes=(write,)
    )
    prompt = render_repair_prompt(
        target,
        report=InstrumentationReport(occurrences=sites),
        workspace=tmp_path,
        attempt=1,
        instructions="",
        guidance="## Working on a cause\n",
    )
    assert f"Cause: `{write}`\n" in prompt
    assert f"File: `{tmp_path}/src/model.rs` (where the cause is reported)" in prompt
    assert (
        "As far as the analysis shows, fixing it removes 1 of the 2 sites it is a "
        "cause of; the others have more causes." in prompt
    )
    assert "Function" not in prompt
    assert prompt.index("# Target") < prompt.index("## Working on a cause")


def test_causes_fixed_together_are_named_together(tmp_path: Path) -> None:
    a, b = "write at src/model.rs:19:5", "write at src/model.rs:9:5"
    sites = (_axm_site(1, a, b),)
    target = RepairTarget(
        file=Path("src/model.rs"), function=None, occurrences=sites, causes=(a, b)
    )
    prompt = render_repair_prompt(
        target,
        report=InstrumentationReport(occurrences=sites),
        workspace=tmp_path,
        attempt=1,
        instructions="",
    )
    assert f"Causes: `{a}`, `{b}`\n" in prompt
    assert "fixing them removes all 1 site they are causes of." in prompt
