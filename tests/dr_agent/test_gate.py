"""The gate is the component's correctness guarantee, so it gets the closest tests.

Every case here is synthetic: no container, no agent, no cargo.
"""

from __future__ import annotations

from dr_agent.gate import evaluate
from dr_agent.models import (
    BuildResult,
    InstrumentationReport,
    TestOutcome,
    TestResult,
)
from dr_agent.tools.base import Occurrence

OK_BUILD = BuildResult(ok=True, exit_code=0)
BROKEN_BUILD = BuildResult(ok=False, exit_code=101, output="error[E0308]")
PASSING = TestResult(outcome=TestOutcome.PASSED)
FAILING = TestResult(outcome=TestOutcome.FAILED, detail="vector 2 mismatch")
UNVERIFIED = TestResult(outcome=TestOutcome.UNVERIFIED)


def report(*spans: int) -> InstrumentationReport:
    return InstrumentationReport(
        occurrences=tuple(
            Occurrence.model_validate(
                {"file": "src/lib.rs", "span": span, "value": -558}
            )
            for span in spans
        )
    )


class TestAcceptance:
    def test_shrinking_report_with_passing_tests_is_accepted(self) -> None:
        verdict = evaluate(
            before=report(81, 141),
            after=report(141),
            build=OK_BUILD,
            tests=PASSING,
        )
        assert verdict.accepted
        assert len(verdict.resolved) == 1
        assert verdict.introduced == ()

    def test_full_repair_is_accepted(self) -> None:
        verdict = evaluate(
            before=report(81), after=report(), build=OK_BUILD, tests=PASSING
        )
        assert verdict.accepted


class TestRejection:
    def test_failed_build_is_rejected(self) -> None:
        verdict = evaluate(
            before=report(81), after=None, build=BROKEN_BUILD, tests=UNVERIFIED
        )
        assert not verdict.accepted
        assert any("build failed" in reason for reason in verdict.reasons)

    def test_failing_tests_are_rejected(self) -> None:
        verdict = evaluate(
            before=report(81, 141), after=report(141), build=OK_BUILD, tests=FAILING
        )
        assert not verdict.accepted
        assert any("tests failed" in reason for reason in verdict.reasons)

    def test_no_progress_is_rejected(self) -> None:
        verdict = evaluate(
            before=report(81), after=report(81), build=OK_BUILD, tests=PASSING
        )
        assert not verdict.accepted
        assert "no occurrences resolved" in verdict.reasons

    def test_new_occurrence_is_rejected_even_though_the_set_shrank(self) -> None:
        """Net progress is not enough: a repair must not create new sites.

        Two resolved and one introduced still leaves the code with a negative
        offset the baseline never had.
        """
        verdict = evaluate(
            before=report(81, 141, 494),
            after=report(494, 999),
            build=OK_BUILD,
            tests=PASSING,
        )
        assert not verdict.accepted
        assert verdict.introduced == ("src/lib.rs@start=999",)
        assert len(verdict.resolved) == 2

    def test_missing_post_report_is_rejected(self) -> None:
        """An attempt we could not verify is not an accepted attempt."""
        verdict = evaluate(before=report(81), after=None, build=OK_BUILD, tests=PASSING)
        assert not verdict.accepted
        assert "no post-repair instrumentation report" in verdict.reasons


class TestLineDrift:
    def test_sites_moved_by_a_repair_are_not_introduced(self) -> None:
        """Repairing one site shifts the lines of every later site in the file.

        Those sites are untouched.  Were they read as new occurrences, every file
        with more than one site would reject on its first attempt.
        """

        def site(line: int, column: int, function: str) -> Occurrence:
            return Occurrence.model_validate(
                {
                    "file": "src/lib.rs",
                    "span": {"line": line, "column": column},
                    "value": -258,
                    "function": function,
                }
            )

        verdict = evaluate(
            before=InstrumentationReport(
                occurrences=(
                    site(142, 9, "cp_ptr"),
                    site(494, 20, "cp_inflate"),
                    site(506, 31, "cp_inflate"),
                )
            ),
            # cp_ptr is repaired; the repair is three lines longer than the original.
            after=InstrumentationReport(
                occurrences=(site(497, 20, "cp_inflate"), site(509, 31, "cp_inflate"))
            ),
            build=OK_BUILD,
            tests=PASSING,
        )
        assert verdict.introduced == ()
        assert verdict.resolved == ("src/lib.rs@fn=cp_ptr,column=9",)
        assert verdict.accepted


class TestUnverifiedTests:
    def test_absent_oracle_is_recorded_not_treated_as_a_pass(self) -> None:
        verdict = evaluate(
            before=report(81), after=report(), build=OK_BUILD, tests=UNVERIFIED
        )
        assert verdict.accepted
        assert any("unverified" in note for note in verdict.warnings)
        assert verdict.tests.outcome is TestOutcome.UNVERIFIED

    def test_caller_warnings_are_carried_through(self) -> None:
        """Diff-scope findings warn rather than reject, per the current policy."""
        verdict = evaluate(
            before=report(81),
            after=report(),
            build=OK_BUILD,
            tests=PASSING,
            warnings=["diff touched src/other.rs"],
        )
        assert verdict.accepted
        assert "diff touched src/other.rs" in verdict.warnings
