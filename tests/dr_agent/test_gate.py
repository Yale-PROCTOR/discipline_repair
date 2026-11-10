"""The gate is the component's correctness guarantee, so it gets the closest tests.

Every case here is synthetic: no container, no agent, no cargo.
"""

from __future__ import annotations

from dr_agent.gate import evaluate
from dr_agent.models import (
    BuildResult,
    ConcealedSite,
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

    def test_net_progress_with_a_new_site_is_accepted_with_a_warning(self) -> None:
        """Fewer sites is progress even when one is new: it stays in the report and
        becomes the next attempt's target, instead of the whole repair being thrown
        away."""
        verdict = evaluate(
            before=report(81, 141, 494),
            after=report(494, 999),
            build=OK_BUILD,
            tests=PASSING,
        )
        assert verdict.accepted
        assert verdict.introduced == ("src/lib.rs@start=999",)
        assert len(verdict.resolved) == 2
        assert verdict.warnings == (
            (
                "1 site(s) not in the report before (new, or moved by the repair): "
                "src/lib.rs@start=999"
            ),
        )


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
        assert verdict.reasons == (
            "the number of sites did not drop: 1 before, 1 after",
        )

    def test_trading_sites_one_for_one_is_rejected(self) -> None:
        """Resolving one site and introducing another is not progress."""
        verdict = evaluate(
            before=report(81, 141),
            after=report(141, 999),
            build=OK_BUILD,
            tests=PASSING,
        )
        assert not verdict.accepted
        assert "the number of sites did not drop: 2 before, 2 after" in verdict.reasons

    def test_more_sites_than_before_is_rejected(self) -> None:
        """Resolving some sites does not excuse leaving more than there were."""
        verdict = evaluate(
            before=report(81, 141),
            after=report(141, 997, 998, 999),
            build=OK_BUILD,
            tests=PASSING,
        )
        assert not verdict.accepted
        assert len(verdict.resolved) == 1
        assert "the number of sites did not drop: 2 before, 4 after" in verdict.reasons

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


def hidden(*positions: tuple[str, int, int]) -> tuple[ConcealedSite, ...]:
    return tuple(
        ConcealedSite(
            file=file, line=line, column=column, what="pointer made from an integer"
        )
        for file, line, column in positions
    )


class TestConcealment:
    """A repair must not pass by hiding pointers from the analysis."""

    def test_a_new_concealed_site_is_rejected(self) -> None:
        verdict = evaluate(
            before=report(81),
            after=report().model_copy(
                update={"concealed": hidden(("src/lib.rs", 68, 16))}
            ),
            build=OK_BUILD,
            tests=PASSING,
        )
        assert not verdict.accepted
        assert verdict.concealed == ("src/lib.rs:68:16: pointer made from an integer",)
        assert any("hidden from the analysis" in r for r in verdict.reasons)

    def test_sites_the_baseline_had_are_not_held_against_the_repair(self) -> None:
        """Moved by the repair, too: lines shift, the count per file does not."""
        before = report(81).model_copy(
            update={"concealed": hidden(("src/lib.rs", 10, 5), ("src/a.rs", 3, 1))}
        )
        after = report().model_copy(
            update={"concealed": hidden(("src/lib.rs", 14, 5), ("src/a.rs", 3, 1))}
        )
        verdict = evaluate(before=before, after=after, build=OK_BUILD, tests=PASSING)
        assert verdict.accepted
        assert verdict.concealed == ()

    def test_only_the_sites_at_new_positions_of_a_grown_file_are_named(self) -> None:
        before = report(81).model_copy(
            update={"concealed": hidden(("src/lib.rs", 10, 5))}
        )
        after = report().model_copy(
            update={"concealed": hidden(("src/lib.rs", 10, 5), ("src/lib.rs", 20, 9))}
        )
        verdict = evaluate(before=before, after=after, build=OK_BUILD, tests=PASSING)
        assert verdict.concealed == ("src/lib.rs:20:9: pointer made from an integer",)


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
