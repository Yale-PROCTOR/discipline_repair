from __future__ import annotations

from pathlib import Path

from dr_agent.instrument import parse_report
from dr_agent.models import (
    AgentMetrics,
    InstrumentationReport,
    RepairTarget,
    TestOutcome,
    TestResult,
)
from dr_agent.tools.axm_violation.discipline import AxmCause, AxmViolationOccurrence
from dr_agent.tools.base import Occurrence, Span


class TestReport:
    def test_empty_report_is_clean(self) -> None:
        assert InstrumentationReport().is_clean

    def test_keys_deduplicate_repeated_sites(self) -> None:
        """A site hit many times is one site."""
        entry = {"file": "src/lib.rs", "span": 81}
        report = InstrumentationReport(
            occurrences=(
                Occurrence.model_validate(entry),
                Occurrence.model_validate(entry),
            )
        )
        assert len(report.keys()) == 1
        assert not report.is_clean


def _axm() -> AxmViolationOccurrence:
    return AxmViolationOccurrence(
        file=Path("src/lib.rs"),
        span=Span(line=3, column=16),
        function="update_overlap",
        access="read",
        causes=(AxmCause(by_site="src/lib.rs:2:5", pointer="q"),),
    )


class TestToolFieldsSurviveTheArtifacts:
    """before/after/report.json are written from these models and replayed from."""

    def test_a_report_keeps_the_tool_fields(self) -> None:
        dumped = InstrumentationReport(occurrences=(_axm(),)).model_dump(mode="json")
        occurrence = dumped["occurrences"][0]
        assert occurrence["access"] == "read"
        assert occurrence["causes"][0]["by_site"] == "src/lib.rs:2:5"
        assert occurrence["causes"][0]["pointer"] == "q"

    def test_a_target_keeps_the_tool_fields(self) -> None:
        target = RepairTarget(
            file=Path("src/lib.rs"), function=None, occurrences=(_axm(),)
        )
        assert target.model_dump(mode="json")["occurrences"][0]["access"] == "read"

    def test_a_replay_carries_them_on_and_keeps_the_identity(self) -> None:
        report = InstrumentationReport(occurrences=(_axm(),))
        replayed = parse_report(report.model_dump(mode="json"))
        assert replayed.occurrences[0].extra["causes"][0]["by_site"] == "src/lib.rs:2:5"
        assert replayed.keys() == report.keys()


class TestTestResult:
    def test_unverified_does_not_block_but_is_not_a_pass(self) -> None:
        result = TestResult(outcome=TestOutcome.UNVERIFIED)
        assert not result.blocks_acceptance
        assert result.outcome is not TestOutcome.PASSED

    def test_failure_blocks(self) -> None:
        assert TestResult(outcome=TestOutcome.FAILED).blocks_acceptance


class TestAgentMetrics:
    def test_default_telemetry_fields(self) -> None:
        metrics = AgentMetrics(
            total_tokens=100,
            input_tokens=80,
            output_tokens=20,
            cached_read_tokens=40,
            reasoning_tokens=10,
            agent_steps_count=2,
        )
        assert metrics.total_tokens == 100
        assert metrics.cached_read_tokens == 40
        assert metrics.reasoning_tokens == 10
        assert metrics.agent_steps_count == 2
        assert metrics.peak_context_tokens == 0
        assert metrics.compaction_invoked is False
        assert metrics.files_modified == []


class TestRunResultMetrics:
    def test_cumulative_metrics_aggregates_telemetry(self) -> None:
        from dr_agent.models import AgentRun, IterationRecord, RepairTarget, RunResult

        target = RepairTarget(file=Path("src/lib.rs"), function="foo", occurrences=())
        agent1 = AgentRun(
            binary="test",
            exit_code=0,
            metrics=AgentMetrics(
                total_tokens=100,
                input_tokens=80,
                output_tokens=20,
                cached_read_tokens=30,
                reasoning_tokens=5,
                agent_steps_count=2,
            ),
        )
        agent2 = AgentRun(
            binary="test",
            exit_code=0,
            metrics=AgentMetrics(
                total_tokens=150,
                input_tokens=120,
                output_tokens=30,
                cached_read_tokens=50,
                reasoning_tokens=15,
                agent_steps_count=3,
            ),
        )
        it1 = IterationRecord(
            index=1, tool="ptr-offset", position=1, target=target, agent=agent1
        )
        it2 = IterationRecord(
            index=2, tool="ptr-offset", position=1, target=target, agent=agent2
        )
        res = RunResult(
            baseline=InstrumentationReport(),
            final=InstrumentationReport(),
            iterations=(it1, it2),
        )
        cum = res.cumulative_metrics
        assert cum["total_tokens"] == 250
        assert cum["input_tokens"] == 200
        assert cum["output_tokens"] == 50
        assert cum["cached_read_tokens"] == 80
        assert cum["reasoning_tokens"] == 20
        assert cum["agent_steps_count"] == 5
