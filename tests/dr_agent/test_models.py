from __future__ import annotations

from pathlib import Path

import pytest

from dr_agent.models import (
    AgentMetrics,
    InstrumentationReport,
    Occurrence,
    Span,
    TestOutcome,
    TestResult,
    normalise_path,
)


class TestSpanCoercion:
    """The instrumentation tool's span encoding is unspecified, so accept several."""

    def test_scalar_offset(self) -> None:
        assert Span.model_validate(42).start == 42

    def test_pair_becomes_bounds(self) -> None:
        span = Span.model_validate([10, 20])
        assert (span.start, span.end) == (10, 20)

    def test_mapping_passes_through(self) -> None:
        span = Span.model_validate({"line": 81, "column": 9})
        assert (span.line, span.column) == (81, 9)

    def test_opaque_string_is_kept_verbatim(self) -> None:
        span = Span.model_validate("81:9-81:38")
        assert span.raw == "81:9-81:38"
        assert span.identity() == "81:9-81:38"

    def test_uninterpretable_sequence_is_not_lost(self) -> None:
        span = Span.model_validate(["a", "b", "c"])
        assert span.raw is not None


class TestOccurrenceParsing:
    def test_unknown_fields_are_preserved(self) -> None:
        """A schema addition upstream must not silently discard evidence."""
        occurrence = Occurrence.model_validate(
            {
                "file": "src/lib.rs",
                "span": [81, 110],
                "value": -558,
                "hits": 4096,
                "pointer": "dst",
            }
        )
        assert occurrence.extra == {"hits": 4096, "pointer": "dst"}

    def test_known_fields_are_not_swept_into_extra(self) -> None:
        occurrence = Occurrence.model_validate(
            {
                "file": "src/lib.rs",
                "span": 81,
                "value": -1,
                "function": "cp_ptr",
            }
        )
        assert occurrence.function == "cp_ptr"
        assert occurrence.extra == {}

    def test_key_ignores_the_observed_value(self) -> None:
        """A site reporting a different value is still the same unrepaired site."""
        first = Occurrence.model_validate(
            {"file": "src/lib.rs", "span": 81, "value": -558}
        )
        second = Occurrence.model_validate(
            {"file": "src/lib.rs", "span": 81, "value": -3}
        )
        assert first.key() == second.key()

    def test_key_normalises_path_spelling(self) -> None:
        plain = Occurrence.model_validate(
            {"file": "src/lib.rs", "span": 81, "value": -1}
        )
        dotted = Occurrence.model_validate(
            {"file": "./src/lib.rs", "span": 81, "value": -1}
        )
        assert plain.key() == dotted.key()

    def test_distinct_sites_have_distinct_keys(self) -> None:
        first = Occurrence.model_validate(
            {"file": "src/lib.rs", "span": 81, "value": -1}
        )
        second = Occurrence.model_validate(
            {"file": "src/lib.rs", "span": 141, "value": -1}
        )
        assert first.key() != second.key()

    def test_value_is_required(self) -> None:
        with pytest.raises(ValueError, match="value"):
            Occurrence.model_validate({"file": "src/lib.rs", "span": 1})


class TestSiteIdentityUnderDrift:
    """Identity must survive a repair moving the lines around it.

    The analyzer reports a line and a column; the line is the one thing about a
    site that an unrelated edit above it is guaranteed to change.
    """

    @staticmethod
    def site(line: int, column: int, function: str | None = "cp_inflate") -> Occurrence:
        return Occurrence.model_validate(
            {
                "file": "src/lib.rs",
                "span": {"line": line, "column": column},
                "value": -258,
                "function": function,
            }
        )

    def test_key_survives_a_line_shift(self) -> None:
        """The site the agent did not touch is the same site three lines lower."""
        assert self.site(494, 20).key() == self.site(497, 20).key()

    def test_columns_distinguish_sites_within_one_function(self) -> None:
        assert self.site(494, 20).key() != self.site(506, 31).key()

    def test_functions_distinguish_sites_at_one_column(self) -> None:
        assert self.site(142, 9, "cp_ptr").key() != self.site(494, 9).key()

    def test_ordinal_disambiguates_a_shared_function_and_column(self) -> None:
        """Two `.offset()` calls at one column would otherwise collapse into one."""
        first = self.site(494, 20)
        second = first.model_copy(update={"ordinal": 1})
        assert first.key() != second.key()

    def test_identity_falls_back_to_the_span_without_a_function(self) -> None:
        """Nothing else is stable, so an unattributed site keeps line identity."""
        unattributed = self.site(494, 20, None)
        assert unattributed.key() == "src/lib.rs@line=494,column=20"


class TestReport:
    def test_empty_report_is_clean(self) -> None:
        assert InstrumentationReport().is_clean

    def test_keys_deduplicate_repeated_sites(self) -> None:
        """A site hit many times is one site."""
        entry = {"file": "src/lib.rs", "span": 81, "value": -558}
        report = InstrumentationReport(
            occurrences=(
                Occurrence.model_validate(entry),
                Occurrence.model_validate({**entry, "value": -1}),
            )
        )
        assert len(report.keys()) == 1
        assert not report.is_clean


class TestTestResult:
    def test_unverified_does_not_block_but_is_not_a_pass(self) -> None:
        result = TestResult(outcome=TestOutcome.UNVERIFIED)
        assert not result.blocks_acceptance
        assert result.outcome is not TestOutcome.PASSED

    def test_failure_blocks(self) -> None:
        assert TestResult(outcome=TestOutcome.FAILED).blocks_acceptance


def test_normalise_path_strips_leading_dots() -> None:
    assert normalise_path(Path("./src/lib.rs")) == "src/lib.rs"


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
        it1 = IterationRecord(index=1, target=target, agent=agent1)
        it2 = IterationRecord(index=2, target=target, agent=agent2)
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
