"""Domain models shared by the ports, the policy functions and the loop."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

_KNOWN_OCCURRENCE_FIELDS = frozenset({"file", "span", "value", "function", "ordinal"})


class Span(BaseModel):
    """A source range reported by the instrumentation tool."""

    model_config = ConfigDict(frozen=True)

    start: int | None = None
    end: int | None = None
    line: int | None = None
    column: int | None = None
    raw: str | None = None
    """Verbatim form, kept whenever the span could not be interpreted structurally."""

    @model_validator(mode="before")
    @classmethod
    def _coerce(cls, value: Any) -> Any:
        if isinstance(value, Span):
            return value
        if isinstance(value, int):
            return {"start": value}
        if isinstance(value, str):
            return {"raw": value}
        if isinstance(value, list | tuple):
            bounds = list(value)
            if len(bounds) == 2 and all(isinstance(b, int) for b in bounds):
                return {"start": bounds[0], "end": bounds[1]}
            return {"raw": repr(value)}
        return value

    def identity(self) -> str:
        """A stable string identifying this span across runs.

        Used to match occurrences between the baseline report and later reports,
        so it must not depend on anything that varies run to run.
        """
        if self.raw is not None:
            return self.raw
        parts = [
            f"{name}={getattr(self, name)}"
            for name in ("start", "end", "line", "column")
            if getattr(self, name) is not None
        ]
        return ",".join(parts) if parts else "?"


def normalise_path(value: Path | str) -> str:
    """Render a source path in a form that compares equal across runs."""
    text = Path(value).as_posix()
    while text.startswith("./"):
        text = text[2:]
    return text


class Occurrence(BaseModel):
    """One concrete negative-offset occurrence observed at runtime."""

    model_config = ConfigDict(frozen=True)

    file: Path
    span: Span
    value: int

    function: str | None = None
    """Enclosing function, when the report supplies it."""

    ordinal: int = 0
    """Distinguishes sites sharing a function and a column, so `key()` stays unique."""

    extra: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _collect_extra(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        payload: dict[str, Any] = dict(value)
        extra: dict[str, Any] = dict(payload.pop("extra", {}) or {})
        for key in list(payload):
            if key not in _KNOWN_OCCURRENCE_FIELDS:
                extra[key] = payload.pop(key)
        payload["extra"] = extra
        return payload

    def key(self) -> str:
        """Identity of the *site*, independent of the observed value.

        The same site reporting a different negative value on a later run is still
        the same unrepaired site, so `value` is evidence rather than identity.

        Nor is the line: a repair moves every later site in the file, and keyed on
        the line those untouched sites would read as newly introduced.  The
        function and the column survive an edit elsewhere in the file.
        """
        if self.function is None:
            return f"{normalise_path(self.file)}@{self.span.identity()}"

        parts = [f"fn={self.function}"]
        if self.span.column is not None:
            parts.append(f"column={self.span.column}")
        if self.ordinal:
            parts.append(f"#{self.ordinal}")
        return f"{normalise_path(self.file)}@{','.join(parts)}"


class InstrumentationReport(BaseModel):
    """The outcome of instrumenting a project and exercising it with the tests."""

    model_config = ConfigDict(frozen=True)

    occurrences: tuple[Occurrence, ...] = ()
    raw: dict[str, Any] | None = None
    """The undecoded report, kept for debugging while the schema is unstable."""

    def keys(self) -> frozenset[str]:
        return frozenset(occurrence.key() for occurrence in self.occurrences)

    @property
    def is_clean(self) -> bool:
        return not self.occurrences

    def for_function(self, function: str) -> InstrumentationReport:
        """Filter occurrences to only those within the named function."""
        return self.model_copy(
            update={
                "occurrences": tuple(
                    occ for occ in self.occurrences if occ.function == function
                )
            }
        )

    def for_file(self, file: Path | str) -> InstrumentationReport:
        """Filter occurrences to only those within the given source file."""
        target = normalise_path(file)
        return self.model_copy(
            update={
                "occurrences": tuple(
                    occ
                    for occ in self.occurrences
                    if normalise_path(occ.file) == target
                )
            }
        )


class RepairTarget(BaseModel):
    """A scope handed to the agent in a single invocation.

    The intended unit is one enclosing function.  Until source analysis exists we
    fall back to file level, so `function` may be absent.
    """

    model_config = ConfigDict(frozen=True)

    file: Path
    function: str | None
    occurrences: tuple[Occurrence, ...]

    @property
    def label(self) -> str:
        where = self.function or "<file>"
        return f"{normalise_path(self.file)}::{where}"

    def keys(self) -> frozenset[str]:
        return frozenset(occurrence.key() for occurrence in self.occurrences)


class BuildResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    ok: bool
    exit_code: int
    output: str = ""


class TestOutcome(StrEnum):
    __test__ = False

    PASSED = "passed"
    FAILED = "failed"
    UNVERIFIED = "unverified"
    """No test oracle is configured.  Absence of tests is never treated as a pass."""


class TestResult(BaseModel):
    __test__ = False

    model_config = ConfigDict(frozen=True)

    outcome: TestOutcome
    detail: str = ""
    passed: bool | None = None
    tests_count: int | None = None
    successes_count: int | None = None
    failures_count: int | None = None
    errors_count: int | None = None
    skipped_count: int | None = None
    summary: str = ""
    compiler_errors: tuple[str, ...] = ()
    execution_error: str = ""
    failing_testcases: tuple[dict[str, Any], ...] = ()
    coverage_percent: float | None = None
    coverage_summary: dict[str, Any] | None = None

    @property
    def blocks_acceptance(self) -> bool:
        return self.outcome is TestOutcome.FAILED


class AgentMetrics(BaseModel):
    model_config = ConfigDict(frozen=True)
    __test__ = False

    total_tokens: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    peak_context_tokens: int = 0
    cached_read_tokens: int = 0
    cached_write_tokens: int = 0
    reasoning_tokens: int = 0
    agent_steps_count: int = 0
    compaction_invoked: bool = False
    cost_usd: float = 0.0
    tool_calls_count: int = 0
    tool_calls_breakdown: dict[str, int] = Field(default_factory=dict)
    tool_errors_count: int = 0
    tool_time_s: float = 0.0
    llm_time_s: float = 0.0
    files_modified: list[str] = Field(default_factory=list)
    duration_s: float = 0.0
    agent_process_success: bool = True
    error_message: str = ""


class AgentRun(BaseModel):
    """The result of one coding-agent invocation."""

    model_config = ConfigDict(frozen=True)

    binary: str
    exit_code: int

    stdout: str = ""
    """The binary's own report, kept whole: a structured event stream, when it
    emits one, carries the trajectory, the tool calls and the token costs."""

    stderr: str = ""
    duration_s: float = 0.0
    rendered_log: str = ""
    metrics: AgentMetrics = Field(default_factory=AgentMetrics)

    @property
    def ok(self) -> bool:
        return self.exit_code == 0

    @property
    def output(self) -> str:
        return "\n".join(part for part in (self.stdout, self.stderr) if part)


class GateDecision(StrEnum):
    ACCEPT = "accept"
    REJECT = "reject"


class GateVerdict(BaseModel):
    """The authoritative judgement on one repair attempt.

    Produced independently of anything the agent claims about its own work.
    """

    model_config = ConfigDict(frozen=True)

    decision: GateDecision
    build: BuildResult
    tests: TestResult
    resolved: tuple[str, ...] = ()
    """Occurrence keys present before the attempt and absent after."""

    introduced: tuple[str, ...] = ()
    """Occurrence keys absent before the attempt and present after."""

    reasons: tuple[str, ...] = ()
    """Why the attempt was rejected.  Empty on acceptance."""

    warnings: tuple[str, ...] = ()
    """Observations recorded but not grounds for rejection."""

    @property
    def accepted(self) -> bool:
        return self.decision is GateDecision.ACCEPT


class IterationRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    index: int
    target: RepairTarget
    agent: AgentRun | None = None
    verdict: GateVerdict | None = None
    note: str = ""


class RunResult(BaseModel):
    """The outcome of a whole discipline-repair run."""

    model_config = ConfigDict(frozen=True)

    baseline: InstrumentationReport
    final: InstrumentationReport
    iterations: tuple[IterationRecord, ...] = ()
    unrepaired: tuple[str, ...] = ()
    """Labels of targets we gave up on within the iteration budget."""

    @property
    def repaired_all(self) -> bool:
        return self.final.is_clean

    @property
    def cumulative_metrics(self) -> dict[str, Any]:
        total_in = sum(
            it.agent.metrics.input_tokens for it in self.iterations if it.agent
        )
        total_out = sum(
            it.agent.metrics.output_tokens for it in self.iterations if it.agent
        )
        total_tok = sum(
            it.agent.metrics.total_tokens for it in self.iterations if it.agent
        )
        total_cost = sum(
            it.agent.metrics.cost_usd for it in self.iterations if it.agent
        )
        total_calls = sum(
            it.agent.metrics.tool_calls_count for it in self.iterations if it.agent
        )
        breakdown: dict[str, int] = {}
        for it in self.iterations:
            if it.agent:
                for k, v in it.agent.metrics.tool_calls_breakdown.items():
                    breakdown[k] = breakdown.get(k, 0) + v
        total_cached_read = sum(
            it.agent.metrics.cached_read_tokens for it in self.iterations if it.agent
        )
        total_cached_write = sum(
            it.agent.metrics.cached_write_tokens for it in self.iterations if it.agent
        )
        total_reasoning = sum(
            it.agent.metrics.reasoning_tokens for it in self.iterations if it.agent
        )
        total_steps = sum(
            it.agent.metrics.agent_steps_count for it in self.iterations if it.agent
        )
        total_duration = sum(it.agent.duration_s for it in self.iterations if it.agent)
        return {
            "total_tokens": total_tok,
            "input_tokens": total_in,
            "output_tokens": total_out,
            "cached_read_tokens": total_cached_read,
            "cached_write_tokens": total_cached_write,
            "reasoning_tokens": total_reasoning,
            "agent_steps_count": total_steps,
            "cost_usd": total_cost,
            "tool_calls_count": total_calls,
            "tool_calls_breakdown": breakdown,
            "agent_duration_s": total_duration,
        }
