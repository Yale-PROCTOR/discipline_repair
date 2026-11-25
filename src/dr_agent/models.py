"""Domain models shared by the ports, the policy functions and the loop."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, SerializeAsAny

from dr_agent.tools.base import Occurrence, normalise_path

TargetScope = Literal["file", "function", "cause"]
"""What one repair attempt covers: a whole file, one enclosing function, or, for a
tool that records causes, the sites of one cause (the rest by file)."""


class ConcealedSite(BaseModel):
    """A place where the code hides from the tool what it checks, e.g. a pointer
    made from an integer, whose origin the analysis cannot follow.

    What is reached through it is not checked, so a repair that adds one can
    pass by making the code unreadable to the tool rather than correct.
    """

    model_config = ConfigDict(frozen=True)

    file: Path
    line: int
    column: int
    what: str
    """What is hidden there, e.g. "pointer `p` made from an integer"."""

    def location(self) -> str:
        return f"{normalise_path(self.file)}:{self.line}:{self.column}"

    def describe(self) -> str:
        return f"{self.location()}: {self.what}"

    def record(self) -> dict[str, str]:
        """The site as the agent queries it, in JSON."""
        return {"site": self.location(), "what": self.what}


class InstrumentationReport(BaseModel):
    """The outcome of instrumenting a project and exercising it with the tests."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    occurrences: tuple[SerializeAsAny[Occurrence], ...] = ()
    """Each one serialized as its own class, so a tool's fields reach the artifacts."""
    concealed: tuple[ConcealedSite, ...] = ()
    """Sites of the whole project, whatever the occurrences are filtered to."""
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

    A whole file (`function` is None), one enclosing function, or the sites of
    some causes (`causes`), as the tool's scope asks.  Occurrences whose function
    was not recovered form a file-level target either way.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    file: Path
    """Where the sites are; for a cause target, where the cause is."""
    function: str | None
    occurrences: tuple[SerializeAsAny[Occurrence], ...]
    causes: tuple[str, ...] = ()
    """For a cause target, the causes to fix (as `Occurrence.causes_of` names them);
    `occurrences` are every site they are a cause of."""
    names: tuple[str, ...] = ()
    """How the agent reads `causes`, where they are now (`Occurrence.cause_name`);
    empty when that is the causes themselves."""

    @property
    def label(self) -> str:
        """What tells the target apart from the others, across the run's reports."""
        if self.causes:
            return " + ".join(self.causes)
        where = self.function or "<file>"
        return f"{normalise_path(self.file)}::{where}"

    @property
    def title(self) -> str:
        """The target as the agent and the evidence name it."""
        if self.names:
            return " + ".join(self.names)
        return self.label

    def removed_by_causes(self) -> int:
        """The sites fixing `causes` removes on its own: those with no other cause,
        as far as the tool listed them."""
        chosen = set(self.causes)
        return sum(
            1
            for site in self.occurrences
            if (keys := site.causes_of())
            and chosen.issuperset(keys)
            and not site.has_unlisted_causes()
        )

    def keys(self) -> frozenset[str]:
        return frozenset(occurrence.key() for occurrence in self.occurrences)


class BuildResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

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

    model_config = ConfigDict(frozen=True, extra="forbid")

    outcome: TestOutcome
    detail: str = ""
    status: str | None = None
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
    warnings: tuple[str, ...] = ()

    @property
    def blocks_acceptance(self) -> bool:
        return self.outcome is TestOutcome.FAILED


class AgentMetrics(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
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

    model_config = ConfigDict(frozen=True, extra="forbid")

    binary: str
    exit_code: int
    timed_out: bool = False
    """Whether it was stopped at its time limit rather than ending by itself."""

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

    model_config = ConfigDict(frozen=True, extra="forbid")

    decision: GateDecision
    build: BuildResult
    tests: TestResult
    resolved: tuple[str, ...] = ()
    """Occurrence keys present before the attempt and absent after."""

    introduced: tuple[str, ...] = ()
    """Occurrence keys absent before the attempt and present after."""

    concealed: tuple[str, ...] = ()
    """Sites the attempt hid from the analysis (`ConcealedSite.describe`)."""

    reasons: tuple[str, ...] = ()
    """Why the attempt was rejected.  Empty on acceptance."""

    warnings: tuple[str, ...] = ()
    """Observations recorded but not grounds for rejection."""

    @property
    def accepted(self) -> bool:
        return self.decision is GateDecision.ACCEPT


class IterationTarget(BaseModel):
    """Which target an iteration attempted, recorded beside its evidence.

    `label` is what the run's bookkeeping keys attempts and abandoned targets by;
    the evidence otherwise names the target only by its `title`, which changes as
    its lines move.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    tool: str
    label: str
    title: str
    attempt: int


class IterationRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    index: int
    """Its number within its pass."""
    tool: str
    """The discipline tool whose target this was."""
    position: int
    """The pass it was part of, by its position in the run."""
    target: RepairTarget
    agent: AgentRun | None = None
    verdict: GateVerdict | None = None
    note: str = ""


class ResumedRun(BaseModel):
    """What a resumed run took over from the run that was stopped."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    iterations: int
    """The stopped run's iterations with a verdict; numbering continued after them."""
    repairs: int
    """The accepted ones among them, replayed onto the input."""
    interrupted: tuple[str, ...] = ()
    """Where the evidence of iterations a stop cut short was set aside."""


class ToolResult(BaseModel):
    """What one pass of a discipline tool found and left behind.

    Each pass measures the tree as the passes before it left it, so its baseline
    is taken when it starts, not on the input.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    tool: str
    position: int
    """The pass's position in the run, as its evidence directory is numbered."""
    baseline: InstrumentationReport
    final: InstrumentationReport
    unrepaired: tuple[str, ...] = ()
    """Labels of this tool's targets given up on, by the end of the pass."""
    measured_only: bool = False
    """The run had no round left to repair what a later repair changed: the pass
    only measured the tree, so its count is still that of the delivered code."""


class RunResult(BaseModel):
    """The outcome of a whole discipline-repair run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    baseline: InstrumentationReport
    """Each tool's first baseline, together; `tools` keeps them apart."""
    final: InstrumentationReport
    """Reports measured on the delivered code, combined."""
    tools: tuple[ToolResult, ...] = ()
    """Each pass's own baseline and final report, in the order they ran."""
    iterations: tuple[IterationRecord, ...] = ()
    unrepaired: tuple[str, ...] = ()
    """Labels of targets we gave up on within the iteration budget."""
    resumed: ResumedRun | None = None
    """The stopped run this one continued, if any; its iterations are not in
    `iterations`."""
    time_budget_exhausted: bool = False
    unmeasured_tools: tuple[str, ...] = ()
    """Tools without a current report when the stage budget ran out."""

    @property
    def repaired_all(self) -> bool:
        return not self.unmeasured_tools and self.final.is_clean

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
