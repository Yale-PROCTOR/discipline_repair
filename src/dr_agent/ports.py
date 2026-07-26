from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

from dr_agent.models import AgentRun, InstrumentationReport, TestResult


@runtime_checkable
class Instrumentation(Protocol):
    """Instruments a project, exercises it, and reports negative-offset sites.

    The real tool is an external CLI emitting JSON; it has not been delivered and
    its schema is only partly known.  `ReplayInstrumentation` stands in for it.
    """

    name: str

    def report(self, project: Path) -> InstrumentationReport:
        """Run instrumentation over `project` and return what it observed."""
        ...


@runtime_checkable
class AgentBinary(Protocol):
    """A coding agent binary driven non-interactively.

    Deliberately minimal.  Session provisioning -- installing repair doctrine as a
    skill, wiring interventions to hooks, exposing MCP tools -- is the expected
    next addition, but designing it before watching a real run would be guesswork.
    When it arrives it becomes a separate method, leaving `run` callers untouched.
    """

    name: str

    def run(self, prompt: str, workspace: Path, timeout_s: float) -> AgentRun:
        """Invoke the agent against `workspace` and return the completed run."""
        ...


@runtime_checkable
class TestRunner(Protocol):
    """The authoritative answer to "do the tests pass?".

    Undecided: likely a cando2-style runner, possibly local, containerisation to
    be determined.  Until one exists the gate records `UNVERIFIED` rather than
    treating the absence of an oracle as success.
    """

    name: str

    def run(self, project: Path) -> TestResult:
        """Execute the test suite against a built `project`."""
        ...
