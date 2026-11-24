"""Base abstractions for discipline tools and detected occurrences."""

from __future__ import annotations

import abc
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

if TYPE_CHECKING:
    from dr_agent.models import InstrumentationReport, RepairTarget, TargetScope


class Instrumentation(abc.ABC):
    """Instruments a project, exercises it, and reports concrete violation sites."""

    name: str

    @abc.abstractmethod
    def report(
        self, project: Path, *, evidence: Path | None = None
    ) -> InstrumentationReport:
        """Run instrumentation over `project` and return what it observed.

        An analyzer keeps its raw output (logs, the run's output) in `evidence`,
        the directory of the iteration the call is for; without one it keeps none.
        """


def normalise_path(value: Path | str) -> str:
    """Render a source path in a form that compares equal across runs."""
    text = Path(value).as_posix()
    while text.startswith("./"):
        text = text[2:]
    return text


class Span(BaseModel):
    """A source range reported by an instrumentation tool."""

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


class Occurrence(BaseModel):
    """A concrete violation site detected in a project by a discipline tool."""

    model_config = ConfigDict(frozen=True)

    file: Path
    span: Span
    function: str | None = None
    ordinal: int = 0
    extra: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _collect_extra(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        payload: dict[str, Any] = dict(value)
        extra: dict[str, Any] = dict(payload.pop("extra", {}) or {})
        known = set(cls.model_fields)
        for key in list(payload):
            if key not in known:
                extra[key] = payload.pop(key)
        payload["extra"] = extra
        return payload

    def key(self) -> str:
        """Identity of the site, independent of the observed transient value."""
        if self.function is None:
            return f"{normalise_path(self.file)}@{self.span.identity()}"

        parts = [f"fn={self.function}"]
        if self.span.column is not None:
            parts.append(f"column={self.span.column}")
        if self.ordinal:
            parts.append(f"#{self.ordinal}")
        return f"{normalise_path(self.file)}@{','.join(parts)}"

    def describe(self) -> str:
        """Human-readable representation for LLM prompts and reports."""
        return self.span.identity()

    def location(self) -> str:
        """`file:line:column` when the span has both, else `file@<span identity>`."""
        file = normalise_path(self.file)
        if self.span.line is not None and self.span.column is not None:
            return f"{file}:{self.span.line}:{self.span.column}"
        return f"{file}@{self.span.identity()}"

    def record(self) -> dict[str, Any]:
        """The site as the agent queries it, in JSON: where it is and what the tool
        observed there."""
        observed = self.model_dump(
            mode="json", exclude={"file", "span", "ordinal", "extra"}, exclude_none=True
        )
        return {"site": self.location(), **observed, **self.extra}

    def causes_of(self) -> tuple[str, ...]:
        """What made this site a violation, one entry per distinct cause, for tools
        that record it; a site goes away once every cause of it is fixed."""
        return ()

    def cause_locations(self) -> tuple[tuple[str, ...], ...]:
        """Where each of `causes_of` is now, in the same order: as many locations
        as the places a cause stands for."""
        return tuple(() for _ in self.causes_of())

    @classmethod
    def cause_name(cls, cause: str, locations: Sequence[str]) -> str:
        """How the agent reads `cause`, now at `locations`.  `cause` itself is
        what tells causes apart, from one report to the next."""
        del locations
        return cause

    def has_unlisted_causes(self) -> bool:
        """Whether the tool observed causes beyond `causes_of`."""
        return False


PROMPTS_DIR = ".prompts"
"""Where the files of one attempt live in the workspace: the prompt, what it points
to, and what the check writes.  They exist only while the agent runs."""

SITES_FILE = f"{PROMPTS_DIR}/sites.json"
"""The sites at the start of the attempt, which the check compares against."""
CHECK_SITES_FILE = f"{PROMPTS_DIR}/check.json"
CHECK_LOG_FILE = f"{PROMPTS_DIR}/check.log"


def check_script(command: str, *, repo_root: Path, flags: str = "") -> str:
    """The agent's check: `command` (an analyzer command) on the workspace, a
    summary against the start of the attempt on stdout."""
    return f"""\
#!/usr/bin/env bash
# Runs the analysis on this workspace. Prints a summary against the start of the
# attempt ({SITES_FILE}); every site goes to {CHECK_SITES_FILE},
# the analyzer's log to {CHECK_LOG_FILE}.
set -euo pipefail
SCRIPT_DIR="$(dirname "$(realpath "${{BASH_SOURCE[0]}}")")"
PROJECT_DIR="$(realpath "$SCRIPT_DIR/..")"
DR_AGENT_REPO="${{PROCTOR_DR_AGENT_ROOT:-{repo_root}}}"

exec uv run --directory "$DR_AGENT_REPO" \\
    {command} --rust-project "$PROJECT_DIR"{flags} \\
    --since "$PROJECT_DIR/{SITES_FILE}" \\
    --sites "$PROJECT_DIR/{CHECK_SITES_FILE}" \\
    --log-file "$PROJECT_DIR/{CHECK_LOG_FILE}" "$@"
"""


class DisciplineTool(abc.ABC):
    """Encapsulates tool-specific instrumentation, instructions, and scaffolding."""

    name: str
    instructions: str

    scope: TargetScope = "file"
    """What one attempt covers; a tool takes it from its own `RunConfig` field."""

    workspace_files: tuple[str, ...] = ()
    """Paths, relative to the workspace, that `scaffold_workspace` installs for the
    agent.  The agent may not change them; `teardown_workspace` removes them."""

    occurrence: type[Occurrence] = Occurrence
    """The class of the tool's sites, to read its recorded reports back as."""

    @abc.abstractmethod
    def report(
        self, project: Path, *, evidence: Path | None = None
    ) -> InstrumentationReport:
        """Run analysis over `project` and return what was observed; its raw
        output goes to `evidence`, as `Instrumentation.report` says."""

    @abc.abstractmethod
    def scaffold_workspace(
        self, workspace: Path, *, repo_root: Path | None = None
    ) -> None:
        """Install tool-specific verification scripts into workspace."""

    def teardown_workspace(self, workspace: Path) -> None:
        """Remove what `scaffold_workspace` installed."""
        for relative in self.workspace_files:
            (workspace / relative).unlink(missing_ok=True)

    @abc.abstractmethod
    def verification_command(self, target: Any) -> str | None:
        """Command to recommend to the LLM agent for self-verification."""

    def targets(
        self, report: InstrumentationReport, *, scope: TargetScope
    ) -> tuple[RepairTarget, ...]:
        """The tool's own targets for `scope`, in the order to attempt them.

        They need not cover every site: the sites they leave out are grouped by
        file or function after them.  None by default, so every site is.
        """
        del report, scope
        return ()

    def target_guidance(self, target: RepairTarget) -> str:
        """What the tool tells the agent about working on `target`, if anything."""
        del target
        return ""
