"""Continuing a run that was stopped, from the evidence it left.

A stopped run delivers nothing and its workspace is gone, but each iteration's
directory keeps what is needed to pick it up again: the attempt's change as a
patch against the checkpoint it started from, the gate's verdict, the reports
before and after, and which target it was.  Replaying the accepted changes in
order onto the input rebuilds the workspace, one checkpoint per repair as the run
made them; replaying the verdicts rebuilds what the run remembered of its targets.
"""

from __future__ import annotations

import json
import logging
import shutil
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from dr_agent import project as project_ops
from dr_agent.artifacts import RunArtifacts
from dr_agent.instrument import load_report
from dr_agent.models import (
    GateVerdict,
    InstrumentationReport,
    IterationTarget,
    ResumedRun,
)
from dr_agent.prompts import PreviousAttempt
from dr_agent.tools.base import DisciplineTool

logger = logging.getLogger(__name__)

ITERATIONS_DIR = "iterations"
TARGET_FILE = "target.json"
"""Which target an iteration attempted, in its directory of the artifacts."""
PATCH_FILE = "attempt.diff"
VERDICT_FILE = "verdict.json"
INTERRUPTED_SUFFIX = "-interrupted"
"""Set on the directory of an iteration a stop cut short, which has no verdict."""


class ResumeError(RuntimeError):
    """The stopped run's evidence cannot be replayed as it was recorded."""


@dataclass
class Ledger:
    """What a tool's run remembers of its targets between attempts, by label."""

    max_attempts: int
    failures: dict[str, int] = field(default_factory=dict)
    """Consecutive rejected attempts per target; an acceptance clears them."""
    rejected: dict[str, PreviousAttempt] = field(default_factory=dict)
    """The last rejected attempt per target, handed to its retry."""
    abandoned: dict[str, str] = field(default_factory=dict)
    """Targets given up on, with their title when abandoned."""

    def attempt(self, label: str) -> int:
        """The number of the next attempt on `label`."""
        return self.failures.get(label, 0) + 1

    def accept(self, label: str) -> None:
        self.failures.pop(label, None)
        self.rejected.pop(label, None)

    def reject(
        self, label: str, title: str, attempt: int, previous: PreviousAttempt
    ) -> bool:
        """Record a rejected attempt; True when it was the target's last."""
        self.failures[label] = attempt
        self.rejected[label] = previous
        if attempt < self.max_attempts:
            return False
        self.abandoned[label] = title
        return True


@dataclass
class ToolState:
    """Where one tool's part of the stopped run had got to."""

    ledger: Ledger
    baseline: InstrumentationReport | None = None
    """The report its first iteration started from: the run's own baseline."""


@dataclass
class Resumed:
    """The stopped run, rebuilt."""

    iterations: int = 0
    """Its iterations with a verdict; numbering continues after them."""
    repairs: int = 0
    """The accepted ones among them, replayed onto the workspace."""
    interrupted: list[str] = field(default_factory=list)
    """Where the iterations a stop cut short were set aside, under `iterations/`."""
    tools: dict[str, ToolState] = field(default_factory=dict)

    def summary(self) -> ResumedRun:
        return ResumedRun(
            iterations=self.iterations,
            repairs=self.repairs,
            interrupted=tuple(self.interrupted),
        )

    def state(self, tool: str, max_attempts: int) -> ToolState:
        return self.tools.setdefault(tool, ToolState(Ledger(max_attempts)))


def resume(
    workspace: Path,
    artifacts: RunArtifacts,
    *,
    tools: Iterable[DisciplineTool],
    max_attempts: int,
    repair_message: str,
) -> Resumed:
    """Replay the stopped run recorded in `artifacts` onto `workspace`.

    `workspace` holds the input at its baseline checkpoint.  Each accepted attempt
    is applied and checkpointed with `repair_message` and its title, as the run
    did; an iteration cut short is set aside, and is attempted again.
    """
    by_name = {tool.name: tool for tool in tools}
    resumed = Resumed()
    for directory in _iterations(artifacts):
        if not (directory / VERDICT_FILE).exists():
            resumed.interrupted.append(_set_aside(directory))
            continue
        verdict = GateVerdict.model_validate_json(
            (directory / VERDICT_FILE).read_text()
        )
        tool = _tool_of(directory, by_name)
        state = resumed.state(tool.name, max_attempts)
        before = _report(directory / "before.json", tool)
        if state.baseline is None:
            state.baseline = before
        target = _target_of(directory, state.ledger)
        patch_file = directory / PATCH_FILE
        patch = patch_file.read_text() if patch_file.exists() else ""
        resumed.iterations += 1

        if verdict.accepted:
            if patch and not project_ops.apply(workspace, patch_file):
                raise ResumeError(f"{patch_file} does not apply to the workspace")
            project_ops.checkpoint(workspace, f"{repair_message}{target.title}")
            state.ledger.accept(target.label)
            resumed.repairs += 1
            continue

        after = directory / "after.json"
        state.ledger.reject(
            target.label,
            target.title,
            state.ledger.attempt(target.label),
            PreviousAttempt(
                verdict=verdict,
                patch=patch,
                remaining=_report(after, tool) if after.exists() else None,
                start=before,
            ),
        )
    return resumed


def _iterations(artifacts: RunArtifacts) -> list[Path]:
    """The stopped run's iteration directories, in the order it made them."""
    root = artifacts.root / ITERATIONS_DIR
    if not root.is_dir():
        return []
    numbered = [path for path in root.iterdir() if path.name.isdigit()]
    return sorted(numbered, key=lambda path: int(path.name))


def _set_aside(directory: Path) -> str:
    """Keep a cut-short iteration's evidence out of the way of its retry; return
    the name it is kept under."""
    target = directory.with_name(directory.name + INTERRUPTED_SUFFIX)
    count = 1
    while target.exists():
        count += 1
        target = directory.with_name(f"{directory.name}{INTERRUPTED_SUFFIX}-{count}")
    shutil.move(directory, target)
    logger.info("iteration %s was cut short; kept as %s", directory.name, target.name)
    return target.name


def _tool_of(directory: Path, tools: Mapping[str, DisciplineTool]) -> DisciplineTool:
    recorded = directory / TARGET_FILE
    if recorded.exists():
        name = IterationTarget.model_validate_json(recorded.read_text()).tool
        if name not in tools:
            raise ResumeError(f"{directory.name} was made by {name}, not run now")
        return tools[name]
    if len(tools) != 1:
        raise ResumeError(
            f"{directory.name} does not say which tool made it; resume it with that "
            "tool alone"
        )
    return next(iter(tools.values()))


@dataclass(frozen=True)
class _Target:
    label: str
    title: str


def _target_of(directory: Path, ledger: Ledger) -> _Target:
    """The target an iteration attempted.

    Runs from before `target.json` was recorded name it only in the sites file,
    by the causes' names; the cause index there gives their identities.
    """
    recorded = directory / TARGET_FILE
    if recorded.exists():
        target = IterationTarget.model_validate_json(recorded.read_text())
        if target.attempt != ledger.attempt(target.label):
            logger.warning(
                "%s: recorded as attempt %d of %s, replayed as attempt %d",
                directory.name,
                target.attempt,
                target.label,
                ledger.attempt(target.label),
            )
        return _Target(label=target.label, title=target.title)
    try:
        sites = json.loads((directory / "sites.json").read_text())
        named = sites["target"]
    except (OSError, ValueError, KeyError) as error:
        raise ResumeError(f"{directory.name} does not name its target") from error
    names = named.get("causes")
    if names:
        ids = {
            entry["cause"]: entry.get("id", entry["cause"])
            for entry in sites.get("causes", ())
        }
        return _Target(
            label=" + ".join(ids.get(name, name) for name in names),
            title=" + ".join(names),
        )
    label = f"{named['file']}::{named.get('function') or '<file>'}"
    return _Target(label=label, title=label)


def _report(path: Path, tool: DisciplineTool) -> InstrumentationReport:
    return load_report(path, tool.occurrence)
