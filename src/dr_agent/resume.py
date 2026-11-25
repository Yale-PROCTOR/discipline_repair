"""Continuing a run that was stopped, from the evidence it left.

A stopped run delivers nothing and its workspace is gone, but each iteration's
directory keeps what is needed to pick it up again: the attempt's change as a
patch against the checkpoint it started from, the gate's verdict, the reports
before and after, and which target it was.  Replaying the accepted changes in
order onto the input rebuilds the workspace, one checkpoint per repair as the run
made them; replaying the verdicts rebuilds what the run remembered of its targets.
"""

from __future__ import annotations

import logging
import re
import shutil
from collections.abc import Sequence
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
"""Holds one directory per pass of a tool, `pass_dir`; in each, the report the
pass started from, its attempts, numbered from 01, and the report it ended with."""
BASELINE_DIR = "baseline"
"""In a pass's directory: the report it started from, and its raw output."""
BASELINE_FILE = "baseline.json"
FINAL_FILE = "final.json"
"""In a pass's directory: the report it ended with, written once it finished."""
TARGET_FILE = "target.json"
"""Which target an iteration attempted, in its directory of the artifacts."""
PATCH_FILE = "attempt.diff"
VERDICT_FILE = "verdict.json"
INTERRUPTED_SUFFIX = "-interrupted"
"""Set on the directory of an iteration a stop cut short, which has no verdict."""


_PASS = re.compile(r"(?P<position>\d+)-(?P<tool>.+)")


def pass_dir(position: int, tool: str) -> str:
    """Where the `position`-th pass of the run, `tool`'s, keeps its evidence.

    Passes run one after another on the same tree, so their order, with the
    attempts' order within each, is the order the tree was changed in.
    """
    return f"{ITERATIONS_DIR}/{position:02d}-{tool}"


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
class PassRecord:
    """One pass of the stopped run, as far as it got."""

    position: int
    tool: str
    baseline: InstrumentationReport | None = None
    """The report the pass started from."""
    attempts: int = 0
    """Its attempts with a verdict; its numbering continues after them."""
    repairs: int = 0
    """The accepted ones among them."""
    final: InstrumentationReport | None = None
    """The report it ended with: recorded once the pass finished, so only the
    pass a stop cut short has none."""


@dataclass
class Resumed:
    """The stopped run, rebuilt."""

    iterations: int = 0
    """Its iterations with a verdict."""
    repairs: int = 0
    """The accepted ones among them, replayed onto the workspace."""
    interrupted: list[str] = field(default_factory=list)
    """Where the iterations a stop cut short were set aside, under `iterations/`,
    as `<pass>/<attempt>-interrupted`."""
    ledgers: dict[str, Ledger] = field(default_factory=dict)
    """What each tool remembered of its targets, across its passes."""
    passes: dict[int, PassRecord] = field(default_factory=dict)
    """Its passes, by position."""

    def summary(self) -> ResumedRun:
        return ResumedRun(
            iterations=self.iterations,
            repairs=self.repairs,
            interrupted=tuple(self.interrupted),
        )

    def ledger(self, tool: str, max_attempts: int) -> Ledger:
        return self.ledgers.setdefault(tool, Ledger(max_attempts))


def resume(
    workspace: Path,
    artifacts: RunArtifacts,
    *,
    tools: Sequence[DisciplineTool],
    max_attempts: int,
    repair_message: str,
) -> Resumed:
    """Replay the stopped run recorded in `artifacts` onto `workspace`.

    `workspace` holds the input at its baseline checkpoint.  Each accepted attempt
    is applied and checkpointed with `repair_message` and its title, as the run
    did; an iteration cut short is set aside, and is attempted again.  The run's
    loop checks that each pass is the one it schedules at that position.
    """
    resumed = Resumed()
    for position, tool, directory in _passes(artifacts, tools):
        record = PassRecord(position=position, tool=tool.name)
        resumed.passes[position] = record
        ledger = resumed.ledger(tool.name, max_attempts)
        baseline = directory / BASELINE_DIR / BASELINE_FILE
        if baseline.exists():
            record.baseline = _report(baseline, tool)
        for attempt in _attempts(directory):
            if not (attempt / VERDICT_FILE).exists():
                resumed.interrupted.append(_set_aside(attempt))
                continue
            _replay(workspace, attempt, tool, ledger, record, resumed, repair_message)
        final = directory / FINAL_FILE
        if final.exists():
            record.final = _report(final, tool)
    return resumed


def _replay(
    workspace: Path,
    directory: Path,
    tool: DisciplineTool,
    ledger: Ledger,
    record: PassRecord,
    resumed: Resumed,
    repair_message: str,
) -> None:
    """Replay one attempt with a verdict: apply it if it was accepted, remember
    the rejection otherwise."""
    verdict = GateVerdict.model_validate_json((directory / VERDICT_FILE).read_text())
    before = _report(directory / "before.json", tool)
    if record.baseline is None:
        record.baseline = before
    target = _target_of(directory, ledger)
    patch_file = directory / PATCH_FILE
    patch = patch_file.read_text() if patch_file.exists() else ""
    resumed.iterations += 1
    record.attempts += 1

    if verdict.accepted:
        if patch and not project_ops.apply(workspace, patch_file):
            raise ResumeError(f"{patch_file} does not apply to the workspace")
        if not project_ops.checkpoint(workspace, f"{repair_message}{target.title}"):
            raise ResumeError(f"cannot checkpoint the recorded repair in {directory}")
        ledger.accept(target.label)
        resumed.repairs += 1
        record.repairs += 1
        return

    after = directory / "after.json"
    ledger.reject(
        target.label,
        target.title,
        ledger.attempt(target.label),
        PreviousAttempt(
            verdict=verdict,
            patch=patch,
            remaining=_report(after, tool) if after.exists() else None,
            start=before,
        ),
    )


def _passes(
    artifacts: RunArtifacts, tools: Sequence[DisciplineTool]
) -> list[tuple[int, DisciplineTool, Path]]:
    """The stopped run's passes in the order it made them, each with its tool."""
    root = artifacts.root / ITERATIONS_DIR
    if not root.is_dir():
        return []
    if any(path.name.isdigit() for path in root.iterdir()):
        raise ResumeError(
            f"{root} holds its iterations side by side, as dr-agent did before it "
            "kept them by pass; run it again from the start"
        )
    by_name = {tool.name: tool for tool in tools}
    passes: list[tuple[int, DisciplineTool, Path]] = []
    for directory in sorted(root.iterdir(), key=_position):
        match = _PASS.fullmatch(directory.name)
        if match is None or not directory.is_dir():
            continue
        if match["tool"] not in by_name:
            raise ResumeError(
                f"{directory.name} is a pass of {match['tool']}, not of the tools "
                f"run now: {', '.join(by_name)}"
            )
        passes.append((int(match["position"]), by_name[match["tool"]], directory))
    return passes


def _position(directory: Path) -> int:
    match = _PASS.fullmatch(directory.name)
    return int(match["position"]) if match else 0


def _attempts(directory: Path) -> list[Path]:
    """A pass's attempt directories, in the order it made them."""
    numbered = [path for path in directory.iterdir() if path.name.isdigit()]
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
    where = f"{directory.parent.name}/{target.name}"
    logger.info("iteration %s was cut short; kept as %s", directory.name, where)
    return where


@dataclass(frozen=True)
class _Target:
    label: str
    title: str


def _target_of(directory: Path, ledger: Ledger) -> _Target:
    """The target an iteration attempted, as it recorded it."""
    recorded = directory / TARGET_FILE
    if not recorded.exists():
        raise ResumeError(f"{directory} does not name its target")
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


def _report(path: Path, tool: DisciplineTool) -> InstrumentationReport:
    return load_report(path, tool.occurrence)
