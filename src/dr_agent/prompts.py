"""Prompt rendering for a repair attempt."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

from dr_agent.models import GateVerdict, InstrumentationReport, RepairTarget
from dr_agent.tools.base import Occurrence, normalise_path

PROMPTS_DIR = ".prompts"
"""Where the files of one attempt live in the workspace: the prompt and what it
points to.  They exist only while the agent runs."""

PROMPT_FILE = f"{PROMPTS_DIR}/prompt.md"
OCCURRENCES_FILE = f"{PROMPTS_DIR}/occurrences.md"
PREVIOUS_DIFF_FILE = f"{PROMPTS_DIR}/previous/attempt.diff"
PREVIOUS_REMAINING_FILE = f"{PROMPTS_DIR}/previous/remaining.md"


@dataclass(frozen=True)
class PreviousAttempt:
    """A rejected attempt on the same target, as its retry gets it."""

    verdict: GateVerdict
    patch: str
    """The attempt's change, as `git diff` against the checkpoint it started from."""

    remaining: InstrumentationReport | None
    """The sites the check reported after it; None when it could not run."""

    def files(self) -> dict[str, str]:
        """What the retry finds in the workspace, by path relative to it."""
        files: dict[str, str] = {}
        if self.patch:
            files[PREVIOUS_DIFF_FILE] = self.patch
        if self.remaining is not None:
            files[PREVIOUS_REMAINING_FILE] = render_remaining(self.remaining)
        return files


def render_repair_prompt(
    target: RepairTarget,
    *,
    workspace: Path,
    attempt: int,
    instructions: str,
    verification_cmd: str | None = None,
    previous: PreviousAttempt | None = None,
) -> str:
    """Build the instruction for one repair attempt."""
    sections = [
        instructions,
        _render_target(target, workspace, verification_cmd=verification_cmd),
    ]

    if previous is not None and previous.verdict.reasons:
        sections.append(_render_feedback(attempt, previous))

    body = [
        (
            "Make the repair now: edit the file yourself rather than describing what "
            "you would change, and do not ask for confirmation. Build the crate and "
            "run whatever checks you can to convince yourself the change is correct "
            "before you finish."
        )
    ]

    tools_lines: list[str] = []
    if (workspace / ".scripts" / "run_tests.sh").exists():
        tools_lines.append(
            ".scripts/run_tests.sh       # Run the test suite with process isolation"
        )
    if verification_cmd:
        tools_lines.append(f"{verification_cmd:<28} # Check if violations remain")

    if tools_lines:
        body.append(
            "## Verification Tools:\n"
            "To test your changes and verify behavior at any time, run:\n"
            "```bash\n" + "\n".join(tools_lines) + "\n```\n"
            "Iterate on your changes until tests pass and issues are "
            "resolved before finishing."
        )

    sections.append("\n\n".join(body))
    return "\n\n".join(sections)


def _render_target(
    target: RepairTarget, workspace: Path, *, verification_cmd: str | None
) -> str:
    lines = [
        "# Target",
        "",
        f"Workspace: `{workspace}`",
        f"File: `{workspace / target.file}`",
    ]
    if target.function is not None:
        lines.append(f"Function: `{target.function}`")
    else:
        involved = sorted({o.function for o in target.occurrences if o.function})
        if involved:
            lines.append("Functions: " + ", ".join(f"`{name}`" for name in involved))
    count = len(target.occurrences)
    lines.extend(
        [
            "",
            (
                f"{count} occurrence{'s' if count != 1 else ''} observed at runtime "
                f"while the test suite ran, listed in `{OCCURRENCES_FILE}`. Read it "
                "before you start and again as you work: the list is long enough to "
                "lose track of."
            ),
        ]
    )
    if verification_cmd:
        lines.append(
            f"It is the list as of the start of this attempt; `{verification_cmd}` "
            "reports what remains."
        )
    return "\n".join(lines)


def render_occurrences(target: RepairTarget) -> str:
    """The occurrences of a target, one per entry, for `OCCURRENCES_FILE`."""
    lines = [
        f"# Occurrences in `{target.file}`",
        "",
        "Observed at runtime while the test suite ran, before your changes.",
        "",
    ]
    for occurrence in target.occurrences:
        detail = f"- {occurrence.describe()}"
        if occurrence.extra:
            extras = ", ".join(
                f"{k}={v!r}" for k, v in sorted(occurrence.extra.items())
            )
            detail += f" ({extras})"
        lines.append(detail)
    return "\n".join(lines) + "\n"


def render_remaining(report: InstrumentationReport) -> str:
    """Every site of a report, by file, for `PREVIOUS_REMAINING_FILE`."""
    count = len(report.occurrences)
    lines = [
        "# Sites left by the previous attempt",
        "",
        (
            f"{count} site{'s' if count != 1 else ''}, in every file, as the check "
            "reported them after the previous attempt's change."
        ),
        "",
    ]

    def position(occurrence: Occurrence) -> tuple[str, int, int]:
        span = occurrence.span
        return normalise_path(occurrence.file), span.line or -1, span.column or -1

    ordered = sorted(report.occurrences, key=position)
    for file, occurrences in groupby(ordered, key=lambda o: position(o)[0]):
        lines.append(f"## `{file}`")
        lines.append("")
        for occurrence in occurrences:
            where = f" in `{occurrence.function}`" if occurrence.function else ""
            lines.append(f"- {occurrence.describe()}{where}")
        lines.append("")
    return "\n".join(lines)


def _render_feedback(attempt: int, previous: PreviousAttempt) -> str:
    verdict = previous.verdict
    lines = [
        f"# Previous attempt (#{attempt - 1}) was rejected",
        "",
        "It has been rolled back: you start from the code as it was before it.",
        "",
    ]
    lines.extend(f"- {reason}" for reason in verdict.reasons)
    if not verdict.build.ok and verdict.build.output:
        lines.extend(
            ["", "Build output:", "", "```", verdict.build.output[-4000:], "```"]
        )
    lines.append("")
    if previous.patch:
        lines.append(f"Its change is in `{PREVIOUS_DIFF_FILE}`.")
        if previous.remaining is not None:
            lines.append(
                f"The sites the check reported after it are in "
                f"`{PREVIOUS_REMAINING_FILE}`."
            )
        lines.append(
            "Read them first. If the change is worth finishing, continue from it "
            f"(`git apply {PREVIOUS_DIFF_FILE}`); otherwise take another approach. "
            "Either way, do not end with the same result: it would be rejected again."
        )
    else:
        lines.append("It changed nothing: take another approach.")
    return "\n".join(lines)
