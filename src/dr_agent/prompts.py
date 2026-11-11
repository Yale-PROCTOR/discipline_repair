"""Prompt rendering for a repair attempt."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dr_agent.models import GateVerdict, InstrumentationReport, RepairTarget
from dr_agent.tools.base import Occurrence, normalise_path

PROMPTS_DIR = ".prompts"
"""Where the files of one attempt live in the workspace: the prompt and what it
points to.  They exist only while the agent runs."""

PROMPT_FILE = f"{PROMPTS_DIR}/prompt.md"
OCCURRENCES_FILE = f"{PROMPTS_DIR}/occurrences.json"
PREVIOUS_DIFF_FILE = f"{PROMPTS_DIR}/previous/attempt.diff"
PREVIOUS_REMAINING_FILE = f"{PROMPTS_DIR}/previous/remaining.json"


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
                f"while the test suite ran, in `{OCCURRENCES_FILE}`: `sites` holds "
                "each one with what the analysis recorded there and, when it "
                "records causes, `causes` indexes the sites by cause, the cause that "
                "is the only one of the most sites first. A site goes away once "
                "every cause of it is fixed. Query the file with a script (Python's "
                "`json` module) rather than reading it whole: it can be long."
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
    """The occurrences of a target, for `OCCURRENCES_FILE`."""
    header: dict[str, Any] = {"file": normalise_path(target.file)}
    if target.function is not None:
        header["function"] = target.function
    header["observed"] = "at runtime, while the test suite ran, before your changes"
    return _occurrences_document(target.occurrences, header)


def render_remaining(report: InstrumentationReport) -> str:
    """Every site of a report, in every file, for `PREVIOUS_REMAINING_FILE`."""
    header = {"observed": "by the check, after the previous attempt's change"}
    return _occurrences_document(report.occurrences, header)


def _occurrences_document(
    occurrences: Iterable[Occurrence], header: dict[str, Any]
) -> str:
    """`header`, the sites in file and position order, and their cause index."""

    def position(occurrence: Occurrence) -> tuple[str, int, int, str]:
        span = occurrence.span
        return (
            normalise_path(occurrence.file),
            span.line if span.line is not None else -1,
            span.column if span.column is not None else -1,
            span.identity(),
        )

    sites = sorted(occurrences, key=position)
    document: dict[str, Any] = {
        **header,
        "count": len(sites),
        "sites": [site.record() for site in sites],
    }
    causes = cause_index(sites)
    if causes:
        document["causes"] = causes
    return json.dumps(document, indent=2) + "\n"


def cause_index(occurrences: Iterable[Occurrence]) -> list[dict[str, Any]]:
    """The sites by cause, the cause that is the only one of the most sites first.

    `only_cause_of` counts the sites fixing that cause alone would remove, as far
    as the tool listed their causes: a site with unlisted causes is not counted.
    """
    sites: dict[str, list[str]] = {}
    only: Counter[str] = Counter()
    for occurrence in occurrences:
        keys = occurrence.causes_of()
        for key in keys:
            sites.setdefault(key, []).append(occurrence.location())
        if len(keys) == 1 and not occurrence.has_unlisted_causes():
            only[keys[0]] += 1
    ordered = sorted(sites, key=lambda key: (-only[key], -len(sites[key]), key))
    return [
        {"cause": key, "only_cause_of": only[key], "sites": sites[key]}
        for key in ordered
    ]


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
