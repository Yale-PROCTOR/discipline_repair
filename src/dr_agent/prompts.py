"""Prompt rendering for a repair attempt."""

from __future__ import annotations

from pathlib import Path

from dr_agent.models import GateVerdict, RepairTarget

PROMPTS_DIR = ".prompts"
"""Where the files of one attempt live in the workspace: the prompt and what it
points to.  They exist only while the agent runs."""

PROMPT_FILE = f"{PROMPTS_DIR}/prompt.md"
OCCURRENCES_FILE = f"{PROMPTS_DIR}/occurrences.md"


def render_repair_prompt(
    target: RepairTarget,
    *,
    workspace: Path,
    attempt: int,
    instructions: str,
    verification_cmd: str | None = None,
    previous: GateVerdict | None = None,
) -> str:
    """Build the instruction for one repair attempt."""
    sections = [
        instructions,
        _render_target(target, workspace, verification_cmd=verification_cmd),
    ]

    if previous is not None and previous.reasons:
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


def _render_feedback(attempt: int, previous: GateVerdict) -> str:
    lines = [
        f"# Previous attempt (#{attempt - 1}) was rejected",
        "",
        "It has been rolled back; you are working from the original code again.",
        "",
    ]
    lines.extend(f"- {reason}" for reason in previous.reasons)
    if not previous.build.ok and previous.build.output:
        lines.extend(
            ["", "Build output:", "", "```", previous.build.output[-4000:], "```"]
        )
    return "\n".join(lines)
