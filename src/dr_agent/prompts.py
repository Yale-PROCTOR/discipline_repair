"""Prompt rendering for a repair attempt."""

from __future__ import annotations

from pathlib import Path

from dr_agent.models import GateVerdict, RepairTarget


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
    sections = [instructions, _render_target(target, workspace)]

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


def _render_target(target: RepairTarget, workspace: Path) -> str:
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
    lines.extend(
        [
            "",
            "Occurrences observed at runtime while the test suite ran:",
            "",
        ]
    )
    for occurrence in target.occurrences:
        detail = f"- {occurrence.describe()}"
        if occurrence.extra:
            extras = ", ".join(
                f"{k}={v!r}" for k, v in sorted(occurrence.extra.items())
            )
            detail += f" ({extras})"
        lines.append(detail)
    return "\n".join(lines)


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
