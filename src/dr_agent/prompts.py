"""Prompt rendering for a repair attempt."""

from __future__ import annotations

from pathlib import Path

from dr_agent.models import GateVerdict, RepairTarget

_DOCTRINE = """\
# Negative pointer offsets

C allows pointer arithmetic with negative offsets. Rust slices require non-negative
indices, so code that walks a pointer backwards cannot be converted to safe slice
indexing as written, and a naive conversion introduces runtime panics.

The repair is to stop moving a raw pointer and instead keep the original base
pointer fixed while tracking the current position as a separate integer offset.
Every access then computes a non-negative index relative to that base.

Note that an offset argument may be negative even when the resulting pointer never
precedes the base -- a cursor that alternately advances and retreats while drifting
forward overall is the common case. Such code is still in scope: the negative
*offset* is what blocks the conversion, regardless of where the pointer ends up.

## Constraints

- Work only inside the workspace named below. A copy of this project may exist
  elsewhere on the machine; it is not yours to read or change.
- Preserve observable behaviour exactly. The test suite must still pass.
- Do not change the signature of any exported (`#[no_mangle] pub extern "C"`)
  function. This crate is a library and its public API is fixed.
- Keep the change scoped to the target function. Do not restructure unrelated code,
  reformat the file, or 'improve' anything you were not asked about.
- If the base pointer is not reachable from inside the target function -- for
  instance it is only known to the caller -- stop and say so rather than inventing
  a wrapper. That case is handled elsewhere.
"""


def render_repair_prompt(
    target: RepairTarget,
    *,
    workspace: Path,
    attempt: int,
    previous: GateVerdict | None = None,
) -> str:
    """Build the instruction for one repair attempt."""
    sections = [_DOCTRINE, _render_target(target, workspace)]

    if previous is not None and previous.reasons:
        sections.append(_render_feedback(attempt, previous))

    instructions = [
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
    if (workspace / ".scripts" / "check_offsets.sh").exists():
        cmd = ".scripts/check_offsets.sh"
        if target.function:
            cmd += f" --function {target.function}"
        tools_lines.append(
            f"{cmd:<28} # Check if negative pointer offsets remain in target function"
        )

    if tools_lines:
        instructions.append(
            "## Verification Tools:\n"
            "To test your changes and verify behavior at any time, run:\n"
            "```bash\n" + "\n".join(tools_lines) + "\n```\n"
            "Iterate on your changes until tests pass and negative offsets are "
            "resolved before finishing."
        )

    sections.append("\n\n".join(instructions))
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
    lines.extend(
        [
            "",
            "Occurrences observed at runtime while the test suite ran:",
            "",
        ]
    )
    for occurrence in target.occurrences:
        detail = f"- {occurrence.span.identity()} -- offset value `{occurrence.value}`"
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
