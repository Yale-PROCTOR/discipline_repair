from __future__ import annotations

from pathlib import Path

from dr_agent.command import run_command
from dr_agent.models import BuildResult


def build(project: Path, *, timeout_s: float = 600.0) -> BuildResult:
    """Compile `project` and report whether it succeeded."""
    result = run_command(["cargo", "build"], cwd=project, timeout_s=timeout_s)
    return BuildResult(
        ok=result.ok,
        exit_code=result.exit_code,
        output=result.output,
    )
