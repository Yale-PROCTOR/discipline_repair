from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class RunConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    rust_project: Path
    """Input Rust project.  Never modified in place."""

    output: Path
    """Destination for the transformed project."""

    test_package: Path | None = None
    c_project: Path | None = None

    agent_binary: str = "fake"
    """Which `AgentBinary` implementation to drive.  See `dr_agent.agents`."""

    max_iterations: int = Field(default=6, ge=1)
    """Total repair attempts across all targets."""

    max_attempts_per_target: int = Field(default=2, ge=1)
    """Consecutive failures tolerated on one target before it is abandoned.

    Abandoning a target rather than exhausting the whole budget on it keeps partial
    progress useful: other targets still get their turn.
    """

    agent_timeout_s: float = Field(default=900.0, gt=0)
    build_timeout_s: float = Field(default=600.0, gt=0)
    test_timeout_s: float = Field(default=600.0, gt=0)

    instrument_timeout_s: float = Field(default=900.0, gt=0)
    """Covers a full instrumentation pass: a rewriting build, then the run."""
