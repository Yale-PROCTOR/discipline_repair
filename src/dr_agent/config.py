from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class RunConfig(BaseModel):
    """Everything one repair run needs.

    Both entry points build one of these and nothing else: the CLI from its flags,
    the stage from its input envelope.
    """

    model_config = ConfigDict(frozen=True)

    rust_project: Path
    """Input Rust project.  Never modified in place."""

    output: Path
    """Destination for the transformed project."""

    test_package: Path | None = None
    c_project: Path | None = None

    agent_binary: str = "fake"
    """Which `AgentBinary` implementation to drive.  See `dr_agent.agents`."""

    agent_provider: str | None = None
    """Who serves `agent_model`.  The binary's own name when unset."""

    agent_model: str | None = None
    """Model to pin the agent binary to.  Its own default when unset.

    Only a model we actually passed may be reported to a caller, so this is also
    what decides whether the stage can name one.
    """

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

    replay: tuple[Path, ...] = ()
    """Recorded reports, replayed in place of the instrumentation tool."""

    analyzer_root: Path | None = None
    """`ptr_offset_analyzer` checkout.  The vendored copy when unset."""

    instrument_run: tuple[str, ...] = ()
    """Command exercising the instrumented project.

    The analyzer's own default is used when this is empty.
    """

    keep_instrument_workspaces: bool = False

    workdir: Path | None = None
    """Root for the staging copy.  A temporary directory is used when unset."""

    artifacts_dir: Path | None = None
    """Where the run's evidence goes.  `<output>/.dr_agent` when unset."""
