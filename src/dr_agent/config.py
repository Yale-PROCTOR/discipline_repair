from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, Field

from dr_agent.models import TargetScope

OUT_DIRNAME = "out"
PROJECT_DIRNAME = "rust"
ARTIFACTS_DIRNAME = "artifacts"
WORK_DIRNAME = "work"

AgentName = Literal["opencode", "claude-code", "claude", "antigravity", "agy", "fake"]
TestRunnerName = Literal["testinfra", "null"]


class RunLayout(NamedTuple):
    """Where one run's directories sit, as the orchestrator arranges them.

    The two outputs share `out/`; scratch is beside it, because it is not one.
    """

    project: Path
    artifacts: Path
    workdir: Path


def layout(run_dir: Path) -> RunLayout:
    out = run_dir / OUT_DIRNAME
    return RunLayout(
        project=out / PROJECT_DIRNAME,
        artifacts=out / ARTIFACTS_DIRNAME,
        workdir=run_dir / WORK_DIRNAME,
    )


class RunConfig(BaseModel):
    """Everything one repair run needs.

    Both entry points build one of these and nothing else: the CLI from its flags,
    the stage from its input envelope.
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    rust_project: Path
    """Input Rust project.  Never modified in place."""

    output: Path
    """Destination for the transformed project."""

    test_vectors: Path | None = None

    agent: AgentName = "opencode"
    """Which `AgentBinary` implementation to drive.  See `dr_agent.agents`.

    Never defaults to `fake`: a stand-in that changes nothing would leave every
    occurrence in place and the run would still report success.
    """

    model: str | None = None
    """Model to pin the agent binary to.  Its own default when unset.

    Only a model we actually passed may be reported to a caller, so this is also
    what decides whether the stage can name one.
    """

    group_by: TargetScope = "file"
    """Scope of one repair attempt: every occurrence in a file, or per function.

    File level hands the agent the surrounding code, call sites included.
    """

    max_attempts_per_target: int = Field(default=2, ge=1)
    """Maximum consecutive failures tolerated on one target before it is abandoned."""

    agent_timeout_s: float = Field(default=900.0, gt=0)
    build_timeout_s: float = Field(default=600.0, gt=0)
    test_timeout_s: float = Field(default=600.0, gt=0)

    instrument_timeout_s: float = Field(default=900.0, gt=0)
    """Covers a full instrumentation pass: a rewriting build, then the run."""

    replay: tuple[Path, ...] = ()
    """Recorded reports, replayed in place of the instrumentation tool."""

    tools: tuple[str, ...] = ("ptr-offset", "axm-violation")
    """Active discipline repair tools to run in sequence
    (e.g. 'ptr-offset', 'axm-violation').
    """

    ptr_offset_analyzer_root: Path | None = None
    """`ptr_offset_analyzer` checkout.  The vendored copy when unset."""

    axm_analyzer_root: Path | None = None
    """`axm_violation_analyzer` checkout.  The vendored copy when unset."""

    test_runner: TestRunnerName = "testinfra"
    """Which `TestRunner` implementation to use. 'testinfra' (default) or 'null'."""

    testinfra_root: Path | None = None
    """`test_infrastructure` checkout.  The vendored copy when unset."""

    keep_instrument_workspaces: bool = False

    workdir: Path | None = None
    """Root for the staging copy.  A temporary directory is used when unset."""

    artifacts_dir: Path | None = None
    """Where the run's evidence goes."""

    @classmethod
    def under(cls, run_dir: Path, **options: Any) -> RunConfig:
        """Lay a run out the way the orchestrator lays out a stage.

        `out/rust` is the deliverable, so the evidence and the staging copy sit
        outside it rather than inside.
        """
        places = layout(run_dir)
        raw: dict[str, Any] = {
            "output": places.project,
            "artifacts_dir": places.artifacts,
            "workdir": places.workdir,
            **options,
        }
        return cls.model_validate(raw)
