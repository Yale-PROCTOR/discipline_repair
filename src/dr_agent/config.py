from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, Field, model_validator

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

    Unknown keys are refused: the stage's `config` table is addressed to this
    stage alone, so a key it does not know is a typo or an outdated name, and
    dropping it silently would run with a setting nobody asked for.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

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

    max_attempts_per_target: int = Field(default=2, ge=1)
    """Maximum consecutive failures tolerated on one target before it is abandoned."""

    max_rounds: int = Field(default=2, ge=1)
    """Rounds over the tools, in order.  The first runs every tool; each later one
    runs again only the tools a repair accepted since their last pass may have
    changed the sites of.  A tool still in that state when the rounds run out is
    measured, not repaired, so every tool's final count is of the delivered code.
    """

    agent_timeout_s: float = Field(default=900.0, gt=0)
    build_timeout_s: float = Field(default=600.0, gt=0)

    test_timeout_s: float = Field(default=600.0, gt=0)
    """One run of the test oracle: the whole suite."""
    test_vector_timeout_s: float = Field(default=30.0, gt=0)
    """One test vector in a run of the test oracle."""

    ptr_offset_group_by: TargetScope = "file"
    """Scope of one ptr-offset attempt: every site in a file, or per function.  It
    records no causes, so "cause" groups by file.

    File level hands the agent the surrounding code, call sites included.
    """

    axm_group_by: TargetScope = "cause"
    """Scope of one axm-violation attempt: the sites of one cause (the sites with no
    located cause by file), every site in a file, or per function."""

    ptr_offset_analyzer_timeout_s: float = Field(default=900.0, gt=0)
    """Each command of a ptr-offset pass: the rewriting build, then the run."""
    ptr_offset_vector_timeout_s: float = Field(default=120.0, gt=0)
    """One test vector under ptr-offset instrumentation."""

    axm_analyzer_timeout_s: float = Field(default=900.0, gt=0)
    """Each command of an axm-violation pass: building the analyzer itself, the
    rewriting build, then the run."""
    axm_vector_timeout_s: float = Field(default=120.0, gt=0)
    """One test vector under axm-violation instrumentation."""

    replay: tuple[Path, ...] = ()
    """Recorded reports, replayed in place of every tool's instrumentation.

    Each tool replays them from the first, so this suits a run of one tool; the
    per-tool lists below replace it for their tool.
    """

    ptr_offset_replay: tuple[Path, ...] = ()
    """Recorded ptr-offset reports, replayed in place of its analyzer."""

    axm_replay: tuple[Path, ...] = ()
    """Recorded axm-violation reports, replayed in place of its analyzer."""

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

    debuginfo: bool = True
    """Build the instrumented project with debug info.

    Without it the enclosing function of an occurrence is not recovered: targets
    cannot be grouped by function, and occurrences are identified by their line.
    """

    keep_instrument_workspaces: bool = False

    workdir: Path | None = None
    """Root for the staging copy.  A temporary directory is used when unset."""

    artifacts_dir: Path | None = None
    """Where the run's evidence goes."""

    resume: bool = False
    """Continue the stopped run whose evidence is in `artifacts_dir`.

    Its accepted repairs are replayed onto the input, one checkpoint each, and what
    it knew of its targets (attempts, abandoned ones, the last rejected change) is
    carried over; the iteration it was cut short in is attempted again.  The
    evidence of both parts stays in one place.
    """

    @model_validator(mode="after")
    def _functions_need_debuginfo(self) -> RunConfig:
        for field in ("ptr_offset_group_by", "axm_group_by"):
            if getattr(self, field) == "function" and not self.debuginfo:
                raise ValueError(
                    f"{field} 'function' needs debuginfo: without it no function is "
                    "recovered and every target would be file level"
                )
        return self

    def replay_for(self, tool_name: str) -> tuple[Path, ...]:
        """The reports `tool_name` replays: its own list, else the shared one.

        Empty means the tool runs its live analyzer.
        """
        own = {
            "ptr-offset": self.ptr_offset_replay,
            "axm-violation": self.axm_replay,
        }.get(tool_name, ())
        return own or self.replay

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
