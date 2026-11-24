"""Rebuilding a stopped run from the evidence it left."""

from __future__ import annotations

from pathlib import Path

import pytest

from dr_agent import project as project_ops
from dr_agent.artifacts import RunArtifacts
from dr_agent.instrument import ReplayInstrumentation
from dr_agent.models import (
    BuildResult,
    GateDecision,
    GateVerdict,
    InstrumentationReport,
    IterationTarget,
    TestOutcome,
    TestResult,
)
from dr_agent.resume import Resumed, ResumeError, resume
from dr_agent.tools.axm_violation.discipline import AxmViolationTool


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    project = tmp_path / "rust"
    (project / "src").mkdir(parents=True)
    (project / "src" / "lib.rs").write_text("// original\n")
    assert project_ops.init_checkpoint(project)
    return project


PASS = "iterations/01-axm-violation"
TARGET = IterationTarget(
    tool="axm-violation",
    label="write in src/lib.rs: `a = b;`",
    title="write at src/lib.rs:30:5: `a = b;`",
    attempt=1,
)


def _iteration(
    artifacts: RunArtifacts,
    where: str,
    decision: GateDecision,
    *,
    patch: str = "",
) -> None:
    verdict = GateVerdict(
        decision=decision,
        build=BuildResult(ok=True, exit_code=0),
        tests=TestResult(outcome=TestOutcome.PASSED),
    )
    artifacts.write_model(f"{where}/verdict.json", verdict)
    artifacts.write_model(f"{where}/before.json", InstrumentationReport())
    artifacts.write_model(f"{where}/target.json", TARGET)
    if patch:
        artifacts.write(f"{where}/attempt.diff", patch)


def _tool() -> AxmViolationTool:
    return AxmViolationTool(ReplayInstrumentation([InstrumentationReport()]))


def _resume(workspace: Path, artifacts: RunArtifacts) -> Resumed:
    return resume(
        workspace, artifacts, tools=[_tool()], max_attempts=2, repair_message="repair "
    )


def test_a_pass_continues_its_numbering_and_remembers_its_rejections(
    workspace: Path, tmp_path: Path
) -> None:
    artifacts = RunArtifacts(tmp_path / "artifacts")
    artifacts.write_model(f"{PASS}/baseline/baseline.json", InstrumentationReport())
    _iteration(artifacts, f"{PASS}/01", GateDecision.REJECT)
    resumed = _resume(workspace, artifacts)
    assert resumed.ledgers["axm-violation"].failures == {TARGET.label: 1}
    recorded = resumed.passes[1]
    assert (recorded.tool, recorded.attempts, recorded.final) == (
        "axm-violation",
        1,
        None,
    )
    assert resumed.iterations == 1
    assert resumed.repairs == 0


def test_an_accepted_change_that_no_longer_applies_stops_the_resume(
    workspace: Path, tmp_path: Path
) -> None:
    artifacts = RunArtifacts(tmp_path / "artifacts")
    patch = (
        "diff --git a/src/lib.rs b/src/lib.rs\n"
        "--- a/src/lib.rs\n+++ b/src/lib.rs\n"
        "@@ -1 +1 @@\n-// something else\n+// repaired\n"
    )
    _iteration(artifacts, f"{PASS}/01", GateDecision.ACCEPT, patch=patch)
    with pytest.raises(ResumeError, match="does not apply"):
        _resume(workspace, artifacts)


def test_a_run_with_its_iterations_side_by_side_is_refused(
    workspace: Path, tmp_path: Path
) -> None:
    """Recorded before dr-agent kept them by pass: it starts again instead."""
    artifacts = RunArtifacts(tmp_path / "artifacts")
    _iteration(artifacts, "iterations/01", GateDecision.REJECT)
    with pytest.raises(ResumeError, match="run it again from the start"):
        _resume(workspace, artifacts)


def test_a_pass_of_a_tool_not_run_now_is_refused(
    workspace: Path, tmp_path: Path
) -> None:
    artifacts = RunArtifacts(tmp_path / "artifacts")
    _iteration(artifacts, "iterations/01-ptr-offset/01", GateDecision.REJECT)
    with pytest.raises(ResumeError, match="not of the tools run now"):
        _resume(workspace, artifacts)


def test_an_attempt_that_does_not_name_its_target_is_refused(
    workspace: Path, tmp_path: Path
) -> None:
    artifacts = RunArtifacts(tmp_path / "artifacts")
    _iteration(artifacts, f"{PASS}/01", GateDecision.REJECT)
    artifacts.path(f"{PASS}/01/target.json").unlink()
    with pytest.raises(ResumeError, match="does not name its target"):
        _resume(workspace, artifacts)
