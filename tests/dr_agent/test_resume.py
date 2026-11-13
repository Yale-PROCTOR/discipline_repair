"""Rebuilding a stopped run from the evidence it left."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from dr_agent import project as project_ops
from dr_agent.artifacts import RunArtifacts
from dr_agent.instrument import ReplayInstrumentation
from dr_agent.models import (
    BuildResult,
    GateDecision,
    GateVerdict,
    InstrumentationReport,
    TestOutcome,
    TestResult,
)
from dr_agent.resume import ResumeError, resume
from dr_agent.tools.axm_violation.discipline import AxmViolationTool


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    project = tmp_path / "rust"
    (project / "src").mkdir(parents=True)
    (project / "src" / "lib.rs").write_text("// original\n")
    assert project_ops.init_checkpoint(project)
    return project


def _iteration(
    artifacts: RunArtifacts,
    index: str,
    decision: GateDecision,
    *,
    sites: Mapping[str, Any],
    patch: str = "",
) -> None:
    verdict = GateVerdict(
        decision=decision,
        build=BuildResult(ok=True, exit_code=0),
        tests=TestResult(outcome=TestOutcome.PASSED),
    )
    artifacts.write_model(f"iterations/{index}/verdict.json", verdict)
    artifacts.write_model(f"iterations/{index}/before.json", InstrumentationReport())
    artifacts.write(f"iterations/{index}/sites.json", json.dumps(sites))
    if patch:
        artifacts.write(f"iterations/{index}/attempt.diff", patch)


def _tool() -> AxmViolationTool:
    return AxmViolationTool(ReplayInstrumentation([InstrumentationReport()]))


CAUSES: dict[str, Any] = {
    "causes": [
        {
            "cause": "write at src/lib.rs:30:5: `a = b;`",
            "id": "write in src/lib.rs: `a = b;`",
        }
    ],
    "target": {"causes": ["write at src/lib.rs:30:5: `a = b;`"], "file": "src/lib.rs"},
}


def test_a_run_from_before_targets_were_recorded_names_them_by_cause_id(
    workspace: Path, tmp_path: Path
) -> None:
    """Its sites file names the target's causes; the cause index identifies them."""
    artifacts = RunArtifacts(tmp_path / "artifacts")
    _iteration(artifacts, "01", GateDecision.REJECT, sites=CAUSES)
    resumed = resume(
        workspace, artifacts, tools=[_tool()], max_attempts=2, repair_message="repair "
    )
    ledger = resumed.tools["axm-violation"].ledger
    assert ledger.failures == {"write in src/lib.rs: `a = b;`": 1}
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
    _iteration(artifacts, "01", GateDecision.ACCEPT, sites=CAUSES, patch=patch)
    with pytest.raises(ResumeError, match="does not apply"):
        resume(
            workspace,
            artifacts,
            tools=[_tool()],
            max_attempts=2,
            repair_message="repair ",
        )
