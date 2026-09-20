"""Tests for repair prompt rendering."""

from __future__ import annotations

from pathlib import Path

from dr_agent.models import (
    BuildResult,
    GateDecision,
    GateVerdict,
    RepairTarget,
    TestOutcome,
    TestResult,
)
from dr_agent.prompts import render_repair_prompt
from dr_agent.tools.base import Span
from dr_agent.tools.ptr_offset.discipline import PtrOffsetOccurrence


def test_render_prompt_basic(tmp_path: Path) -> None:
    target = RepairTarget(
        file=Path("src/lib.rs"),
        function="cp_block",
        occurrences=(
            PtrOffsetOccurrence(
                file=Path("src/lib.rs"),
                span=Span(line=494, column=27),
                value=-1,
                function="cp_block",
                extra={"hits": 313},
            ),
        ),
    )
    prompt = render_repair_prompt(
        target,
        workspace=tmp_path,
        attempt=1,
        instructions="# Custom Tool Instructions\n",
    )
    assert "# Custom Tool Instructions" in prompt
    assert f"Workspace: `{tmp_path}`" in prompt
    assert "Function: `cp_block`" in prompt
    assert "line=494,column=27 -- offset value `-1` (hits=313)" in prompt
    assert "## Verification Tools:" not in prompt


def test_render_prompt_with_verification_scripts(tmp_path: Path) -> None:
    scripts_dir = tmp_path / ".scripts"
    scripts_dir.mkdir()
    (scripts_dir / "run_tests.sh").touch()

    target = RepairTarget(
        file=Path("src/lib.rs"),
        function="cp_block",
        occurrences=(
            PtrOffsetOccurrence(
                file=Path("src/lib.rs"),
                span=Span(line=494, column=27),
                value=-1,
                function="cp_block",
            ),
        ),
    )
    prompt = render_repair_prompt(
        target,
        workspace=tmp_path,
        attempt=1,
        instructions="# Custom Tool Instructions\n",
        verification_cmd=".scripts/custom_check.sh --function cp_block",
    )
    assert "## Verification Tools:" in prompt
    assert ".scripts/run_tests.sh" in prompt
    assert ".scripts/custom_check.sh --function cp_block" in prompt


def test_render_prompt_with_rejection_feedback(tmp_path: Path) -> None:
    target = RepairTarget(
        file=Path("src/lib.rs"),
        function="cp_block",
        occurrences=(
            PtrOffsetOccurrence(
                file=Path("src/lib.rs"),
                span=Span(line=494, column=27),
                value=-1,
                function="cp_block",
            ),
        ),
    )
    previous = GateVerdict(
        decision=GateDecision.REJECT,
        reasons=("test suite failed: 2 test(s) failed",),
        build=BuildResult(ok=True, exit_code=0),
        tests=TestResult(outcome=TestOutcome.FAILED, failures_count=2),
    )
    prompt = render_repair_prompt(
        target,
        workspace=tmp_path,
        attempt=2,
        instructions="# Custom Tool Instructions\n",
        previous=previous,
    )
    assert "# Previous attempt (#1) was rejected" in prompt
    assert "- test suite failed: 2 test(s) failed" in prompt
