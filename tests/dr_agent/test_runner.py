from __future__ import annotations

from pathlib import Path

import pytest

from dr_agent.artifacts import RunArtifacts
from dr_agent.config import RunConfig
from dr_agent.models import (
    AgentMetrics,
    AgentRun,
    InstrumentationReport,
    IterationRecord,
    RepairTarget,
    RunResult,
)
from dr_agent.runner import _success, active_tools_for
from dr_agent.tools.axm_violation.discipline import AxmViolationTool
from dr_agent.tools.ptr_offset.discipline import PtrOffsetTool


def test_active_tools_default(tmp_path: Path) -> None:
    config = RunConfig(
        rust_project=tmp_path / "in",
        output=tmp_path / "out",
    )
    artifacts = RunArtifacts(tmp_path / "artifacts")
    tools = active_tools_for(config, artifacts)
    assert len(tools) == 1
    assert isinstance(tools[0], PtrOffsetTool)


def test_active_tools_both(tmp_path: Path) -> None:
    config = RunConfig(
        rust_project=tmp_path / "in",
        output=tmp_path / "out",
        tools=("ptr-offset", "axm-violation"),
    )
    artifacts = RunArtifacts(tmp_path / "artifacts")
    tools = active_tools_for(config, artifacts)
    assert len(tools) == 2
    assert isinstance(tools[0], PtrOffsetTool)
    assert isinstance(tools[1], AxmViolationTool)


def test_active_tools_axm_only(tmp_path: Path) -> None:
    config = RunConfig(
        rust_project=tmp_path / "in",
        output=tmp_path / "out",
        tools=("axm-violation",),
    )
    artifacts = RunArtifacts(tmp_path / "artifacts")
    tools = active_tools_for(config, artifacts)
    assert len(tools) == 1
    assert isinstance(tools[0], AxmViolationTool)


def test_active_tools_unknown(tmp_path: Path) -> None:
    config = RunConfig(
        rust_project=tmp_path / "in",
        output=tmp_path / "out",
        tools=("unknown-tool",),  # type: ignore[arg-type]
    )
    artifacts = RunArtifacts(tmp_path / "artifacts")
    with pytest.raises(ValueError, match="unknown discipline repair tool"):
        active_tools_for(config, artifacts)


def test_active_tools_with_replay(tmp_path: Path) -> None:
    replay_file = tmp_path / "report.json"
    replay_file.write_text('{"occurrences": []}')
    config = RunConfig(
        rust_project=tmp_path / "in",
        output=tmp_path / "out",
        replay=(replay_file,),
        tools=("ptr-offset", "axm-violation"),
    )
    artifacts = RunArtifacts(tmp_path / "artifacts")
    tools = active_tools_for(config, artifacts)
    assert len(tools) == 2
    assert isinstance(tools[0], PtrOffsetTool)
    assert isinstance(tools[1], AxmViolationTool)
    assert tools[0].report(tmp_path / "in").is_clean
    assert tools[1].report(tmp_path / "in").is_clean


def test_success_extracts_usage_telemetry(tmp_path: Path) -> None:
    config = RunConfig(
        rust_project=tmp_path / "in",
        output=tmp_path / "out",
        agent="opencode",
        model="test-model",
    )
    result = RunResult(
        baseline=InstrumentationReport(),
        final=InstrumentationReport(),
        iterations=(
            IterationRecord(
                index=1,
                target=RepairTarget(
                    file=Path("src/lib.rs"),
                    function=None,
                    occurrences=(),
                ),
                agent=AgentRun(
                    binary="opencode",
                    exit_code=0,
                    metrics=AgentMetrics(
                        agent_steps_count=5,
                        tool_calls_count=2,
                        input_tokens=1000,
                        cached_read_tokens=400,
                        output_tokens=200,
                        reasoning_tokens=50,
                        cost_usd=0.015,
                    ),
                ),
            ),
        ),
    )
    output = _success(config, result, stage_id="discipline_repair")
    assert output.usage is not None
    assert output.usage.calls == 5
    assert output.usage.input_tokens == 1000
    assert output.usage.cached_input_tokens == 400
    assert output.usage.output_tokens == 200
    assert output.usage.reasoning_tokens == 50
    assert output.usage.cost_usd == 0.015


def test_success_extracts_tool_calls_fallback_for_calls(tmp_path: Path) -> None:
    config = RunConfig(
        rust_project=tmp_path / "in",
        output=tmp_path / "out",
        agent="opencode",
    )
    result = RunResult(
        baseline=InstrumentationReport(),
        final=InstrumentationReport(),
        iterations=(
            IterationRecord(
                index=1,
                target=RepairTarget(
                    file=Path("src/lib.rs"),
                    function=None,
                    occurrences=(),
                ),
                agent=AgentRun(
                    binary="opencode",
                    exit_code=0,
                    metrics=AgentMetrics(
                        agent_steps_count=0,
                        tool_calls_count=3,
                        input_tokens=500,
                        output_tokens=100,
                    ),
                ),
            ),
        ),
    )
    output = _success(config, result, stage_id="discipline_repair")
    assert output.usage is not None
    assert output.usage.calls == 3
