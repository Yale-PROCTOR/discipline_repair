from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from dr_agent import runner as runner_mod
from dr_agent.artifacts import RunArtifacts
from dr_agent.config import RunConfig
from dr_agent.models import (
    AgentMetrics,
    AgentRun,
    BuildResult,
    GateDecision,
    GateVerdict,
    InstrumentationReport,
    IterationRecord,
    RepairTarget,
    RunResult,
    TestOutcome,
    TestResult,
)
from dr_agent.runner import _success, active_tools_for
from dr_agent.runner import test_runner_for as runner_for
from dr_agent.testrunner import NullTestRunner, TestinfraRunner
from dr_agent.tools.axm_violation.discipline import AxmViolationTool
from dr_agent.tools.ptr_offset.discipline import PtrOffsetTool


def test_active_tools_default(tmp_path: Path) -> None:
    config = RunConfig(
        rust_project=tmp_path / "in",
        output=tmp_path / "out",
    )
    artifacts = RunArtifacts(tmp_path / "artifacts")
    tools = active_tools_for(config, artifacts)
    assert len(tools) == len(config.tools)
    assert {type(tool) for tool in tools} <= {PtrOffsetTool, AxmViolationTool}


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


@pytest.mark.parametrize(
    "selected",
    [("ptr-offset",), ("axm-violation",), ("ptr-offset", "axm-violation")],
)
def test_each_tool_keeps_its_instrumentation_under_its_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, selected: tuple[str, ...]
) -> None:
    kept: dict[str, Path] = {}

    def recorder(name: str) -> Any:
        def build(*_args: Any, artifacts: Path, **_kwargs: Any) -> Any:
            kept[name] = artifacts

        return build

    monkeypatch.setattr(runner_mod, "PtrOffsetAnalyzer", recorder("ptr-offset"))
    monkeypatch.setattr(runner_mod, "AxmViolationAnalyzer", recorder("axm-violation"))
    config = RunConfig(
        rust_project=tmp_path / "in", output=tmp_path / "out", tools=selected
    )
    artifacts = RunArtifacts(tmp_path / "artifacts")

    active_tools_for(config, artifacts)

    assert kept == {name: artifacts.root / "instrument" / name for name in selected}


@pytest.mark.parametrize("debuginfo", [True, False])
def test_the_debug_info_setting_reaches_analyzers_and_check_scripts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, debuginfo: bool
) -> None:
    seen: list[bool] = []

    def build(*_args: Any, debuginfo: bool, **_kwargs: Any) -> Any:
        seen.append(debuginfo)

    monkeypatch.setattr(runner_mod, "PtrOffsetAnalyzer", build)
    monkeypatch.setattr(runner_mod, "AxmViolationAnalyzer", build)
    config = RunConfig(
        rust_project=tmp_path / "in",
        output=tmp_path / "out",
        tools=("ptr-offset", "axm-violation"),
        debuginfo=debuginfo,
    )

    tools = active_tools_for(config, RunArtifacts(tmp_path / "artifacts"))

    assert seen == [debuginfo, debuginfo]
    for tool in tools:
        assert isinstance(tool, PtrOffsetTool | AxmViolationTool)
        assert tool.debuginfo is debuginfo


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


def test_success_surfaces_tests_warnings(tmp_path: Path) -> None:
    config = RunConfig(
        rust_project=tmp_path / "in",
        output=tmp_path / "out",
        agent="fake",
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
                verdict=GateVerdict(
                    decision=GateDecision.ACCEPT,
                    build=BuildResult(ok=True, exit_code=0),
                    tests=TestResult(
                        outcome=TestOutcome.PASSED,
                        warnings=("test_vector_quality_gate: 1 warning",),
                    ),
                ),
            ),
        ),
    )
    output = _success(config, result, stage_id="discipline_repair")
    assert output.metadata.get("tests_warnings") == [
        "test_vector_quality_gate: 1 warning"
    ]


def test_the_vectors_do_not_switch_the_test_runner_on(tmp_path: Path) -> None:
    config = RunConfig(
        rust_project=tmp_path / "in",
        output=tmp_path / "out",
        test_runner="null",
        test_vectors=tmp_path / "v",
    )

    assert isinstance(runner_for(config), NullTestRunner)


def test_the_vectors_reach_testinfra(tmp_path: Path) -> None:
    config = RunConfig(
        rust_project=tmp_path / "in",
        output=tmp_path / "out",
        test_vectors=tmp_path / "v",
    )

    runner = runner_for(config)

    assert isinstance(runner, TestinfraRunner)
    assert runner._test_vectors == (tmp_path / "v").resolve()
