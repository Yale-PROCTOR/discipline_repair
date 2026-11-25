from __future__ import annotations

import json
import os
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from dr_agent import runner as runner_mod
from dr_agent.command import run_command
from dr_agent.config import RunConfig, layout
from dr_agent.models import (
    AgentMetrics,
    AgentRun,
    BuildResult,
    GateDecision,
    GateVerdict,
    InstrumentationReport,
    IterationRecord,
    RepairTarget,
    ResumedRun,
    RunResult,
    TestOutcome,
    TestResult,
    ToolResult,
)
from dr_agent.runner import (
    OUTPUT_NAME,
    Terminated,
    _report,
    _success,
    active_tools_for,
)
from dr_agent.runner import test_runner_for as runner_for
from dr_agent.testrunner import NullTestRunner, TestinfraRunner
from dr_agent.tools.axm_violation.discipline import AxmViolationTool
from dr_agent.tools.base import Occurrence
from dr_agent.tools.ptr_offset.discipline import PtrOffsetTool


def test_active_tools_default(tmp_path: Path) -> None:
    config = RunConfig(
        rust_project=tmp_path / "in",
        output=tmp_path / "out",
    )
    tools = active_tools_for(config)
    assert len(tools) == len(config.tools)
    assert {type(tool) for tool in tools} <= {PtrOffsetTool, AxmViolationTool}


def test_active_tools_both(tmp_path: Path) -> None:
    config = RunConfig(
        rust_project=tmp_path / "in",
        output=tmp_path / "out",
        tools=("ptr-offset", "axm-violation"),
    )
    tools = active_tools_for(config)
    assert len(tools) == 2
    assert isinstance(tools[0], PtrOffsetTool)
    assert isinstance(tools[1], AxmViolationTool)


def test_active_tools_axm_only(tmp_path: Path) -> None:
    config = RunConfig(
        rust_project=tmp_path / "in",
        output=tmp_path / "out",
        tools=("axm-violation",),
    )
    tools = active_tools_for(config)
    assert len(tools) == 1
    assert isinstance(tools[0], AxmViolationTool)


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

    tools = active_tools_for(config)

    assert seen == [debuginfo, debuginfo]
    for tool in tools:
        assert isinstance(tool, PtrOffsetTool | AxmViolationTool)
        assert tool.debuginfo is debuginfo


def test_each_tool_and_the_oracle_get_their_own_timeouts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, tuple[float, float]] = {}

    def recorder(name: str) -> Any:
        def build(*_args: Any, timeout_s: float, vector_timeout_s: float, **_: Any):
            seen[name] = (timeout_s, vector_timeout_s)

        return build

    monkeypatch.setattr(runner_mod, "PtrOffsetAnalyzer", recorder("ptr-offset"))
    monkeypatch.setattr(runner_mod, "AxmViolationAnalyzer", recorder("axm-violation"))
    config = RunConfig(
        rust_project=tmp_path / "in",
        output=tmp_path / "out",
        tools=("ptr-offset", "axm-violation"),
        test_timeout_s=11.0,
        test_vector_timeout_s=12.0,
        ptr_offset_analyzer_timeout_s=21.0,
        ptr_offset_vector_timeout_s=22.0,
        axm_analyzer_timeout_s=31.0,
        axm_vector_timeout_s=32.0,
    )

    active_tools_for(config)
    oracle = runner_for(config)

    assert seen == {"ptr-offset": (21.0, 22.0), "axm-violation": (31.0, 32.0)}
    assert isinstance(oracle, TestinfraRunner)
    assert (oracle._timeout_s, oracle._vector_timeout_s) == (11.0, 12.0)


def test_the_old_shared_instrument_timeout_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="instrument_timeout_s"):
        RunConfig.model_validate(
            {
                "rust_project": tmp_path / "in",
                "output": tmp_path / "out",
                "instrument_timeout_s": 900.0,
            }
        )


def test_active_tools_unknown(tmp_path: Path) -> None:
    config = RunConfig(
        rust_project=tmp_path / "in",
        output=tmp_path / "out",
        tools=("unknown-tool",),  # type: ignore[arg-type]
    )
    with pytest.raises(ValueError, match="unknown discipline repair tool"):
        active_tools_for(config)


def test_active_tools_with_replay(tmp_path: Path) -> None:
    replay_file = tmp_path / "report.json"
    replay_file.write_text('{"occurrences": []}')
    config = RunConfig(
        rust_project=tmp_path / "in",
        output=tmp_path / "out",
        replay=(replay_file,),
        tools=("ptr-offset", "axm-violation"),
    )
    tools = active_tools_for(config)
    assert len(tools) == 2
    assert isinstance(tools[0], PtrOffsetTool)
    assert isinstance(tools[1], AxmViolationTool)
    assert tools[0].report(tmp_path / "in").is_clean
    assert tools[1].report(tmp_path / "in").is_clean


def test_active_tools_replay_their_own_reports(tmp_path: Path) -> None:
    """Each tool starts its own list from the first, so a two-tool run replays."""
    ptr_file = tmp_path / "ptr.json"
    ptr_file.write_text(
        '{"occurrences": [{"file": "src/lib.rs", "span": 3, "value": -1}]}'
    )
    axm_files = [tmp_path / f"axm-{index}.json" for index in range(2)]
    axm_files[0].write_text(
        '{"occurrences": [{"file": "src/a.rs", "span": 1, "access": "write"},'
        ' {"file": "src/b.rs", "span": 2, "access": "read"}]}'
    )
    axm_files[1].write_text('{"occurrences": []}')
    config = RunConfig(
        rust_project=tmp_path / "in",
        output=tmp_path / "out",
        ptr_offset_replay=(ptr_file,),
        axm_replay=tuple(axm_files),
        tools=("ptr-offset", "axm-violation"),
    )
    ptr, axm = active_tools_for(config)
    assert len(ptr.report(tmp_path / "in").occurrences) == 1
    assert len(axm.report(tmp_path / "in").occurrences) == 2
    assert axm.report(tmp_path / "in").is_clean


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
                tool="ptr-offset",
                position=1,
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
                        cached_write_tokens=300,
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
    # Every prompt token, as the contract counts input: uncached, read, written.
    assert output.usage.input_tokens == 1700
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
                tool="ptr-offset",
                position=1,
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
                tool="ptr-offset",
                position=1,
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


def test_success_says_when_the_run_was_resumed(tmp_path: Path) -> None:
    config = RunConfig(
        rust_project=tmp_path / "in", output=tmp_path / "out", agent="fake"
    )
    fresh = RunResult(baseline=InstrumentationReport(), final=InstrumentationReport())
    output = _success(config, fresh, stage_id="discipline_repair")
    assert output.config_used["resume"] is False
    assert "resumed" not in output.metadata
    assert output.metrics["resumed_iterations"] == 0

    resumed = fresh.model_copy(
        update={
            "resumed": ResumedRun(
                iterations=7, repairs=6, interrupted=("08-interrupted",)
            )
        }
    )
    output = _success(
        config.model_copy(update={"resume": True}),
        resumed,
        stage_id="discipline_repair",
    )
    assert output.config_used["resume"] is True
    assert output.metadata["resumed"] == {
        "iterations": 7,
        "repairs": 6,
        "interrupted": ["08-interrupted"],
    }
    assert output.metrics["resumed_iterations"] == 7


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


def sigterm_once(when: threading.Event | None = None) -> threading.Thread:
    """Send this process one SIGTERM, once `when` is set (at once without one)."""

    def send() -> None:
        if when is not None:
            when.wait(10)
        os.kill(os.getpid(), signal.SIGTERM)

    sender = threading.Thread(target=send, daemon=True)
    sender.start()
    return sender


def alive(pid: int) -> bool:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError):  # gone, even mid-read
        return False
    return stat.rsplit(")", 1)[1].split()[0] not in ("Z", "X")


class TestSigterm:
    """SIGTERM unwinds a run instead of ending Python on the spot."""

    def test_it_stops_the_command_running_and_all_it_started(
        self, tmp_path: Path
    ) -> None:
        pid_file = tmp_path / "grandchild.pid"
        code = (
            "import pathlib, subprocess, sys, time\n"
            "grandchild = subprocess.Popen("
            "[sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            f"pathlib.Path({str(pid_file)!r}).write_text(str(grandchild.pid))\n"
            "time.sleep(60)\n"
        )
        started = threading.Event()

        def watch() -> None:
            while not pid_file.exists():
                time.sleep(0.01)
            started.set()

        threading.Thread(target=watch, daemon=True).start()
        sigterm_once(when=started)

        with pytest.raises(Terminated), runner_mod._terminating_on_sigterm():
            run_command([sys.executable, "-c", code], timeout_s=30)

        pid = int(pid_file.read_text())
        deadline = time.monotonic() + 5
        while alive(pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not alive(pid)

    def test_the_previous_handler_comes_back(self) -> None:
        before = signal.getsignal(signal.SIGTERM)
        with runner_mod._terminating_on_sigterm():
            assert signal.getsignal(signal.SIGTERM) is not before
        assert signal.getsignal(signal.SIGTERM) is before

    def test_a_second_one_does_not_interrupt_the_unwinding(self) -> None:
        cleaned_up = False
        with pytest.raises(Terminated), runner_mod._terminating_on_sigterm():
            try:
                sigterm_once().join()
                time.sleep(5)
            finally:
                sigterm_once().join()
                time.sleep(0.1)
                cleaned_up = True
        assert cleaned_up

    @pytest.mark.parametrize("no_fail", [False, True])
    def test_a_stopped_run_still_leaves_a_failure_envelope(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_fail: bool
    ) -> None:
        def stopped(*_: Any, **__: Any) -> RunResult:
            sigterm_once().join()
            time.sleep(5)
            raise AssertionError("not stopped")

        monkeypatch.setattr(runner_mod, "run", stopped)
        config = RunConfig.under(
            tmp_path / "run", rust_project=tmp_path / "in", agent="fake"
        )

        before = signal.getsignal(signal.SIGTERM)

        output = runner_mod.execute(
            config, stage_id="discipline_repair", no_fail=no_fail
        )

        assert output.status == "failure"
        envelope = json.loads(
            (layout(tmp_path / "run").artifacts / OUTPUT_NAME).read_text(
                encoding="utf-8"
            )
        )
        assert envelope["status"] == "failure"
        assert "Terminated: received SIGTERM" in json.dumps(envelope)
        assert signal.getsignal(signal.SIGTERM) is before


def _sites(count: int) -> InstrumentationReport:
    return InstrumentationReport(
        occurrences=tuple(
            Occurrence.model_validate({"file": "src/lib.rs", "span": line})
            for line in range(1, count + 1)
        )
    )


def _two_tools() -> RunResult:
    """A ptr-offset tool that repaired 2 sites, then an axm one that left 1 of 3."""
    target = RepairTarget(file=Path("src/lib.rs"), function=None, occurrences=())
    return RunResult(
        baseline=_sites(5),
        final=_sites(1),
        unrepaired=("src/lib.rs::<file>",),
        tools=(
            ToolResult(
                tool="ptr-offset", position=1, baseline=_sites(2), final=_sites(0)
            ),
            ToolResult(
                tool="axm-violation",
                position=2,
                baseline=_sites(3),
                final=_sites(1),
                unrepaired=("src/lib.rs::<file>",),
            ),
        ),
        iterations=(
            IterationRecord(
                index=1,
                tool="ptr-offset",
                position=1,
                target=target,
                verdict=GateVerdict(
                    decision=GateDecision.ACCEPT,
                    build=BuildResult(ok=True, exit_code=0),
                    tests=TestResult(outcome=TestOutcome.PASSED),
                ),
            ),
            IterationRecord(
                index=1,
                tool="axm-violation",
                position=2,
                target=target,
                verdict=GateVerdict(
                    decision=GateDecision.REJECT,
                    build=BuildResult(ok=False, exit_code=1),
                    tests=TestResult(outcome=TestOutcome.PASSED),
                    reasons=("build failed (exit 1)",),
                ),
            ),
        ),
    )


def test_success_counts_each_tool_apart(tmp_path: Path) -> None:
    config = RunConfig(
        rust_project=tmp_path / "in", output=tmp_path / "out", agent="fake"
    )
    output = _success(config, _two_tools(), stage_id="discipline_repair")
    assert output.metrics["baseline_occurrences"] == 5
    assert output.metrics["remaining_occurrences"] == 1
    assert output.metrics["occurrences_by_tool"] == {
        "ptr-offset": {"baseline": 2, "remaining": 0},
        "axm-violation": {"baseline": 3, "remaining": 1},
    }


def test_the_report_has_a_block_per_tool(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("INFO", logger="dr_agent.runner"):
        _report(_two_tools())
    assert (
        "[01-ptr-offset]\n"
        "baseline occurrences: 2\n"
        "remaining occurrences: 0\n"
        "iterations: 1\n"
        "  1. src/lib.rs::<file>: accepted\n"
        "\n"
        "[02-axm-violation]\n"
        "baseline occurrences: 3\n"
        "remaining occurrences: 1\n"
        "iterations: 1\n"
        "  1. src/lib.rs::<file>: rejected: build failed (exit 1)\n"
        "unrepaired targets: src/lib.rs::<file>\n"
    ) in caplog.text


def _with_tokens(metrics: AgentMetrics) -> RunResult:
    result = _two_tools()
    first, *rest = result.iterations
    agent = AgentRun(binary="claude", exit_code=0, metrics=metrics)
    first = first.model_copy(update={"agent": agent})
    return result.model_copy(update={"iterations": (first, *rest)})


def test_the_token_line_adds_up(caplog: pytest.LogCaptureFixture) -> None:
    """The total counts the cached input; its parts are there to add up to it."""
    with caplog.at_level("INFO", logger="dr_agent.runner"):
        _report(
            _with_tokens(
                AgentMetrics(
                    total_tokens=962680,
                    input_tokens=92,
                    cached_read_tokens=840026,
                    cached_write_tokens=101554,
                    output_tokens=21008,
                )
            )
        )
    assert (
        "tokens: total=962680 "
        "(in=92, cache read=840026, cache write=101554, out=21008)\n"
    ) in caplog.text


def test_an_unmeasured_cache_count_is_left_out(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level("INFO", logger="dr_agent.runner"):
        _report(
            _with_tokens(
                AgentMetrics(
                    total_tokens=1300,
                    input_tokens=1000,
                    cached_read_tokens=100,
                    output_tokens=200,
                )
            )
        )
    assert "tokens: total=1300 (in=1000, cache read=100, out=200)\n" in caplog.text


def _three_passes() -> RunResult:
    """ptr-offset repaired, axm repaired and so changed ptr-offset's code; the
    rounds ran out, so ptr-offset was measured again, not repaired."""
    return RunResult(
        baseline=_sites(5),
        final=_sites(1),
        tools=(
            ToolResult(
                tool="ptr-offset", position=1, baseline=_sites(2), final=_sites(0)
            ),
            ToolResult(
                tool="axm-violation", position=2, baseline=_sites(3), final=_sites(0)
            ),
            ToolResult(
                tool="ptr-offset",
                position=3,
                baseline=_sites(1),
                final=_sites(1),
                measured_only=True,
            ),
        ),
    )


def test_a_tools_counts_are_its_first_baseline_and_its_last_pass(
    tmp_path: Path,
) -> None:
    config = RunConfig(
        rust_project=tmp_path / "in", output=tmp_path / "out", agent="fake"
    )
    output = _success(config, _three_passes(), stage_id="discipline_repair")
    assert output.metrics["occurrences_by_tool"] == {
        "ptr-offset": {"baseline": 2, "remaining": 1},
        "axm-violation": {"baseline": 3, "remaining": 0},
    }
    assert output.metrics["passes"] == 3
    assert output.config_used["max_rounds"] == 2


def test_the_report_says_a_pass_only_measured(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level("INFO", logger="dr_agent.runner"):
        _report(_three_passes())
    assert (
        "[03-ptr-offset]\n"
        "measured only: no round left to repair it\n"
        "baseline occurrences: 1\n"
        "remaining occurrences: 1\n"
        "iterations: 0\n"
    ) in caplog.text
