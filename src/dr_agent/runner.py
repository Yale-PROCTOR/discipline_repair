"""Assembling one run from its configuration and executing it."""

from __future__ import annotations

import logging
import signal
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import FrameType
from typing import Any

from dr_agent import project as project_ops
from dr_agent.agents.registry import get_agent
from dr_agent.artifacts import (
    LOG_NAME,
    RunArtifacts,
    redirect_streams,
    setup_logging,
)
from dr_agent.command import TimeBudgetExceeded
from dr_agent.config import RunConfig
from dr_agent.envelope import ModelInfo, OutputDestinations, StageOutput, UsageSummary
from dr_agent.instrument import ReplayInstrumentation
from dr_agent.loop import run_repair
from dr_agent.models import RunResult
from dr_agent.testrunner import NullTestRunner, TestinfraRunner, TestRunner
from dr_agent.tools.axm_violation.analyzer import AxmViolationAnalyzer
from dr_agent.tools.axm_violation.discipline import (
    AxmViolationOccurrence,
    AxmViolationTool,
)
from dr_agent.tools.base import DisciplineTool, Instrumentation
from dr_agent.tools.ptr_offset.analyzer import PtrOffsetAnalyzer
from dr_agent.tools.ptr_offset.discipline import PtrOffsetOccurrence, PtrOffsetTool

logger = logging.getLogger(__name__)

STAGE_ID = "discipline_repair"
STAGE_VERSION = "0.1.0"

OUTPUT_NAME = "stage_output.json"
"""The outcome, left in the artifacts directory however the run was asked for."""


def execute(
    config: RunConfig,
    *,
    stage_id: str,
    no_fail: bool = False,
    deadline: float | None = None,
) -> StageOutput:
    """Run `config` and describe what happened.

    Nothing reaches the console, so this description and the exit code derived
    from it are the whole report.
    """
    artifacts = RunArtifacts(evidence_dir(config))

    with redirect_streams(artifacts.log), _terminating_on_sigterm():
        setup_logging(level=logging.DEBUG)
        try:
            output = _success(
                config, run(config, artifacts, deadline=deadline), stage_id=stage_id
            )
        except TimeBudgetExceeded:
            reason = "time budget exhausted without a recoverable accepted repair"
            logger.info(reason)
            output = StageOutput(
                status="skipped",
                stage_id=stage_id,
                stage_version=STAGE_VERSION,
                logs=(LOG_NAME,),
                metadata={"stop_reason": "time_budget", "skip_reason": reason},
            )
        except Exception as error:
            logger.exception("the run failed")
            output = failure(
                stage_id, f"{type(error).__name__}: {error}", no_fail=no_fail
            )
        except Terminated as error:
            logger.warning("the run was stopped: %s", error)
            output = failure(stage_id, f"{type(error).__name__}: {error}")
        finally:
            if config.workdir is not None:
                project_ops.clean_workdir(config.workdir, preserve=artifacts.root)

        output.write(artifacts.path(OUTPUT_NAME))
        return output


class Terminated(BaseException):
    """The run was asked to stop, by SIGTERM.

    A `BaseException`, as `KeyboardInterrupt` is, so that no `except Exception`
    on the way out (a best-effort cleanup, a retry) can swallow it.
    """


@contextmanager
def _terminating_on_sigterm() -> Iterator[None]:
    """Turn SIGTERM into `Terminated` for as long as the run lasts.

    By default SIGTERM ends Python at once, skipping every `finally`: the command
    running at the time is left behind with its whole process group, the
    workspace and the scratch directory stay, and no envelope is written. As an
    exception, it unwinds the run like any failure: `run_command` kills the
    group, the cleanups run, and the envelope says the run was stopped.

    One SIGTERM is enough; more while unwinding are ignored, and SIGKILL is the
    way to force it. Signals only reach the main thread, so elsewhere this
    changes nothing.
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    stopping = False

    def stop(signum: int, _frame: FrameType | None) -> None:
        nonlocal stopping
        if stopping:
            return
        stopping = True
        raise Terminated(f"received {signal.Signals(signum).name}")

    previous = signal.signal(signal.SIGTERM, stop)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def run(
    config: RunConfig, artifacts: RunArtifacts, *, deadline: float | None = None
) -> RunResult:
    """Repair `config.rust_project`, delivering the result to `config.output`."""
    artifacts.write_model("config.json", config)

    result = run_repair(
        config,
        tools=active_tools_for(config),
        agent=get_agent(config.agent, config.model),
        tests=test_runner_for(config),
        artifacts=artifacts,
        deadline=deadline,
    )

    artifacts.write_model("report.json", result)
    _report(result)
    return result


def active_tools_for(config: RunConfig) -> tuple[DisciplineTool, ...]:
    """Return the sequential suite of discipline repair tools active for the run."""
    tools: list[DisciplineTool] = []
    for tool_name in config.tools:
        instrumentation: Instrumentation
        replay = config.replay_for(tool_name)
        if tool_name == "ptr-offset":
            if replay:
                instrumentation = ReplayInstrumentation.from_files(
                    replay, PtrOffsetOccurrence
                )
            else:
                instrumentation = PtrOffsetAnalyzer(
                    config.ptr_offset_analyzer_root,
                    testinfra_root=config.testinfra_root,
                    test_vectors=config.test_vectors,
                    timeout_s=config.ptr_offset_analyzer_timeout_s,
                    vector_timeout_s=config.ptr_offset_vector_timeout_s,
                    debuginfo=config.debuginfo,
                )
            tools.append(
                PtrOffsetTool(
                    instrumentation,
                    debuginfo=config.debuginfo,
                    scope=config.ptr_offset_group_by,
                )
            )
        elif tool_name == "axm-violation":
            if replay:
                instrumentation = ReplayInstrumentation.from_files(
                    replay, AxmViolationOccurrence
                )
            else:
                instrumentation = AxmViolationAnalyzer(
                    config.axm_analyzer_root,
                    testinfra_root=config.testinfra_root,
                    test_vectors=config.test_vectors,
                    timeout_s=config.axm_analyzer_timeout_s,
                    vector_timeout_s=config.axm_vector_timeout_s,
                    debuginfo=config.debuginfo,
                )
            tools.append(
                AxmViolationTool(
                    instrumentation,
                    debuginfo=config.debuginfo,
                    scope=config.axm_group_by,
                )
            )
        else:
            raise ValueError(f"unknown discipline repair tool: {tool_name!r}")
    return tuple(tools)


def test_runner_for(config: RunConfig) -> TestRunner:
    if config.test_runner == "testinfra":
        return TestinfraRunner(
            root=config.testinfra_root,
            test_vectors=config.test_vectors,
            timeout_s=config.test_timeout_s,
            vector_timeout_s=config.test_vector_timeout_s,
        )
    return NullTestRunner()


def evidence_dir(config: RunConfig) -> Path:
    """Where the run writes what explains it, never inside the delivered project."""
    return config.artifacts_dir or config.output.parent / "artifacts"


def failure(stage_id: str, error: str, *, no_fail: bool = False) -> StageOutput:
    """A run that could not finish.  The reason is all the caller gets."""
    return StageOutput(
        status="skipped" if no_fail else "failure",
        stage_id=stage_id,
        stage_version=STAGE_VERSION,
        metadata={"no_fail": True, "skip_reason": error} if no_fail else {},
        error=None if no_fail else error,
    )


def _success(config: RunConfig, result: RunResult, *, stage_id: str) -> StageOutput:
    """A completed run, whatever it managed to repair.

    Occurrences left behind are reported rather than treated as a failure: the
    output project builds, and a partial repair is still worth passing on.
    """
    remaining = None if result.unmeasured_tools else len(result.final.occurrences)
    if result.time_budget_exhausted:
        logger.info("time budget exhausted; published the accepted repairs")
    if remaining is None:
        logger.info("final measurements unavailable for %s", result.unmeasured_tools)
    else:
        logger.info(
            "%s: %d occurrence(s) remain",
            "repaired" if result.repaired_all else "incomplete",
            remaining,
        )
    cum = result.cumulative_metrics
    usage = (
        UsageSummary(
            calls=cum.get("agent_steps_count") or cum.get("tool_calls_count", 0),
            # The contract counts every prompt token as input, the cached ones
            # among them; the agents count the cached ones apart.
            input_tokens=cum.get("input_tokens", 0)
            + cum.get("cached_read_tokens", 0)
            + cum.get("cached_write_tokens", 0),
            cached_input_tokens=cum.get("cached_read_tokens", 0),
            output_tokens=cum.get("output_tokens", 0),
            reasoning_tokens=cum.get("reasoning_tokens"),
            cost_usd=cum.get("cost_usd") if cum.get("cost_usd", 0.0) > 0 else None,
        )
        if config.agent != "fake"
        else None
    )
    metadata = _metadata(config)
    tests_warnings: list[str] = []
    for it in result.iterations:
        if it.verdict and it.verdict.tests and it.verdict.tests.warnings:
            for w in it.verdict.tests.warnings:
                if w not in tests_warnings:
                    tests_warnings.append(w)
    if tests_warnings:
        metadata["tests_warnings"] = tests_warnings
    if result.resumed is not None:
        metadata["resumed"] = result.resumed.model_dump(mode="json")
    if result.time_budget_exhausted:
        metadata["stop_reason"] = "time_budget"
    if result.unmeasured_tools:
        metadata["unmeasured_tools"] = list(result.unmeasured_tools)
    counts = _occurrences_by_tool(result)
    baseline = (
        None
        if any(tool["baseline"] is None for tool in counts.values())
        else len(result.baseline.occurrences)
    )

    return StageOutput(
        status="success",
        stage_id=stage_id,
        stage_version=STAGE_VERSION,
        outputs=OutputDestinations(
            rust_project=config.output,
            artifacts_dir=evidence_dir(config),
        ),
        config_used={
            "agent": config.agent,
            "model": config.model,
            "max_attempts_per_target": config.max_attempts_per_target,
            "max_rounds": config.max_rounds,
            "resume": config.resume,
        },
        models=_models(config),
        usage=usage,
        metrics={
            "baseline_occurrences": baseline,
            "remaining_occurrences": remaining,
            "occurrences_by_tool": counts,
            "passes": len(result.tools),
            "iterations": len(result.iterations),
            "resumed_iterations": result.resumed.iterations if result.resumed else 0,
            "repaired_all": result.repaired_all,
            "unrepaired_targets": len(result.unrepaired),
            **cum,
        },
        logs=(LOG_NAME,),
        metadata=metadata,
    )


def _models(config: RunConfig) -> tuple[ModelInfo, ...]:
    if config.agent == "fake":
        return ()
    model = config.model or config.agent
    return (ModelInfo(provider=config.agent, model=model),)


def _metadata(config: RunConfig) -> dict[str, Any]:
    return {"agent": config.agent}


def _occurrences_by_tool(result: RunResult) -> dict[str, dict[str, int | None]]:
    """Report each tool's first baseline and its count on the delivered code."""
    counts: dict[str, dict[str, int | None]] = {}
    for tool in result.tools:
        counts.setdefault(tool.tool, {"baseline": len(tool.baseline.occurrences)})
        counts[tool.tool]["remaining"] = len(tool.final.occurrences)
    for tool_name in result.unmeasured_tools:
        counts.setdefault(tool_name, {"baseline": None})["remaining"] = None
    if result.time_budget_exhausted:
        for tool_name in counts.keys() - set(result.unmeasured_tools):
            # At cutoff only the analyzer that accepted the saved tree has a count.
            counts[tool_name]["remaining"] = len(result.final.occurrences)
    return counts


def _report(result: RunResult) -> None:
    lines = ""

    for tool in result.tools:
        records = [it for it in result.iterations if it.position == tool.position]
        lines += f"[{tool.position:02d}-{tool.tool}]\n"
        if tool.measured_only:
            lines += "measured only: no round left to repair it\n"
        lines += f"baseline occurrences: {len(tool.baseline.occurrences)}\n"
        lines += f"remaining occurrences: {len(tool.final.occurrences)}\n"
        lines += f"iterations: {len(records)}\n"
        for record in records:
            verdict = record.verdict
            status = "accepted" if verdict and verdict.accepted else "rejected"
            if verdict and verdict.reasons:
                status += f": {'; '.join(verdict.reasons)}"
            lines += f"  {record.index}. {record.target.title}: {status}\n"
        if tool.unrepaired:
            lines += f"unrepaired targets: {', '.join(tool.unrepaired)}\n"
        lines += "\n"

    cum = result.cumulative_metrics
    if cum.get("total_tokens"):
        # The total counts cached input too, so its parts are listed for it to add
        # up; a cache count an agent does not measure stays zero and is left out.
        parts = [f"in={cum['input_tokens']}"]
        if cum.get("cached_read_tokens"):
            parts.append(f"cache read={cum['cached_read_tokens']}")
        if cum.get("cached_write_tokens"):
            parts.append(f"cache write={cum['cached_write_tokens']}")
        parts.append(f"out={cum['output_tokens']}")
        lines += f"tokens: total={cum['total_tokens']} ({', '.join(parts)})\n"
    if cum.get("cost_usd"):
        lines += f"cost: ${cum['cost_usd']:.4f}\n"

    logger.info(f"Report:\n{lines}")
