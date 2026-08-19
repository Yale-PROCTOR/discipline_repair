"""Assembling one run from its configuration and executing it."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from dr_agent import agents
from dr_agent.artifacts import (
    ARTIFACT_DIR,
    LOG_NAME,
    RunArtifacts,
    redirect_streams,
    setup_logging,
)
from dr_agent.config import RunConfig
from dr_agent.envelope import ModelInfo, OutputDestinations, StageOutput
from dr_agent.instrument import ReplayInstrumentation
from dr_agent.loop import run_repair
from dr_agent.models import RunResult
from dr_agent.ports import Instrumentation, TestRunner
from dr_agent.ptr_offset_analyzer import PtrOffsetAnalyzer
from dr_agent.testrunner import NullTestRunner, TestinfraRunner

logger = logging.getLogger(__name__)

STAGE_ID = "discipline_repair"
STAGE_VERSION = "0.1.0"

OUTPUT_NAME = "stage_output.json"
"""The outcome, left in the artifacts directory however the run was asked for."""


def execute(config: RunConfig, *, stage_id: str) -> StageOutput:
    """Run `config` and describe what happened.

    Nothing reaches the console, so this description and the exit code derived
    from it are the whole report.
    """
    artifacts = RunArtifacts(evidence_dir(config))

    with redirect_streams(artifacts.log):
        setup_logging(level=logging.DEBUG)
        try:
            output = _success(config, run(config, artifacts), stage_id=stage_id)
        except Exception as error:
            logger.exception("the run failed")
            output = failure(stage_id, f"{type(error).__name__}: {error}")

        output.write(artifacts.path(OUTPUT_NAME))
        return output


def run(config: RunConfig, artifacts: RunArtifacts) -> RunResult:
    """Repair `config.rust_project`, delivering the result to `config.output`."""
    artifacts.write_model("config.json", config)

    result = run_repair(
        config,
        instrumentation=instrumentation_for(config, artifacts),
        agent=agents.get_agent(config.agent_binary, config.agent_model),
        tests=test_runner_for(config),
        artifacts=artifacts,
    )

    artifacts.write_model("report.json", result)
    _report(result)
    return result


def test_runner_for(config: RunConfig) -> TestRunner:
    if config.test_runner == "testinfra" or config.test_package is not None:
        return TestinfraRunner(
            root=config.testinfra_root,
            test_package=config.test_package,
            timeout_s=config.test_timeout_s,
        )
    return NullTestRunner()


def evidence_dir(config: RunConfig) -> Path:
    """Where the run writes what explains it, never inside the delivered project."""
    return config.artifacts_dir or config.output / ARTIFACT_DIR


def instrumentation_for(config: RunConfig, artifacts: RunArtifacts) -> Instrumentation:
    if config.replay:
        return ReplayInstrumentation.from_files(config.replay)

    return PtrOffsetAnalyzer(
        config.analyzer_root,
        testinfra_root=config.testinfra_root,
        test_package=config.test_package,
        timeout_s=config.instrument_timeout_s,
        artifacts=artifacts.path("instrument"),
    )


def failure(stage_id: str, error: str) -> StageOutput:
    """A run that could not finish.  The reason is all the caller gets."""
    return StageOutput(
        status="failure",
        stage_id=stage_id,
        stage_version=STAGE_VERSION,
        error=error,
    )


def _success(config: RunConfig, result: RunResult, *, stage_id: str) -> StageOutput:
    """A completed run, whatever it managed to repair.

    Occurrences left behind are reported rather than treated as a failure: the
    output project builds, and a partial repair is still worth passing on.
    """
    logger.info(
        "%s: %d occurrence(s) remain",
        "repaired" if result.repaired_all else "incomplete",
        len(result.final.occurrences),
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
            "agent": config.agent_binary,
            "model": config.agent_model,
            "max_iterations": config.max_iterations,
            "max_attempts_per_target": config.max_attempts_per_target,
        },
        models=_models(config),
        metrics={
            "baseline_occurrences": len(result.baseline.occurrences),
            "remaining_occurrences": len(result.final.occurrences),
            "iterations": len(result.iterations),
            "repaired_all": result.repaired_all,
            "unrepaired_targets": len(result.unrepaired),
        },
        logs=(LOG_NAME,),
        metadata=_metadata(config),
    )


def _models(config: RunConfig) -> tuple[ModelInfo, ...]:
    """Only a model we actually pinned, never one we merely ran beside.

    The agent binary picks its own otherwise, and we have no way to observe it.
    """
    if config.agent_binary == "fake" or config.agent_model is None:
        return ()
    provider = config.agent_provider or config.agent_binary
    return (ModelInfo(provider=provider, model=config.agent_model),)


def _metadata(config: RunConfig) -> dict[str, Any]:
    metadata: dict[str, Any] = {"agent_binary": config.agent_binary}
    if config.agent_binary != "fake":
        # Under-reporting with a reason beats a fabricated zero.  The counts sit
        # in the binary's own event stream and are not parsed yet.
        metadata["usage"] = "not measured: the agent binary's accounting is unparsed"
        if config.agent_model is None:
            metadata["model"] = "not reported: the agent binary chose its own"
    return metadata


def _report(result: RunResult) -> None:
    lines = ""

    lines += f"baseline occurrences: {len(result.baseline.occurrences)}\n"
    lines += f"remaining occurrences: {len(result.final.occurrences)}\n"
    lines += f"iterations: {len(result.iterations)}\n"

    for record in result.iterations:
        index = record.index
        label = record.target.label
        verdict = record.verdict
        status = "accepted" if verdict and verdict.accepted else "rejected"
        detail = "; ".join(verdict.reasons) if verdict and verdict.reasons else ""
        lines += f"  {index}. {label}: {status} {detail}\n"

    if result.unrepaired:
        lines += f"unrepaired targets: {', '.join(result.unrepaired)}"

    logger.info(f"Report:\n{lines}")
