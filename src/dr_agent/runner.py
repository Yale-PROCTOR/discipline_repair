"""Assembling one run from its configuration and executing it.

The entry points differ only in how they build the `RunConfig`; everything after
that is here, so the CLI and the pipeline stage cannot drift apart.
"""

from __future__ import annotations

import logging

from dr_agent import agents
from dr_agent.analyzer import DEFAULT_RUN_ARGV, PtrOffsetAnalyzer
from dr_agent.artifacts import RunArtifacts
from dr_agent.config import RunConfig
from dr_agent.instrument import ReplayInstrumentation
from dr_agent.loop import run_repair
from dr_agent.models import RunResult
from dr_agent.ports import Instrumentation
from dr_agent.testrunner import NullTestRunner

logger = logging.getLogger(__name__)


def run(config: RunConfig, artifacts: RunArtifacts) -> RunResult:
    """Repair `config.rust_project`, delivering the result to `config.output`."""
    artifacts.write_model("config.json", config)

    result = run_repair(
        config,
        instrumentation=instrumentation_for(config, artifacts),
        agent=agents.get_agent(config.agent_binary, config.agent_model),
        tests=NullTestRunner(),
        artifacts=artifacts,
    )

    artifacts.write_model("report.json", result)
    _report(result)
    return result


def instrumentation_for(config: RunConfig, artifacts: RunArtifacts) -> Instrumentation:
    if config.replay:
        return ReplayInstrumentation.from_files(config.replay)

    return PtrOffsetAnalyzer(
        config.analyzer_root,
        run_argv=config.instrument_run or DEFAULT_RUN_ARGV,
        timeout_s=config.instrument_timeout_s,
        artifacts=artifacts.path("instrument"),
        work_root=(
            artifacts.path("workspaces") if config.keep_instrument_workspaces else None
        ),
    )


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
