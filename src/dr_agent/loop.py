from __future__ import annotations

import logging
from pathlib import Path

from dr_agent import cargo
from dr_agent import project as project_ops
from dr_agent.config import RunConfig
from dr_agent.gate import evaluate
from dr_agent.instrument import InstrumentationError
from dr_agent.models import (
    GateVerdict,
    InstrumentationReport,
    IterationRecord,
    RunResult,
    TestOutcome,
    TestResult,
)
from dr_agent.ports import AgentBinary, Instrumentation, TestRunner
from dr_agent.prompts import render_repair_prompt
from dr_agent.targets import build_targets, select_target

logger = logging.getLogger(__name__)

_BUILD_FAILED_TESTS = TestResult(
    outcome=TestOutcome.UNVERIFIED,
    detail="skipped: the crate did not build",
)


def run_repair(
    config: RunConfig,
    *,
    instrumentation: Instrumentation,
    agent: AgentBinary,
    tests: TestRunner,
) -> RunResult:
    """Repair negative offsets in the configured project.

    The input project is copied first and never modified; all work happens in
    `config.output`.
    """
    workspace = project_ops.prepare_workspace(config.rust_project, config.output)
    checkpoints_enabled = project_ops.init_checkpoint(workspace)
    if not checkpoints_enabled:
        logger.warning("proceeding without checkpoints; rejected attempts will persist")

    baseline = instrumentation.report(workspace)
    logger.info("baseline: %d occurrence(s)", len(baseline.occurrences))

    current = baseline
    iterations: list[IterationRecord] = []
    failures: dict[str, int] = {}
    last_verdict: dict[str, GateVerdict] = {}
    abandoned: set[str] = set()

    for index in range(1, config.max_iterations + 1):
        if current.is_clean:
            logger.info("no occurrences remain; stopping")
            break

        target = select_target(build_targets(current), exclude=abandoned)
        if target is None:
            logger.info("every remaining target has been abandoned; stopping")
            break

        attempt = failures.get(target.label, 0) + 1
        logger.info("iteration %d: %s (attempt %d)", index, target.label, attempt)

        prompt = render_repair_prompt(
            target, attempt=attempt, previous=last_verdict.get(target.label)
        )
        agent_run = agent.run(prompt, workspace, config.agent_timeout_s)

        verdict, after = _assess(
            config=config,
            workspace=workspace,
            instrumentation=instrumentation,
            tests=tests,
            before=current,
        )

        iterations.append(
            IterationRecord(
                index=index, target=target, agent=agent_run, verdict=verdict
            )
        )

        if verdict.accepted and after is not None:
            logger.info("accepted: %d occurrence(s) resolved", len(verdict.resolved))
            current = after
            failures.pop(target.label, None)
            last_verdict.pop(target.label, None)
            if checkpoints_enabled:
                project_ops.checkpoint(workspace, f"repair {target.label}")
            continue

        logger.info("rejected: %s", "; ".join(verdict.reasons))
        failures[target.label] = attempt
        last_verdict[target.label] = verdict
        if checkpoints_enabled:
            project_ops.revert(workspace)
        if attempt >= config.max_attempts_per_target:
            logger.warning("abandoning %s after %d attempt(s)", target.label, attempt)
            abandoned.add(target.label)

    return RunResult(
        baseline=baseline,
        final=current,
        iterations=tuple(iterations),
        unrepaired=tuple(sorted(abandoned)),
    )


def _assess(
    *,
    config: RunConfig,
    workspace: Path,
    instrumentation: Instrumentation,
    tests: TestRunner,
    before: InstrumentationReport,
) -> tuple[GateVerdict, InstrumentationReport | None]:
    """Gather our own evidence and judge the attempt.

    Nothing the agent reported about its work is consulted.
    """
    build = cargo.build(workspace, timeout_s=config.build_timeout_s)

    if not build.ok:
        verdict = evaluate(
            before=before, after=None, build=build, tests=_BUILD_FAILED_TESTS
        )
        return verdict, None

    test_result = tests.run(workspace)

    after: InstrumentationReport | None
    warnings: list[str] = []
    try:
        after = instrumentation.report(workspace)
    except InstrumentationError as error:
        logger.error("re-instrumentation failed: %s", error)
        after = None
        warnings.append(f"re-instrumentation failed: {error}")

    verdict = evaluate(
        before=before,
        after=after,
        build=build,
        tests=test_result,
        warnings=warnings,
    )
    return verdict, after
