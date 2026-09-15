from __future__ import annotations

import itertools
import logging
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from dr_agent import cargo
from dr_agent import project as project_ops
from dr_agent.artifacts import RunArtifacts, iteration_slug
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
from dr_agent.tools import DisciplineTool, PtrOffsetTool

logger = logging.getLogger(__name__)

_BUILD_FAILED_TESTS = TestResult(
    outcome=TestOutcome.UNVERIFIED,
    detail="skipped: the crate did not build",
)


def run_repair(
    config: RunConfig,
    *,
    instrumentation: Instrumentation | None = None,
    tool: DisciplineTool | None = None,
    agent: AgentBinary,
    tests: TestRunner,
    artifacts: RunArtifacts | None = None,
) -> RunResult:
    """Repair discipline violations in the configured project.

    The input project is copied first and never modified.  Work happens in a
    staging directory outside it, so an agent exploring upwards out of its
    workspace cannot reach the input, and the result is delivered at the end.
    """
    if tool is None:
        if instrumentation is None:
            raise ValueError("either tool or instrumentation must be supplied")
        tool = PtrOffsetTool(instrumentation)

    project_ops.check_destination(config.output)
    with _staging(config) as staging:
        try:
            return _iterate(
                config,
                project_ops.prepare_workspace(config.rust_project, staging / "project"),
                tool=tool,
                agent=agent,
                tests=tests,
                artifacts=artifacts,
            )
        finally:
            # Only once there is something to deliver: a failure staging the
            # input would otherwise be reported as a missing directory.
            if (staging / "project").exists():
                project_ops.deliver(staging / "project", config.output)


@contextmanager
def _staging(config: RunConfig) -> Iterator[Path]:
    """A directory to work in, outside both the input and the output.

    Scratch lives in `config.workdir` when supplied, or in a fresh temporary
    directory, and is cleaned up on exit.
    """
    if config.workdir is not None:
        config.workdir.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix="dr-workspace-", dir=config.workdir))
    else:
        staging = Path(tempfile.mkdtemp(prefix="dr-workspace-"))

    try:
        yield staging
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _iterate(
    config: RunConfig,
    workspace: Path,
    *,
    tool: DisciplineTool,
    agent: AgentBinary,
    tests: TestRunner,
    artifacts: RunArtifacts | None,
) -> RunResult:
    tool.scaffold_workspace(workspace)
    checkpoints_enabled = project_ops.init_checkpoint(workspace)
    if not checkpoints_enabled:
        logger.warning("proceeding without checkpoints; rejected attempts will persist")

    baseline = tool.instrumentation.report(workspace)
    logger.info("baseline: %d occurrence(s)", len(baseline.occurrences))
    if artifacts is not None:
        artifacts.write_model("baseline.json", baseline)

    current = baseline
    iterations: list[IterationRecord] = []
    failures: dict[str, int] = {}
    last_verdict: dict[str, GateVerdict] = {}
    abandoned: set[str] = set()

    for index in itertools.count(1):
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
            target,
            workspace=workspace,
            attempt=attempt,
            instructions=tool.instructions,
            verification_cmd=tool.verification_command(target),
            previous=last_verdict.get(target.label),
        )
        agent_run = agent.run(prompt, workspace, config.agent_timeout_s)
        logger.info(
            "agent %s exited %d after %.0fs",
            agent_run.binary,
            agent_run.exit_code,
            agent_run.duration_s,
        )
        # Before the build, so the patch is the agent's work and nothing else.
        patch = project_ops.diff(workspace) if checkpoints_enabled else ""

        verdict, after = _assess(
            config=config,
            workspace=workspace,
            instrumentation=tool.instrumentation,
            tests=tests,
            before=current,
        )

        record = IterationRecord(
            index=index, target=target, agent=agent_run, verdict=verdict
        )
        iterations.append(record)
        if artifacts is not None:
            _record_attempt(
                artifacts,
                record,
                prompt=prompt,
                patch=patch,
                before=current,
                after=after,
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
        for note in verdict.warnings:
            logger.warning("%s", note)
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


def _record_attempt(
    artifacts: RunArtifacts,
    record: IterationRecord,
    *,
    prompt: str,
    patch: str,
    before: InstrumentationReport,
    after: InstrumentationReport | None,
) -> None:
    """Write what the attempt was asked to do and what it actually did."""
    where = f"iterations/{iteration_slug(record.index, record.target.label)}"
    artifacts.write(f"{where}/prompt.md", prompt)
    artifacts.write_model(f"{where}/before.json", before)
    if patch:
        artifacts.write(f"{where}/attempt.diff", patch)
    if record.agent is not None:
        artifacts.write(f"{where}/agent.jsonl", record.agent.stdout)
        artifacts.write(
            f"{where}/agent.log",
            record.agent.rendered_log or record.agent.output,
        )
    if record.verdict is not None:
        artifacts.write_model(f"{where}/verdict.json", record.verdict)
    if after is not None:
        artifacts.write_model(f"{where}/after.json", after)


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
