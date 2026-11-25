from __future__ import annotations

import itertools
import logging
import shutil
import tempfile
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path

from dr_agent import cargo
from dr_agent import project as project_ops
from dr_agent.agents.base import AgentBinary
from dr_agent.artifacts import RunArtifacts
from dr_agent.command import TimeBudgetExceeded, limit_commands, remaining_work_time
from dr_agent.config import RunConfig
from dr_agent.gate import evaluate
from dr_agent.instrument import InstrumentationError
from dr_agent.models import (
    GateVerdict,
    InstrumentationReport,
    IterationRecord,
    IterationTarget,
    RunResult,
    TestOutcome,
    TestResult,
    ToolResult,
)
from dr_agent.prompts import (
    PROMPTS_DIR,
    SITES_FILE,
    PreviousAttempt,
    render_repair_prompt,
    render_sites,
)
from dr_agent.resume import (
    BASELINE_DIR,
    BASELINE_FILE,
    FINAL_FILE,
    TARGET_FILE,
    Ledger,
    PassRecord,
    Resumed,
    ResumeError,
    pass_dir,
    resume,
)
from dr_agent.targets import build_targets, select_target
from dr_agent.testrunner import TestRunner
from dr_agent.tools.base import DisciplineTool

logger = logging.getLogger(__name__)

REPAIR_CHECKPOINT = "repair "
"""How the checkpoint of an accepted repair begins; its target's title follows."""

ACCEPTED_FILE = "accepted.diff"
"""Where a run that did not finish keeps the repairs it accepted, in the artifacts."""

_BUILD_FAILED_TESTS = TestResult(
    outcome=TestOutcome.UNVERIFIED,
    detail="skipped: the crate did not build",
)


INSTRUMENT_DIR = "instrument"
"""Where in a measurement's directory the analyzer keeps its raw output."""
RESUMED_SUFFIX = "-resumed"
"""On the directory of a resumed pass's first measurement, after the number of
the attempt whose code it saw."""


def run_repair(
    config: RunConfig,
    *,
    tools: Sequence[DisciplineTool],
    agent: AgentBinary,
    tests: TestRunner,
    artifacts: RunArtifacts | None = None,
    deadline: float | None = None,
) -> RunResult:
    """Repair discipline violations in the configured project using active tools
    sequentially.

    The input project is copied first and never modified.  Work happens in a
    staging directory outside it, so an agent exploring upwards out of its
    workspace cannot reach the input, and the result is delivered at the end.
    """
    project_ops.check_destination(config.output)
    with _staging(config) as staging:
        workspace = staging / "rust"
        if workspace.exists():
            shutil.rmtree(workspace, ignore_errors=True)
        start: str | None = None
        delivered = False
        replay_complete = not config.resume
        replay_ready = False
        accepted = _AcceptedTree(staging) if deadline is not None else None
        try:
            with limit_commands(deadline):
                remaining_work_time()
                workspace = project_ops.prepare_workspace(
                    config.rust_project, workspace
                )
                checkpoints_enabled = project_ops.init_checkpoint(workspace)
                if checkpoints_enabled:
                    start = project_ops.head(workspace)
                else:
                    logger.warning(
                        "proceeding without checkpoints; rejected attempts will persist"
                    )

                resumed = Resumed()
                if config.resume:
                    resumed = _resume(
                        config,
                        workspace,
                        tools=tools,
                        artifacts=artifacts,
                        checkpoints_enabled=checkpoints_enabled,
                    )
                    replay_complete = True
                    if accepted is not None and resumed.repairs:
                        # The recorded diffs may not contain ignored files from
                        # the original workspace. Check the replayed tree itself.
                        build = cargo.build(workspace, timeout_s=config.build_timeout_s)
                        if not build.ok:
                            raise ResumeError("replayed repairs failed to build")
                        if tests.run(workspace).blocks_acceptance:
                            raise ResumeError("replayed repairs failed the test oracle")
                        try:
                            accepted.save(workspace, agent)
                        except TimeBudgetExceeded:
                            # Replay finished, and the cutoff prevents new edits.
                            replay_ready = True

                passes, time_budget_exhausted = _run_rounds(
                    config,
                    workspace,
                    tools=tools,
                    agent=agent,
                    tests=tests,
                    artifacts=artifacts,
                    checkpoints_enabled=checkpoints_enabled,
                    resumed=resumed,
                    accepted=accepted,
                )

            first = {p.slot: p.result for p in reversed(passes)}
            measurements = {p.slot: p.result.final for p in passes}
            if time_budget_exhausted:
                # Only the accepted attempt's report measures the saved tree.
                measurement = accepted.measurement if accepted is not None else None
                measurements = dict([measurement]) if measurement is not None else {}
            unmeasured_tools = tuple(
                tool.name for slot, tool in enumerate(tools) if slot not in measurements
            )
            combined_baseline = InstrumentationReport(
                occurrences=tuple(
                    site
                    for slot in sorted(first)
                    for site in first[slot].baseline.occurrences
                )
            )
            combined_final = InstrumentationReport(
                occurrences=tuple(
                    site
                    for slot in sorted(measurements)
                    for site in measurements[slot].occurrences
                )
            )
            unrepaired = {
                title
                for ledger in resumed.ledgers.values()
                for title in ledger.abandoned.values()
            }

            if not time_budget_exhausted or replay_ready:
                agent.teardown_workspace(workspace)
                project_ops.deliver(workspace, config.output)
            elif accepted is not None and accepted.path is not None:
                accepted.publish(config.output)
            else:
                raise TimeBudgetExceeded
            delivered = True

            return RunResult(
                baseline=combined_baseline,
                final=combined_final,
                tools=tuple(p.result for p in passes),
                iterations=tuple(record for p in passes for record in p.iterations),
                unrepaired=tuple(sorted(unrepaired)),
                resumed=resumed.summary() if config.resume else None,
                time_budget_exhausted=time_budget_exhausted,
                unmeasured_tools=unmeasured_tools,
            )
        finally:
            if (
                not delivered
                and replay_complete
                and start is not None
                and artifacts is not None
            ):
                harness = {
                    *agent.workspace_files,
                    *(path for tool in tools for path in tool.workspace_files),
                }
                with suppress(Exception):
                    _keep_accepted(workspace, start, artifacts, harness=harness)
            with suppress(Exception):
                agent.teardown_workspace(workspace)
            if workspace.exists():
                shutil.rmtree(workspace, ignore_errors=True)
            if accepted is not None and accepted.path is not None:
                shutil.rmtree(accepted.path, ignore_errors=True)


@dataclass
class _AcceptedTree:
    """The latest publishable tree, including any ignored files the gate saw."""

    staging: Path
    path: Path | None = None
    measurement: tuple[int, InstrumentationReport] | None = None

    def save(
        self,
        workspace: Path,
        agent: AgentBinary,
        tool: DisciplineTool | None = None,
        *,
        measurement: tuple[int, InstrumentationReport] | None = None,
    ) -> None:
        remaining_work_time()
        new = Path(tempfile.mkdtemp(prefix="dr-accepted-", dir=self.staging))
        try:
            project_ops.stage_copy(workspace, new, keep_history=True)
            if tool is not None:
                tool.teardown_workspace(new)
            agent.teardown_workspace(new)
            remaining_work_time()
        except BaseException:
            shutil.rmtree(new, ignore_errors=True)
            raise

        previous = self.path
        self.path = new
        self.measurement = measurement
        if previous is not None:
            shutil.rmtree(previous, ignore_errors=True)

    def publish(self, destination: Path) -> None:
        assert self.path is not None
        project_ops.check_destination(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            destination.rmdir()
        shutil.move(self.path, destination)
        self.path = None


@dataclass(frozen=True)
class _Pass:
    """One pass of a tool, as the run's rounds see it."""

    slot: int
    """The tool's place in the run's list of tools."""
    result: ToolResult
    iterations: tuple[IterationRecord, ...] = ()
    repairs: int = 0
    """Accepted repairs: any changes the code every other tool last measured."""
    time_budget_exhausted: bool = False


def _run_rounds(
    config: RunConfig,
    workspace: Path,
    *,
    tools: Sequence[DisciplineTool],
    agent: AgentBinary,
    tests: TestRunner,
    artifacts: RunArtifacts | None,
    checkpoints_enabled: bool,
    resumed: Resumed,
    accepted: _AcceptedTree | None,
) -> tuple[list[_Pass], bool]:
    """Run the tools in rounds until no repair leaves another tool's count stale.

    The first round runs every tool in order.  A repair a pass accepts changes the
    code every other tool last measured: in each later round those tools run
    again, in order, and their targets given up on stay given up on.  The rounds
    end when every tool's last report is of the code as it is, or after
    `max_rounds`; a tool still stale then is measured, not repaired.

    A resumed run follows the same schedule: a pass the stopped run finished is
    taken as it recorded it, and the one it was cut short in continues.
    """
    done: list[_Pass] = []
    current: set[int] = set()
    """The tools whose last report is of the code as it is."""

    def run(slot: int, tool: DisciplineTool, *, repair: bool) -> None:
        position = len(done) + 1
        recorded = resumed.passes.get(position)
        if recorded is not None and recorded.tool != tool.name:
            raise ResumeError(
                f"pass {position} of the stopped run is {recorded.tool}'s; "
                f"run now, it would be {tool.name}'s"
            )
        ledger = resumed.ledger(tool.name, config.max_attempts_per_target)
        if recorded is not None and recorded.final is not None:
            finished = _Pass(
                slot,
                ToolResult(
                    tool=tool.name,
                    position=position,
                    baseline=recorded.baseline or recorded.final,
                    final=recorded.final,
                    unrepaired=tuple(sorted(ledger.abandoned.values())),
                    measured_only=not repair,
                ),
                repairs=recorded.repairs,
            )
        elif repair:
            remaining_work_time()
            logger.info("pass %d: running discipline tool %s", position, tool.name)
            finished = _iterate(
                config,
                workspace,
                tool=tool,
                agent=agent,
                tests=tests,
                artifacts=artifacts,
                checkpoints_enabled=checkpoints_enabled,
                slot=slot,
                position=position,
                ledger=ledger,
                accepted=accepted,
                recorded=recorded,
            )
        else:
            remaining_work_time()
            finished = _measure(
                workspace, tool=tool, artifacts=artifacts, slot=slot, position=position
            )
        done.append(finished)
        if finished.repairs:
            current.clear()
        current.add(slot)
        if finished.time_budget_exhausted:
            raise TimeBudgetExceeded

    try:
        for round_number in range(1, config.max_rounds + 1):
            for slot, tool in enumerate(tools):
                if round_number == 1 or slot not in current:
                    run(slot, tool, repair=True)
            if len(current) == len(tools):
                break
        for slot, tool in enumerate(tools):
            if slot not in current:
                run(slot, tool, repair=False)
    except TimeBudgetExceeded:
        return done, True
    return done, False


def _measure(
    workspace: Path,
    *,
    tool: DisciplineTool,
    artifacts: RunArtifacts | None,
    slot: int,
    position: int,
) -> _Pass:
    """A pass that only measures: the code changed after the tool's last pass,
    and the run has no round left to repair it."""
    evidence = pass_dir(position, tool.name)
    report = tool.report(
        workspace,
        evidence=_evidence(artifacts, f"{evidence}/{BASELINE_DIR}/{INSTRUMENT_DIR}"),
    )
    if artifacts is not None:
        artifacts.write_model(f"{evidence}/{BASELINE_DIR}/{BASELINE_FILE}", report)
        artifacts.write_model(f"{evidence}/{FINAL_FILE}", report)
    log = logger.warning if report.occurrences else logger.info
    log(
        "[%s] %d occurrence(s) on the delivered code, measured only: no round "
        "left to repair it",
        tool.name,
        len(report.occurrences),
    )
    return _Pass(
        slot,
        ToolResult(
            tool=tool.name,
            position=position,
            baseline=report,
            final=report,
            measured_only=True,
        ),
    )


def _resume(
    config: RunConfig,
    workspace: Path,
    *,
    tools: Sequence[DisciplineTool],
    artifacts: RunArtifacts | None,
    checkpoints_enabled: bool,
) -> Resumed:
    """Rebuild the stopped run whose evidence `artifacts` holds, in `workspace`."""
    if artifacts is None or not checkpoints_enabled:
        raise ResumeError("resuming needs the run's evidence and checkpoints")
    resumed = resume(
        workspace,
        artifacts,
        tools=tools,
        max_attempts=config.max_attempts_per_target,
        repair_message=REPAIR_CHECKPOINT,
    )
    # Only discard the previous recovery patch after all its work is replayed.
    artifacts.path(ACCEPTED_FILE).unlink(missing_ok=True)
    logger.info(
        "resuming after %d iteration(s): %d accepted repair(s) replayed",
        resumed.iterations,
        resumed.repairs,
    )
    return resumed


def _keep_accepted(
    workspace: Path,
    start: str,
    artifacts: RunArtifacts,
    *,
    harness: Iterable[str],
) -> None:
    """Keep what a run that did not finish had accepted, as one patch.

    Such a run delivers nothing, as the stage contract asks of a failure; the
    repairs it accepted are evidence still.  The patch holds the checkpoints made
    since `start`, without the files the harness installed: each passed the gate,
    and the attempt in progress, never checkpointed, is not in it.
    """
    repairs = sum(
        message.startswith(REPAIR_CHECKPOINT)
        for message in project_ops.checkpoints_since(workspace, start)
    )
    if not repairs:
        return
    patch = project_ops.committed_since(workspace, start, excluding=sorted(harness))
    artifacts.write(ACCEPTED_FILE, patch)
    logger.warning(
        "the run did not finish: its %d accepted repair(s) are kept in %s, "
        "not delivered",
        repairs,
        ACCEPTED_FILE,
    )


@contextmanager
def _staging(config: RunConfig) -> Iterator[Path]:
    """A directory to work in, outside both the input and the output.

    Scratch lives in `config.workdir` when supplied, or in a fresh temporary
    directory, and is cleaned up on exit.
    """
    if config.workdir is not None:
        config.workdir.mkdir(parents=True, exist_ok=True)
        staging = config.workdir
        is_temp = False
    else:
        staging = Path(tempfile.mkdtemp(prefix="dr-workspace-"))
        is_temp = True

    try:
        yield staging
    finally:
        if is_temp:
            shutil.rmtree(staging, ignore_errors=True)


def _iterate(
    config: RunConfig,
    workspace: Path,
    *,
    tool: DisciplineTool,
    agent: AgentBinary,
    tests: TestRunner,
    artifacts: RunArtifacts | None,
    checkpoints_enabled: bool,
    slot: int,
    position: int,
    ledger: Ledger,
    accepted: _AcceptedTree | None,
    recorded: PassRecord | None = None,
) -> _Pass:
    """Run the `position`-th pass of the run, `tool`'s, with what the tool
    remembers of its targets; `recorded` is the stopped run's part of it."""
    evidence = pass_dir(position, tool.name)
    prior = recorded.baseline if recorded is not None else None
    attempts_before = recorded.attempts if recorded is not None else 0
    # Committed, so an agent's edit to the harness shows in the diff, and the
    # revert of a rejected attempt restores it.
    tool.scaffold_workspace(workspace)
    agent.setup_workspace(workspace)
    oracle = tests.prepare(workspace)
    if oracle is not None and oracle.blocks_acceptance:
        logger.warning(
            "[%s] the test suite fails before any repair: %s",
            tool.name,
            oracle.detail,
        )
    if checkpoints_enabled:
        saved = project_ops.checkpoint(workspace, f"dr-agent setup {tool.name}")
        if not saved and accepted is not None:
            raise project_ops.WorkspaceError("cannot checkpoint the repair setup")
    protected = (
        *tool.workspace_files,
        *agent.workspace_files,
        *tests.protected_paths(workspace),
    )

    scope = tool.scope
    # A resumed pass keeps the stopped run's baseline; what it measures now, on the
    # code the replayed repairs rebuilt, goes after the attempt that left it.
    measured = (
        f"{evidence}/{BASELINE_DIR}"
        if prior is None
        else f"{evidence}/{attempts_before:02d}{RESUMED_SUFFIX}"
    )
    current = tool.report(
        workspace,
        evidence=_evidence(artifacts, f"{measured}/{INSTRUMENT_DIR}"),
    )
    if artifacts is not None:
        artifacts.write_model(f"{measured}/{BASELINE_FILE}", current)
    baseline = prior or current
    logger.info(
        "[%s] baseline: %d occurrence(s); targets by %s",
        tool.name,
        len(baseline.occurrences),
        scope,
    )
    if baseline is not current:
        logger.info(
            "[%s] resumed with %d occurrence(s), %d target(s) abandoned",
            tool.name,
            len(current.occurrences),
            len(ledger.abandoned),
        )

    iterations: list[IterationRecord] = []

    time_budget_exhausted = False
    try:
        for attempt_count in itertools.count(1):
            remaining_work_time()
            if current.is_clean:
                logger.info("[%s] no occurrences remain; stopping", tool.name)
                break

            own = tool.targets(current, scope=scope)
            target = select_target(
                build_targets(current, scope=scope, own=own), exclude=ledger.abandoned
            )
            if target is None:
                logger.info(
                    "[%s] every remaining target has been abandoned; stopping",
                    tool.name,
                )
                break

            index = attempts_before + attempt_count
            attempt = ledger.attempt(target.label)
            logger.info(
                "[%s] iteration %d: %s (attempt %d)",
                tool.name,
                index,
                target.title,
                attempt,
            )

            prompt = render_repair_prompt(
                target,
                report=current,
                workspace=workspace,
                attempt=attempt,
                instructions=tool.instructions,
                verification_cmd=tool.verification_command(target),
                guidance=tool.target_guidance(target),
                previous=ledger.rejected.get(target.label),
            )
            # Written before the agent runs, so an attempt cut short by a kill still
            # has its prompt and the transcript streamed so far.
            where = f"{evidence}/{index:02d}"
            transcript: Path | None = None
            if artifacts is not None:
                artifacts.write_model(
                    f"{where}/{TARGET_FILE}",
                    IterationTarget(
                        tool=tool.name,
                        label=target.label,
                        title=target.title,
                        attempt=attempt,
                    ),
                )
                artifacts.write(f"{where}/prompt.md", prompt)
                transcript = artifacts.path(f"{where}/agent.jsonl")
            # The files the prompt points to: the sites, too many to inline, and on a
            # retry the rejected attempt.  Kept beside the prompt in the artifacts.
            files = {SITES_FILE: render_sites(current, target)}
            if target.label in ledger.rejected:
                files.update(ledger.rejected[target.label].files())
            for name, content in files.items():
                (workspace / name).parent.mkdir(parents=True, exist_ok=True)
                (workspace / name).write_text(content, encoding="utf-8")
                if artifacts is not None:
                    relative = Path(name).relative_to(PROMPTS_DIR).as_posix()
                    artifacts.write(f"{where}/{relative}", content)
            try:
                agent_run = agent.run(
                    prompt, workspace, config.agent_timeout_s, transcript=transcript
                )
            finally:
                shutil.rmtree(workspace / PROMPTS_DIR, ignore_errors=True)
            logger.info(
                "[%s] agent %s exited %d after %.0fs",
                tool.name,
                agent_run.binary,
                agent_run.exit_code,
                agent_run.duration_s,
            )
            integrity: list[str] = []
            if checkpoints_enabled:
                changed = project_ops.changed_files(workspace)
                restored = project_ops.protected_among(changed, protected)
                added = [
                    path
                    for path in project_ops.protected_among(changed, tests.vector_dirs)
                    if path not in restored
                ]
                if added:
                    integrity.append(
                        "test oracle: added test vector(s): " + ", ".join(added)
                    )
                if restored:
                    logger.warning(
                        "[%s] restoring protected file(s) the agent changed: %s",
                        tool.name,
                        ", ".join(restored),
                    )
                    project_ops.restore(workspace, restored)
                    integrity.append(
                        "workspace integrity: restored protected file(s): "
                        + ", ".join(restored)
                    )
            # Before the build, so the patch is the agent's work and nothing else.
            patch = project_ops.diff(workspace) if checkpoints_enabled else ""

            verdict, after = _assess(
                config=config,
                workspace=workspace,
                tool=tool,
                tests=tests,
                before=current,
                warnings=integrity,
                evidence=_evidence(artifacts, f"{where}/{INSTRUMENT_DIR}"),
            )
            remaining_work_time()

            if checkpoints_enabled:
                if verdict.accepted and after is not None:
                    saved = project_ops.checkpoint(
                        workspace, f"{REPAIR_CHECKPOINT}{target.title}"
                    )
                else:
                    saved = project_ops.revert(workspace)
                if not saved and accepted is not None:
                    raise project_ops.WorkspaceError(
                        "cannot finalize the repair checkpoint"
                    )
            if verdict.accepted and after is not None and accepted is not None:
                accepted.save(workspace, agent, tool, measurement=(slot, after))

            record = IterationRecord(
                index=index,
                tool=tool.name,
                position=position,
                target=target,
                agent=agent_run,
                verdict=verdict,
            )
            iterations.append(record)
            if artifacts is not None:
                _record_attempt(
                    artifacts,
                    where,
                    record,
                    patch=patch,
                    before=current,
                    after=after,
                )

            if verdict.accepted and after is not None:
                logger.info(
                    "[%s] accepted: %d occurrence(s) before, %d after",
                    tool.name,
                    len(current.occurrences),
                    len(after.occurrences),
                )
                for note in verdict.warnings:
                    logger.warning("[%s] %s", tool.name, note)
                current = after
                ledger.accept(target.label)
                continue

            logger.info("[%s] rejected: %s", tool.name, "; ".join(verdict.reasons))
            for note in verdict.warnings:
                logger.warning("[%s] %s", tool.name, note)
            previous = PreviousAttempt(
                verdict=verdict,
                patch=patch,
                remaining=after,
                start=current,
                agent=agent_run,
            )
            if ledger.reject(target.label, target.title, attempt, previous):
                logger.warning(
                    "[%s] abandoning %s after %d attempt(s)",
                    tool.name,
                    target.title,
                    attempt,
                )
    except TimeBudgetExceeded:
        time_budget_exhausted = True

    if not time_budget_exhausted:
        tool.teardown_workspace(workspace)
        agent.teardown_workspace(workspace)
        if checkpoints_enabled:
            try:
                project_ops.checkpoint(workspace, f"dr-agent teardown {tool.name}")
            except TimeBudgetExceeded:
                time_budget_exhausted = True

    if artifacts is not None and not time_budget_exhausted:
        artifacts.write_model(f"{evidence}/{FINAL_FILE}", current)
    repairs = sum(
        1 for record in iterations if record.verdict and record.verdict.accepted
    )
    return _Pass(
        slot,
        ToolResult(
            tool=tool.name,
            position=position,
            baseline=baseline,
            final=current,
            unrepaired=tuple(sorted(ledger.abandoned.values())),
        ),
        iterations=tuple(iterations),
        repairs=repairs + (recorded.repairs if recorded is not None else 0),
        time_budget_exhausted=time_budget_exhausted,
    )


def _record_attempt(
    artifacts: RunArtifacts,
    where: str,
    record: IterationRecord,
    *,
    patch: str,
    before: InstrumentationReport,
    after: InstrumentationReport | None,
) -> None:
    """Write what the attempt actually did.

    `prompt.md` and the streamed `agent.jsonl` are already there.
    """
    artifacts.write_model(f"{where}/before.json", before)
    if patch:
        artifacts.write(f"{where}/attempt.diff", patch)
    if record.agent is not None:
        if record.agent.stderr:
            artifacts.write(f"{where}/agent.stderr.log", record.agent.stderr)
        artifacts.write(
            f"{where}/agent.log",
            record.agent.rendered_log or record.agent.output,
        )
    if record.verdict is not None:
        artifacts.write_model(f"{where}/verdict.json", record.verdict)
    if after is not None:
        artifacts.write_model(f"{where}/after.json", after)


def _evidence(artifacts: RunArtifacts | None, relative: str) -> Path | None:
    """Where in the evidence an analyzer call keeps its raw output, if anywhere."""
    return artifacts.path(relative) if artifacts is not None else None


def _assess(
    *,
    config: RunConfig,
    workspace: Path,
    tool: DisciplineTool,
    tests: TestRunner,
    before: InstrumentationReport,
    warnings: Sequence[str] = (),
    evidence: Path | None = None,
) -> tuple[GateVerdict, InstrumentationReport | None]:
    """Gather our own evidence and judge the attempt.

    Nothing the agent reported about its work is consulted.
    """
    build = cargo.build(workspace, timeout_s=config.build_timeout_s)

    if not build.ok:
        verdict = evaluate(
            before=before,
            after=None,
            build=build,
            tests=_BUILD_FAILED_TESTS,
            warnings=warnings,
        )
        return verdict, None

    test_result = tests.run(workspace)

    after: InstrumentationReport | None
    notes: list[str] = [*warnings, *test_result.warnings]
    try:
        after = tool.report(workspace, evidence=evidence)
    except InstrumentationError as error:
        logger.error("re-instrumentation failed: %s", error)
        after = None
        notes.append(f"re-instrumentation failed: {error}")

    verdict = evaluate(
        before=before,
        after=after,
        build=build,
        tests=test_result,
        warnings=notes,
    )
    return verdict, after
