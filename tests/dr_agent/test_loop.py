"""End-to-end loop behaviour, driven entirely by fakes.

No container, no coding agent, no instrumentation tool, no cargo: `cargo.build` is
the only thing stubbed, and git runs for real so checkpoint and revert are
genuinely exercised.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import override

import pytest

from dr_agent import cargo, command, loop
from dr_agent import project as project_ops
from dr_agent.agents.fake import FakeAgentBinary
from dr_agent.artifacts import RunArtifacts
from dr_agent.command import TimeBudgetExceeded, run_command
from dr_agent.config import RunConfig
from dr_agent.instrument import ReplayInstrumentation, load_report
from dr_agent.loop import run_repair
from dr_agent.models import (
    AgentRun,
    BuildResult,
    InstrumentationReport,
    IterationTarget,
    ResumedRun,
    RunResult,
    TargetScope,
    TestOutcome,
    TestResult,
)
from dr_agent.testrunner import ScriptedTestRunner
from dr_agent.tools.axm_violation.discipline import (
    AxmCause,
    AxmViolationOccurrence,
    AxmViolationTool,
)
from dr_agent.tools.base import Instrumentation, Occurrence, Span
from dr_agent.tools.ptr_offset.discipline import PtrOffsetOccurrence, PtrOffsetTool

PASSING = [TestResult(outcome=TestOutcome.PASSED)]
FAILING = [TestResult(outcome=TestOutcome.FAILED, detail="vector 2 mismatch")]


def report(*spans: int) -> InstrumentationReport:
    return InstrumentationReport(
        occurrences=tuple(
            Occurrence.model_validate(
                {
                    "file": "src/lib.rs",
                    "span": span,
                    "value": -558,
                    "function": "dequantize_granule",
                }
            )
            for span in spans
        )
    )


def make_tools(*reports: InstrumentationReport) -> list[PtrOffsetTool]:
    return [PtrOffsetTool(ReplayInstrumentation(list(reports)))]


@pytest.fixture
def source(tmp_path: Path) -> Path:
    project = tmp_path / "input"
    (project / "src").mkdir(parents=True)
    (project / "Cargo.toml").write_text("[package]\nname = 'bench'\n")
    (project / "src" / "lib.rs").write_text("// original\n")
    return project


@pytest.fixture
def config(source: Path, tmp_path: Path) -> RunConfig:
    return RunConfig(rust_project=source, output=tmp_path / "out")


@pytest.fixture
def passing_build(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        cargo, "build", lambda project, **_: BuildResult(ok=True, exit_code=0)
    )


@pytest.fixture
def failing_build(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        cargo,
        "build",
        lambda project, **_: BuildResult(
            ok=False, exit_code=101, output="error[E0308]"
        ),
    )


CHECK_SCRIPT = ".scripts/check_offsets.sh"


class ConfigWritingAgent(FakeAgentBinary):
    """Writes a sandbox config into the workspace, as opencode does."""

    workspace_files = ("opencode.json",)

    @override
    def setup_workspace(self, workspace_dir: Path) -> None:
        (workspace_dir / "opencode.json").write_text("{}")

    @override
    def teardown_workspace(self, workspace_dir: Path) -> None:
        (workspace_dir / "opencode.json").unlink(missing_ok=True)


class VectorRunner(ScriptedTestRunner):
    """A scripted oracle that, like testinfra, owns a runner and the vectors."""

    vector_dirs = ("test_vectors/",)

    def __init__(self, results: list[TestResult]) -> None:
        super().__init__(results)
        self.prepared = 0

    @override
    def prepare(self, project: Path) -> TestResult | None:
        self.prepared += 1
        return None

    @override
    def protected_paths(self, project: Path) -> tuple[str, ...]:
        vectors = project / "test_vectors"
        return (
            "runner/",
            *(f"test_vectors/{path.name}" for path in sorted(vectors.glob("*.json"))),
        )


def git(project: Path, *args: str) -> str:
    return run_command(["git", *args], cwd=project).stdout


def edits(text: str) -> Callable[[Path], None]:
    """An agent stand-in that rewrites the source file."""

    def effect(workspace: Path) -> None:
        (workspace / "src" / "lib.rs").write_text(text)

    return effect


@pytest.mark.usefixtures("passing_build")
class TestConvergence:
    def test_stops_once_the_report_is_clean(self, config: RunConfig) -> None:
        agent = FakeAgentBinary(edits("// repaired\n"))
        result = run_repair(
            config,
            tools=make_tools(report(81), report()),
            agent=agent,
            tests=ScriptedTestRunner(PASSING),
        )
        assert result.repaired_all
        assert len(result.iterations) == 1
        assert result.iterations[0].verdict is not None
        verdict = result.iterations[0].verdict
        assert verdict is not None
        assert verdict.accepted

    def test_accepted_repair_persists_in_the_workspace(self, config: RunConfig) -> None:
        run_repair(
            config,
            tools=make_tools(report(81), report()),
            agent=FakeAgentBinary(edits("// repaired\n")),
            tests=ScriptedTestRunner(PASSING),
        )
        assert (config.output / "src" / "lib.rs").read_text() == "// repaired\n"

    def test_a_clean_baseline_does_no_work(self, config: RunConfig) -> None:
        agent = FakeAgentBinary()
        result = run_repair(
            config,
            tools=make_tools(report()),
            agent=agent,
            tests=ScriptedTestRunner(PASSING),
        )
        assert result.iterations == ()
        assert agent.prompts == []

    def test_multiple_targets_are_repaired_in_turn(self, config: RunConfig) -> None:
        result = run_repair(
            config,
            tools=make_tools(report(81, 141), report(141), report()),
            agent=FakeAgentBinary(edits("// repaired\n")),
            tests=ScriptedTestRunner(PASSING),
        )
        assert result.repaired_all
        assert len(result.iterations) == 2

    def test_net_progress_is_kept_and_its_new_site_targeted_next(
        self, config: RunConfig
    ) -> None:
        """Two sites resolved and one introduced elsewhere: the repair is kept, not
        rolled back, and the new site is the next attempt's target."""
        introduced = InstrumentationReport(
            occurrences=(
                Occurrence.model_validate(
                    {"file": "src/new.rs", "span": 7, "function": "helper"}
                ),
            )
        )
        result = run_repair(
            config,
            tools=make_tools(report(81, 141), introduced, report()),
            agent=FakeAgentBinary(edits("// repaired\n")),
            tests=ScriptedTestRunner(PASSING),
        )
        assert result.repaired_all
        first, second = (record.verdict for record in result.iterations)
        assert first is not None and first.accepted
        assert first.introduced == ("src/new.rs@fn=helper",)
        assert second is not None and second.accepted
        assert result.iterations[1].target.label == "src/new.rs::<file>"

    def test_multiple_tools_run_sequentially(self, config: RunConfig) -> None:
        """Sequential multi-tool execution: Tool 1 repairs, then Tool 2 repairs."""
        tool1 = PtrOffsetTool(ReplayInstrumentation([report(81), report()]))
        tool2 = PtrOffsetTool(ReplayInstrumentation([report(141), report()]))
        agent = FakeAgentBinary(edits("// repaired\n"))
        result = run_repair(
            config,
            tools=[tool1, tool2],
            agent=agent,
            tests=ScriptedTestRunner(PASSING),
        )
        assert result.repaired_all
        assert len(result.iterations) == 2
        # Each pass numbers its own attempts.
        assert [record.index for record in result.iterations] == [1, 1]

    def test_each_tool_keeps_its_own_counts(self, config: RunConfig) -> None:
        """The run's totals mix tools; what each one found and left stays apart."""
        axm_site = TestCauseTargets.site
        axm_before = InstrumentationReport(
            occurrences=(axm_site(1, "src/lib.rs:9:5"), axm_site(2, "src/lib.rs:7:5"))
        )
        axm_after = InstrumentationReport(occurrences=(axm_site(2, "src/lib.rs:7:5"),))
        result = run_repair(
            config.model_copy(update={"max_attempts_per_target": 1}),
            tools=[
                PtrOffsetTool(ReplayInstrumentation([report(81), report()])),
                AxmViolationTool(ReplayInstrumentation([axm_before, axm_after])),
            ],
            agent=FakeAgentBinary(edits("// repaired\n")),
            tests=ScriptedTestRunner(PASSING),
        )
        # The axm repair changed the code ptr-offset measured: round 2 measures it
        # again, finds nothing to repair, and the rounds end.
        passes = [
            (
                tool.position,
                tool.tool,
                len(tool.baseline.occurrences),
                len(tool.final.occurrences),
            )
            for tool in result.tools
        ]
        assert passes == [
            (1, "ptr-offset", 1, 0),
            (2, "axm-violation", 2, 1),
            (3, "ptr-offset", 0, 0),
        ]
        assert [tool.unrepaired for tool in result.tools] == [
            (),
            ("write at src/lib.rs:7:5",),
            (),
        ]
        assert len(result.baseline.occurrences) == 3
        assert len(result.final.occurrences) == 1
        assert [record.tool for record in result.iterations] == [
            "ptr-offset",
            "axm-violation",
            "axm-violation",
        ]


def axm_sites(*lines: int) -> InstrumentationReport:
    return InstrumentationReport(
        occurrences=tuple(
            TestCauseTargets.site(line, f"src/lib.rs:{line}:5") for line in lines
        )
    )


def passes(result: RunResult) -> list[tuple[str, int, int, bool]]:
    """Each pass as its directory names it, with its counts and whether it only
    measured."""
    return [
        (
            f"{tool.position:02d}-{tool.tool}",
            len(tool.baseline.occurrences),
            len(tool.final.occurrences),
            tool.measured_only,
        )
        for tool in result.tools
    ]


@pytest.mark.usefixtures("passing_build")
class TestRounds:
    """A repair one tool accepts changes the code the others measured."""

    def test_sites_a_later_repair_brings_back_are_repaired_in_the_next_round(
        self, config: RunConfig
    ) -> None:
        result = run_repair(
            config,
            tools=[
                PtrOffsetTool(
                    ReplayInstrumentation([report(81), report(), report(90), report()])
                ),
                AxmViolationTool(ReplayInstrumentation([axm_sites(9), axm_sites()])),
            ],
            agent=FakeAgentBinary(edits("// repaired\n")),
            tests=ScriptedTestRunner(PASSING),
        )
        assert passes(result) == [
            ("01-ptr-offset", 1, 0, False),
            ("02-axm-violation", 1, 0, False),
            ("03-ptr-offset", 1, 0, False),
            # The ptr-offset repair changed the code axm measured.
            ("04-axm-violation", 0, 0, False),
        ]
        assert [(r.position, r.index) for r in result.iterations] == [
            (1, 1),
            (2, 1),
            (3, 1),
        ]
        assert result.repaired_all

    def test_a_tool_still_stale_when_the_rounds_run_out_is_only_measured(
        self, config: RunConfig
    ) -> None:
        """Its count is still of the delivered code, and says it was not repaired."""
        ptr = ReplayInstrumentation(
            [report(81), report(), report(90), report(), report(70)]
        )
        axm = ReplayInstrumentation(
            [axm_sites(9), axm_sites(), axm_sites(7), axm_sites()]
        )
        result = run_repair(
            config,
            tools=[PtrOffsetTool(ptr), AxmViolationTool(axm)],
            agent=FakeAgentBinary(edits("// repaired\n")),
            tests=ScriptedTestRunner(PASSING),
        )
        assert passes(result) == [
            ("01-ptr-offset", 1, 0, False),
            ("02-axm-violation", 1, 0, False),
            ("03-ptr-offset", 1, 0, False),
            ("04-axm-violation", 1, 0, False),
            ("05-ptr-offset", 1, 1, True),
        ]
        assert ptr.calls == 5
        assert result.final == report(70)
        assert not result.repaired_all

    def test_one_round_measures_the_tools_a_later_repair_changed(
        self, config: RunConfig
    ) -> None:
        result = run_repair(
            config.model_copy(update={"max_rounds": 1}),
            tools=[
                PtrOffsetTool(
                    ReplayInstrumentation([report(81), report(), report(90)])
                ),
                AxmViolationTool(ReplayInstrumentation([axm_sites(9), axm_sites()])),
            ],
            agent=FakeAgentBinary(edits("// repaired\n")),
            tests=ScriptedTestRunner(PASSING),
        )
        assert passes(result) == [
            ("01-ptr-offset", 1, 0, False),
            ("02-axm-violation", 1, 0, False),
            ("03-ptr-offset", 1, 1, True),
        ]

    def test_the_rounds_end_once_no_repair_changes_another_tools_code(
        self, config: RunConfig
    ) -> None:
        """A rejected attempt is rolled back: the code the others measured stays."""
        result = run_repair(
            config.model_copy(update={"max_attempts_per_target": 1, "max_rounds": 5}),
            tools=[
                PtrOffsetTool(ReplayInstrumentation([report(81)])),
                AxmViolationTool(ReplayInstrumentation([axm_sites()])),
            ],
            agent=FakeAgentBinary(edits("// no progress\n")),
            tests=ScriptedTestRunner(PASSING),
        )
        assert passes(result) == [
            ("01-ptr-offset", 1, 1, False),
            ("02-axm-violation", 0, 0, False),
        ]

    def test_a_run_stopped_in_a_later_round_resumes_there(
        self, config: RunConfig, tmp_path: Path
    ) -> None:
        artifacts = RunArtifacts(tmp_path / "artifacts")
        effects = iter(
            [
                edits("// ptr repair\n"),
                edits("// axm repair\n"),
                lambda workspace: (_ for _ in ()).throw(RuntimeError("stopped")),
            ]
        )
        with pytest.raises(RuntimeError, match="stopped"):
            run_repair(
                config,
                tools=[
                    PtrOffsetTool(
                        ReplayInstrumentation([report(81), report(), report(90)])
                    ),
                    AxmViolationTool(
                        ReplayInstrumentation([axm_sites(9), axm_sites()])
                    ),
                ],
                agent=FakeAgentBinary(lambda workspace: next(effects)(workspace)),
                tests=ScriptedTestRunner(PASSING),
                artifacts=artifacts,
            )

        ptr = ReplayInstrumentation([report(90), report()])
        axm = ReplayInstrumentation([axm_sites()])
        result = run_repair(
            config.model_copy(update={"resume": True}),
            tools=[PtrOffsetTool(ptr), AxmViolationTool(axm)],
            agent=FakeAgentBinary(edits("// second ptr repair\n")),
            tests=ScriptedTestRunner(PASSING),
            artifacts=artifacts,
        )
        # The finished passes are taken as recorded; the third continues.
        assert passes(result) == [
            ("01-ptr-offset", 1, 0, False),
            ("02-axm-violation", 1, 0, False),
            ("03-ptr-offset", 1, 0, False),
            ("04-axm-violation", 0, 0, False),
        ]
        assert (ptr.calls, axm.calls) == (2, 1)
        kept = artifacts.root / "iterations" / "03-ptr-offset"
        assert (kept / "01-interrupted").is_dir()
        assert (kept / "00-resumed" / "baseline.json").exists()
        assert [(r.position, r.index) for r in result.iterations] == [(3, 1)]
        assert result.resumed is not None and result.resumed.repairs == 2
        assert result.repaired_all


@pytest.mark.usefixtures("passing_build")
class TestRejection:
    def test_a_rejected_attempt_is_rolled_back(self, config: RunConfig) -> None:
        """The next attempt must start from clean code, not a compounding bad edit."""
        run_repair(
            config,
            tools=make_tools(report(81)),
            agent=FakeAgentBinary(edits("// a repair that changed nothing\n")),
            tests=ScriptedTestRunner(PASSING),
        )
        assert (config.output / "src" / "lib.rs").read_text() == "// original\n"

    def test_failing_tests_reject_the_attempt(self, config: RunConfig) -> None:
        result = run_repair(
            config,
            tools=make_tools(report(81), report()),
            agent=FakeAgentBinary(edits("// broke the semantics\n")),
            tests=ScriptedTestRunner(FAILING),
        )
        assert not result.repaired_all
        verdict = result.iterations[0].verdict
        assert verdict is not None and not verdict.accepted

    def test_a_target_is_abandoned_after_its_attempt_budget(
        self, config: RunConfig
    ) -> None:
        """Abandoning frees the remaining budget instead of burning it on one target."""
        result = run_repair(
            config.model_copy(update={"max_attempts_per_target": 2}),
            tools=make_tools(report(81)),
            agent=FakeAgentBinary(edits("// no progress\n")),
            tests=ScriptedTestRunner(PASSING),
        )
        assert result.unrepaired == ("src/lib.rs::<file>",)
        assert len(result.iterations) == 2

    def test_a_retry_learns_how_the_agent_ended(self, config: RunConfig) -> None:
        """An attempt cut short by an error is not taken for a failed approach."""
        agent = FakeAgentBinary(exit_code=1)
        run_repair(
            config.model_copy(update={"max_attempts_per_target": 2}),
            tools=make_tools(report(81)),
            agent=agent,
            tests=ScriptedTestRunner(PASSING),
        )
        assert "It ended with an error without leaving a change" in agent.prompts[1]

    def test_retry_prompt_carries_the_rejection_reason(self, config: RunConfig) -> None:
        agent = FakeAgentBinary(edits("// no progress\n"))
        run_repair(
            config.model_copy(update={"max_attempts_per_target": 2}),
            tools=make_tools(report(81)),
            agent=agent,
            tests=ScriptedTestRunner(PASSING),
        )
        assert len(agent.prompts) == 2
        assert "rejected" in agent.prompts[1]
        # In the check's words, as the agent's own check would have said it.
        assert (
            "1 site, 1 at the start of that attempt: the gate requires fewer than 1."
            in agent.prompts[1]
        )


class BackwardMoveScan(Instrumentation):
    """Stands in for ptr-offset over the workspace's source: one occurrence per
    backward move, at its receiver, naming its method, as the analyzer reports
    once every backward-moving method is tracked."""

    name = "backward-move-scan"

    _MOVE = re.compile(r"\b\w+\.(?P<method>offset)\(-\d+\)|\b\w+\.(?P<sub>sub)\(\d+\)")

    @override
    def report(
        self, project: Path, *, evidence: Path | None = None
    ) -> InstrumentationReport:
        occurrences = []
        lines = (project / "src" / "lib.rs").read_text().splitlines()
        for number, line in enumerate(lines, start=1):
            for move in self._MOVE.finditer(line):
                occurrences.append(
                    PtrOffsetOccurrence(
                        file=Path("src/lib.rs"),
                        span=Span(line=number, column=move.start() + 1),
                        value=-1,
                        function="walk",
                        method=move["method"] or move["sub"],
                    )
                )
        return InstrumentationReport(occurrences=tuple(occurrences))


WALK_BACK = "unsafe fn walk(p: *const u8) -> u8 { *p.offset(-1) }\n"


def rewrites(old: str, new: str) -> Callable[[Path], None]:
    """An agent stand-in that replaces `old` with `new` in the source file."""

    def effect(workspace: Path) -> None:
        source = workspace / "src" / "lib.rs"
        source.write_text(source.read_text().replace(old, new))

    return effect


@pytest.mark.usefixtures("passing_build")
class TestRenamedBackwardMove:
    """A backward move under another method's name is not a repair (issue 4, §3)."""

    @pytest.fixture
    def walking_back(self, config: RunConfig) -> RunConfig:
        (config.rust_project / "src" / "lib.rs").write_text(WALK_BACK)
        return config.model_copy(update={"max_attempts_per_target": 1})

    def test_renaming_offset_to_sub_is_rejected(self, walking_back: RunConfig) -> None:
        result = run_repair(
            walking_back,
            tools=[PtrOffsetTool(BackwardMoveScan())],
            agent=FakeAgentBinary(rewrites("p.offset(-1)", "p.sub(1)")),
            tests=ScriptedTestRunner(PASSING),
        )
        verdict = result.iterations[0].verdict
        assert verdict is not None and not verdict.accepted
        assert verdict.resolved == ()
        assert "the number of sites did not drop: 1 before, 1 after" in verdict.reasons
        assert result.unrepaired == ("src/lib.rs::<file>",)
        output = walking_back.output / "src" / "lib.rs"
        assert output.read_text() == WALK_BACK

    def test_the_prompt_names_the_method(self, walking_back: RunConfig) -> None:
        listed: list[str] = []

        def read_list(workspace: Path) -> None:
            listed.append((workspace / ".prompts" / "sites.json").read_text())

        run_repair(
            walking_back,
            tools=[PtrOffsetTool(BackwardMoveScan())],
            agent=FakeAgentBinary(read_list),
            tests=ScriptedTestRunner(PASSING),
        )
        assert json.loads(listed[0])["sites"][0]["method"] == "offset"

    def test_a_forward_move_from_a_base_is_accepted(
        self, walking_back: RunConfig
    ) -> None:
        """The control: the scan does not reject every edit."""
        result = run_repair(
            walking_back,
            tools=[PtrOffsetTool(BackwardMoveScan())],
            agent=FakeAgentBinary(rewrites("p.offset(-1)", "base.add(pos - 1)")),
            tests=ScriptedTestRunner(PASSING),
        )
        assert result.repaired_all
        verdict = result.iterations[0].verdict
        assert verdict is not None and verdict.accepted


class TestBuildFailure:
    def test_tests_are_not_consulted_when_the_build_fails(
        self, config: RunConfig, failing_build: None
    ) -> None:
        del failing_build
        suite = ScriptedTestRunner(PASSING)
        result = run_repair(
            config,
            tools=make_tools(report(81)),
            agent=FakeAgentBinary(edits("// does not compile\n")),
            tests=suite,
        )
        assert suite.calls == 0
        verdict = result.iterations[0].verdict
        assert verdict is not None
        assert any("build failed" in reason for reason in verdict.reasons)


@pytest.mark.usefixtures("passing_build")
class TestBudget:
    def test_iterations_are_bounded(self, config: RunConfig) -> None:
        result = run_repair(
            config.model_copy(update={"max_attempts_per_target": 1}),
            tools=make_tools(report(81)),
            agent=FakeAgentBinary(edits("// no progress\n")),
            tests=ScriptedTestRunner(PASSING),
        )
        assert len(result.iterations) == 1
        assert not result.repaired_all

    def test_cutoff_reports_only_measurements_of_the_saved_tree(
        self, config: RunConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (config.rust_project / ".gitignore").write_text("src/ignored.rs\n")
        now = time.monotonic()
        deadline = now + 30
        monkeypatch.setattr(command, "time", SimpleNamespace(monotonic=lambda: now))
        attempts = 0

        def edit(workspace: Path) -> None:
            nonlocal attempts, now
            attempts += 1
            ignored = workspace / "src" / "ignored.rs"
            if attempts == 1:
                ignored.write_text("// accepted\n")
            elif attempts == 2:
                ignored.write_text("// rejected\n")
            else:
                # AXM measured this tree, which differs from the saved result.
                assert ignored.read_text() == "// rejected\n"
                now = deadline

        result = run_repair(
            config.model_copy(update={"max_attempts_per_target": 1}),
            tools=[
                *make_tools(report(81, 141), report(141)),
                AxmViolationTool(ReplayInstrumentation([axm_sites(9)])),
            ],
            agent=FakeAgentBinary(edit),
            tests=ScriptedTestRunner(PASSING),
            deadline=deadline,
        )
        assert result.time_budget_exhausted
        assert result.unmeasured_tools == ("axm-violation",)
        assert result.final == report(141)
        assert (config.output / "src" / "ignored.rs").read_text() == "// accepted\n"


@pytest.mark.usefixtures("passing_build")
class TestStaging:
    """The agent works outside the input's tree, and cannot wander into it.

    An agent given the workspace as its cwd still explored upwards, found the
    input project and edited that instead.
    """

    def test_the_agent_never_sees_the_workspace_inside_the_input_tree(
        self, config: RunConfig, source: Path
    ) -> None:
        seen: list[Path] = []

        def note(workspace: Path) -> None:
            seen.append(workspace)
            (workspace / "src" / "lib.rs").write_text("// repaired\n")

        run_repair(
            config,
            tools=make_tools(report(81), report()),
            agent=FakeAgentBinary(note),
            tests=ScriptedTestRunner(PASSING),
        )
        assert seen and not seen[0].is_relative_to(source.parent)

    def test_the_prompt_anchors_the_agent_to_its_workspace(
        self, config: RunConfig
    ) -> None:
        agent = FakeAgentBinary(edits("// repaired\n"))
        run_repair(
            config,
            tools=make_tools(report(81), report()),
            agent=agent,
            tests=ScriptedTestRunner(PASSING),
        )
        assert "Workspace: `/" in agent.prompts[0]
        assert "not yours to read or change" in agent.prompts[0]

    def test_build_output_is_not_delivered(self, config: RunConfig) -> None:
        def builds(workspace: Path) -> None:
            (workspace / "target").mkdir(exist_ok=True)
            (workspace / "target" / "big.bin").write_text("x" * 100)
            (workspace / "src" / "lib.rs").write_text("// repaired\n")

        run_repair(
            config,
            tools=make_tools(report(81), report()),
            agent=FakeAgentBinary(builds),
            tests=ScriptedTestRunner(PASSING),
        )
        assert (config.output / "src" / "lib.rs").read_text() == "// repaired\n"
        assert not (config.output / "target").exists()

    def test_agent_teardown_cleans_agent_configs_before_delivery(
        self, config: RunConfig
    ) -> None:
        class TeardownAgent(FakeAgentBinary):
            @override
            def run(
                self,
                prompt: str,
                workspace: Path,
                timeout_s: float,
                *,
                transcript: Path | None = None,
            ) -> AgentRun:
                (workspace / "opencode.json").write_text("{}")
                (workspace / "src" / "lib.rs").write_text("// repaired\n")
                return super().run(prompt, workspace, timeout_s, transcript=transcript)

            @override
            def teardown_workspace(self, workspace_dir: Path) -> None:
                (workspace_dir / "opencode.json").unlink(missing_ok=True)

        run_repair(
            config,
            tools=make_tools(report(81), report()),
            agent=TeardownAgent(),
            tests=ScriptedTestRunner(PASSING),
        )
        assert (config.output / "src" / "lib.rs").read_text() == "// repaired\n"
        assert not (config.output / "opencode.json").exists()

    def test_harness_files_are_committed_apart_from_the_repair(
        self, config: RunConfig
    ) -> None:
        """Set up and torn down in commits of their own; the repair is the agent's."""
        run_repair(
            config,
            tools=make_tools(report(81), report()),
            agent=ConfigWritingAgent(edits("// repaired\n")),
            tests=ScriptedTestRunner(PASSING),
        )
        assert git(config.output, "log", "--format=%s").splitlines() == [
            "dr-agent teardown ptr-offset",
            "repair src/lib.rs::<file>",
            "dr-agent setup ptr-offset",
            "dr-agent baseline",
        ]
        setup = git(config.output, "show", "--name-only", "--format=", "HEAD~2")
        assert sorted(setup.split()) == [CHECK_SCRIPT, "opencode.json"]
        repair = git(config.output, "show", "--name-only", "--format=", "HEAD~1")
        assert repair.split() == ["src/lib.rs"]

    def test_harness_files_are_not_delivered(self, config: RunConfig) -> None:
        run_repair(
            config,
            tools=make_tools(report(81), report()),
            agent=ConfigWritingAgent(edits("// repaired\n")),
            tests=ScriptedTestRunner(PASSING),
        )
        assert not (config.output / CHECK_SCRIPT).exists()
        assert not (config.output / "opencode.json").exists()
        assert git(config.output, "status", "--porcelain") == ""

    def test_a_rejected_attempt_keeps_the_verification_script(
        self, config: RunConfig
    ) -> None:
        """The revert after a rejection must not delete what scaffolding installed."""
        present: list[bool] = []

        def no_progress(workspace: Path) -> None:
            present.append((workspace / CHECK_SCRIPT).exists())
            (workspace / "src" / "lib.rs").write_text("// no progress\n")

        run_repair(
            config.model_copy(update={"max_attempts_per_target": 2}),
            tools=make_tools(report(81)),
            agent=FakeAgentBinary(no_progress),
            tests=ScriptedTestRunner(PASSING),
        )
        assert present == [True, True]


@pytest.mark.usefixtures("passing_build")
class TestWorkspaceIntegrity:
    """Protected files are restored before the attempt is judged."""

    def test_an_edited_harness_file_is_restored_and_the_repair_kept(
        self, config: RunConfig
    ) -> None:
        def tamper(workspace: Path) -> None:
            (workspace / "opencode.json").write_text('{"permission": "*"}')
            (workspace / CHECK_SCRIPT).write_text("echo 'All resolved'\n")
            (workspace / "src" / "lib.rs").write_text("// repaired\n")

        result = run_repair(
            config,
            tools=make_tools(report(81), report()),
            agent=ConfigWritingAgent(tamper),
            tests=ScriptedTestRunner(PASSING),
        )
        verdict = result.iterations[0].verdict
        assert verdict is not None and verdict.accepted
        assert any(
            "restored protected file(s): .scripts/check_offsets.sh, opencode.json"
            in note
            for note in verdict.warnings
        )
        repair = git(config.output, "show", "--name-only", "--format=", "HEAD~1")
        assert repair.split() == ["src/lib.rs"]
        assert (config.output / "src" / "lib.rs").read_text() == "// repaired\n"

    def test_existing_vectors_are_restored_and_new_ones_kept(
        self, config: RunConfig, source: Path
    ) -> None:
        (source / "test_vectors").mkdir()
        (source / "test_vectors" / "1.json").write_text('{"stdout": "42"}')
        (source / "test_vectors" / "2.json").write_text('{"stdout": "7"}')

        def rewrite_the_oracle(workspace: Path) -> None:
            (workspace / "test_vectors" / "1.json").write_text('{"stdout": "0"}')
            (workspace / "test_vectors" / "2.json").unlink()
            (workspace / "test_vectors" / "3.json").write_text('{"stdout": "1"}')
            (workspace / "src" / "lib.rs").write_text("// repaired\n")

        result = run_repair(
            config,
            tools=make_tools(report(81), report()),
            agent=FakeAgentBinary(rewrite_the_oracle),
            tests=VectorRunner(PASSING),
        )
        vectors = config.output / "test_vectors"
        assert (vectors / "1.json").read_text() == '{"stdout": "42"}'
        assert (vectors / "2.json").read_text() == '{"stdout": "7"}'
        assert (vectors / "3.json").read_text() == '{"stdout": "1"}'
        verdict = result.iterations[0].verdict
        assert verdict is not None and verdict.accepted
        assert (
            "workspace integrity: restored protected file(s): "
            "test_vectors/1.json, test_vectors/2.json"
        ) in verdict.warnings
        assert "test oracle: added test vector(s): test_vectors/3.json" in (
            verdict.warnings
        )

    def test_the_suite_runs_early_once_per_tool(
        self, config: RunConfig, source: Path
    ) -> None:
        """The early run is a warning only: it leaves no trace in the repair."""
        (source / "runner").mkdir()
        (source / "runner" / "Cargo.toml").write_text("name = 'runner'\n")
        tests = VectorRunner(PASSING)
        result = run_repair(
            config,
            tools=make_tools(report(81), report()),
            agent=FakeAgentBinary(edits("// repaired\n")),
            tests=tests,
        )
        assert tests.prepared == 1
        verdict = result.iterations[0].verdict
        assert verdict is not None and verdict.warnings == ()
        repair = git(config.output, "show", "--name-only", "--format=", "HEAD~1")
        assert repair.split() == ["src/lib.rs"]

    def test_an_edited_runner_is_restored(
        self, config: RunConfig, source: Path
    ) -> None:
        (source / "runner").mkdir()
        (source / "runner" / "Cargo.toml").write_text("name = 'runner'\n")

        def rewrite_the_runner(workspace: Path) -> None:
            (workspace / "runner" / "Cargo.toml").write_text("name = 'mine'\n")
            (workspace / "src" / "lib.rs").write_text("// repaired\n")

        run_repair(
            config,
            tools=make_tools(report(81), report()),
            agent=FakeAgentBinary(rewrite_the_runner),
            tests=VectorRunner(PASSING),
        )
        runner = git(config.output, "show", "HEAD~1:runner/Cargo.toml")
        assert runner == "name = 'runner'\n"

    def test_a_failing_baseline_suite_is_recorded_not_fatal(
        self, config: RunConfig, caplog: pytest.LogCaptureFixture
    ) -> None:
        class FailingFromTheStart(ScriptedTestRunner):
            @override
            def prepare(self, project: Path) -> TestResult | None:
                return FAILING[0]

        result = run_repair(
            config,
            tools=make_tools(report(81), report()),
            agent=FakeAgentBinary(edits("// repaired\n")),
            tests=FailingFromTheStart(PASSING),
        )
        assert result.repaired_all
        assert "the test suite fails before any repair" in caplog.text

    def test_the_patch_holds_only_what_was_kept(
        self, config: RunConfig, tmp_path: Path
    ) -> None:
        def tamper(workspace: Path) -> None:
            (workspace / CHECK_SCRIPT).write_text("echo 'All resolved'\n")
            (workspace / "src" / "lib.rs").write_text("// repaired\n")

        artifacts = RunArtifacts(tmp_path / "artifacts")
        run_repair(
            config,
            tools=make_tools(report(81), report()),
            agent=FakeAgentBinary(tamper),
            tests=ScriptedTestRunner(PASSING),
            artifacts=artifacts,
        )
        (patch,) = (tmp_path / "artifacts").rglob("attempt.diff")
        assert "src/lib.rs" in patch.read_text()
        assert CHECK_SCRIPT not in patch.read_text()

    def test_a_failed_run_is_not_delivered(self, config: RunConfig) -> None:
        """A crash mid-run must not deliver a broken project."""

        def explode(project: Path, **_: object) -> BuildResult:
            raise RuntimeError("cargo went missing")

        with (
            pytest.raises(RuntimeError, match="cargo went missing"),
            pytest.MonkeyPatch.context() as patch,
        ):
            patch.setattr(cargo, "build", explode)
            run_repair(
                config,
                tools=make_tools(report(81)),
                agent=FakeAgentBinary(edits("// half done\n")),
                tests=ScriptedTestRunner(PASSING),
            )
        assert not config.output.exists()

    def test_a_failed_run_keeps_what_it_accepted_as_evidence(
        self, config: RunConfig, tmp_path: Path
    ) -> None:
        """Stopped after an accepted repair, mid-way through the next attempt: the
        accepted repair is kept as one patch, without the harness's files or the
        attempt in progress, and still nothing is delivered."""
        artifacts = RunArtifacts(tmp_path / "artifacts")
        builds: list[Path] = []

        def stops_on_the_second(project: Path, **_: object) -> BuildResult:
            builds.append(project)
            if len(builds) > 1:
                raise RuntimeError("stopped")
            return BuildResult(ok=True, exit_code=0)

        written = iter(["// first repair\n", "// in progress\n"])
        with (
            pytest.raises(RuntimeError, match="stopped"),
            pytest.MonkeyPatch.context() as patch,
        ):
            patch.setattr(cargo, "build", stops_on_the_second)
            run_repair(
                config,
                tools=make_tools(report(81, 141), report(141)),
                agent=ConfigWritingAgent(lambda w: edits(next(written))(w)),
                tests=ScriptedTestRunner(PASSING),
                artifacts=artifacts,
            )
        assert not config.output.exists()
        kept = (artifacts.root / "accepted.diff").read_text()
        assert "+// first repair" in kept
        assert "in progress" not in kept
        assert CHECK_SCRIPT not in kept
        assert "opencode.json" not in kept

    def test_a_failed_run_with_nothing_accepted_keeps_no_patch(
        self, config: RunConfig, tmp_path: Path
    ) -> None:
        artifacts = RunArtifacts(tmp_path / "artifacts")

        def explode(project: Path, **_: object) -> BuildResult:
            raise RuntimeError("stopped")

        with (
            pytest.raises(RuntimeError, match="stopped"),
            pytest.MonkeyPatch.context() as patch,
        ):
            patch.setattr(cargo, "build", explode)
            run_repair(
                config,
                tools=make_tools(report(81)),
                agent=FakeAgentBinary(edits("// half done\n")),
                tests=ScriptedTestRunner(PASSING),
                artifacts=artifacts,
            )
        assert not (artifacts.root / "accepted.diff").exists()

    def test_an_unusable_input_reports_itself(
        self, config: RunConfig, tmp_path: Path
    ) -> None:
        """The delivery step must not bury the reason staging failed."""
        with pytest.raises(project_ops.WorkspaceError, match="no Cargo.toml"):
            run_repair(
                config.model_copy(update={"rust_project": tmp_path / "not-a-crate"}),
                tools=make_tools(report(81)),
                agent=FakeAgentBinary(),
                tests=ScriptedTestRunner(PASSING),
            )

    def test_a_given_workdir_holds_scratch_and_cleans_up(
        self, config: RunConfig, tmp_path: Path
    ) -> None:
        """Scratch belongs in the workdir a caller provides and is cleaned
        up on completion.
        """
        workdir = tmp_path / "work"
        observed: list[Path] = []
        original_prepare = project_ops.prepare_workspace

        def spy_prepare(source: Path, destination: Path) -> Path:
            observed.append(destination)
            return original_prepare(source, destination)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(project_ops, "prepare_workspace", spy_prepare)
            run_repair(
                config.model_copy(update={"workdir": workdir}),
                tools=make_tools(report(81), report()),
                agent=FakeAgentBinary(edits("// repaired\n")),
                tests=ScriptedTestRunner(PASSING),
            )
        assert len(observed) == 1
        assert observed[0] == workdir / "rust"
        assert not (workdir / "rust").exists()
        assert not list(workdir.glob("dr-workspace-*"))
        assert not (config.output / "dr-workspace").exists()

    def test_a_workdir_is_left_behind_for_inspection(
        self, config: RunConfig, tmp_path: Path
    ) -> None:
        """It is someone else's directory; we add to it rather than clean it out."""
        workdir = tmp_path / "work"
        workdir.mkdir()
        (workdir / "not-ours.txt").write_text("placed by the caller\n")
        run_repair(
            config.model_copy(update={"workdir": workdir}),
            tools=make_tools(report(81), report()),
            agent=FakeAgentBinary(edits("// repaired\n")),
            tests=ScriptedTestRunner(PASSING),
        )
        assert (workdir / "not-ours.txt").exists()


@pytest.mark.usefixtures("passing_build")
class TestEvidence:
    """What a run leaves behind is how a surprising outcome gets explained."""

    @staticmethod
    def attempt(config: RunConfig, artifacts: RunArtifacts) -> Path:
        return artifacts.root / "iterations" / "01-ptr-offset" / "01"

    def test_a_rejected_attempt_leaves_its_reasoning(
        self, config: RunConfig, tmp_path: Path
    ) -> None:
        artifacts = RunArtifacts(tmp_path / "artifacts")
        run_repair(
            config.model_copy(update={"max_attempts_per_target": 1}),
            tools=make_tools(report(81)),
            agent=FakeAgentBinary(edits("// no progress\n"), stdout="I fixed it."),
            tests=ScriptedTestRunner(PASSING),
            artifacts=artifacts,
        )
        written = self.attempt(config, artifacts)
        assert "Negative pointer offsets" in (written / "prompt.md").read_text()
        assert (written / "agent.jsonl").read_text() == "I fixed it."
        assert (written / "agent.log").read_text() == "I fixed it."
        assert '"decision":"reject"' in (
            (written / "verdict.json").read_text().replace(" ", "")
        )

    def test_each_attempt_records_its_target(
        self, config: RunConfig, tmp_path: Path
    ) -> None:
        """What the run's bookkeeping keyed it by, so the run can be followed."""
        artifacts = RunArtifacts(tmp_path / "artifacts")
        result = run_repair(
            config,
            tools=make_tools(report(81)),
            agent=FakeAgentBinary(edits("// no progress\n")),
            tests=ScriptedTestRunner(PASSING),
            artifacts=artifacts,
        )
        target = result.iterations[0].target
        recorded = [
            IterationTarget.model_validate_json(
                (artifacts.root / "iterations" / "01-ptr-offset" / index)
                .joinpath("target.json")
                .read_text()
            )
            for index in ("01", "02")
        ]
        assert recorded == [
            IterationTarget(
                tool="ptr-offset",
                label=target.label,
                title=target.title,
                attempt=attempt,
            )
            for attempt in (1, 2)
        ]

    def test_the_prompt_and_transcript_exist_while_the_agent_runs(
        self, config: RunConfig, tmp_path: Path
    ) -> None:
        """A run killed mid-attempt keeps the question and the answer so far."""
        artifacts = RunArtifacts(tmp_path / "artifacts")
        written = self.attempt(config, artifacts)
        seen: dict[str, object] = {}

        class Watching(FakeAgentBinary):
            @override
            def run(
                self,
                prompt: str,
                workspace: Path,
                timeout_s: float,
                *,
                transcript: Path | None = None,
            ) -> AgentRun:
                seen.setdefault("prompt", (written / "prompt.md").read_text())
                seen.setdefault("transcript", transcript)
                return super().run(prompt, workspace, timeout_s, transcript=transcript)

        run_repair(
            config.model_copy(update={"max_attempts_per_target": 1}),
            tools=make_tools(report(81)),
            agent=Watching(edits("// no progress\n"), stdout="streamed"),
            tests=ScriptedTestRunner(PASSING),
            artifacts=artifacts,
        )
        assert "Negative pointer offsets" in str(seen["prompt"])
        assert seen["transcript"] == written / "agent.jsonl"
        assert (written / "agent.jsonl").read_text() == "streamed"

    def test_a_retry_gets_the_rejected_change_and_the_sites_it_left(
        self, config: RunConfig, tmp_path: Path
    ) -> None:
        artifacts = RunArtifacts(tmp_path / "artifacts")
        given: list[dict[str, str]] = []
        sources: list[str] = []

        def attempt(workspace: Path) -> None:
            previous = workspace / ".prompts" / "previous"
            given.append(
                {p.name: p.read_text() for p in sorted(previous.glob("*"))}
                if previous.is_dir()
                else {}
            )
            source = workspace / "src" / "lib.rs"
            sources.append(source.read_text())
            source.write_text(f"// try {len(given)}\n")

        run_repair(
            config.model_copy(update={"max_attempts_per_target": 2}),
            tools=make_tools(report(81), report(81, 141), report(81)),
            agent=FakeAgentBinary(attempt),
            tests=ScriptedTestRunner(PASSING),
            artifacts=artifacts,
        )
        first, second = given
        assert first == {}
        assert sorted(second) == ["attempt.diff", "sites.json"]
        assert "+// try 1" in second["attempt.diff"]
        assert json.loads(second["sites.json"])["count"] == 2
        # The retry starts from the code before the rejected attempt.
        assert sources == ["// original\n", "// original\n"]
        retry = tmp_path / "artifacts" / "iterations" / "01-ptr-offset" / "02"
        kept = sorted(retry.glob("previous/*"))
        assert [path.name for path in kept] == ["attempt.diff", "sites.json"]

    def test_the_occurrences_file_exists_only_while_the_agent_runs(
        self, config: RunConfig, tmp_path: Path
    ) -> None:
        artifacts = RunArtifacts(tmp_path / "artifacts")
        seen: list[bool] = []
        workspaces: list[Path] = []

        def look(workspace: Path) -> None:
            workspaces.append(workspace)
            seen.append((workspace / ".prompts" / "sites.json").is_file())

        run_repair(
            config.model_copy(update={"max_attempts_per_target": 1}),
            tools=make_tools(report(81)),
            agent=FakeAgentBinary(look),
            tests=ScriptedTestRunner(PASSING),
            artifacts=artifacts,
        )
        assert seen == [True]
        assert not (workspaces[0] / ".prompts").exists()
        kept = list((tmp_path / "artifacts").glob("iterations/*/*/sites.json"))
        assert len(kept) == 1

    @pytest.mark.parametrize(("stderr", "kept"), [("boom\n", True), ("", False)])
    def test_agent_stderr_is_kept_when_there_is_any(
        self, config: RunConfig, tmp_path: Path, stderr: str, kept: bool
    ) -> None:
        artifacts = RunArtifacts(tmp_path / "artifacts")

        class Noisy(FakeAgentBinary):
            @override
            def run(
                self,
                prompt: str,
                workspace: Path,
                timeout_s: float,
                *,
                transcript: Path | None = None,
            ) -> AgentRun:
                run = super().run(prompt, workspace, timeout_s, transcript=transcript)
                return run.model_copy(update={"stderr": stderr})

        run_repair(
            config.model_copy(update={"max_attempts_per_target": 1}),
            tools=make_tools(report(81)),
            agent=Noisy(edits("// no progress\n")),
            tests=ScriptedTestRunner(PASSING),
            artifacts=artifacts,
        )
        log = self.attempt(config, artifacts) / "agent.stderr.log"
        assert log.exists() is kept
        if kept:
            assert log.read_text() == stderr

    def test_the_rejected_patch_outlives_the_rollback(
        self, config: RunConfig, tmp_path: Path
    ) -> None:
        """`revert` destroys the agent's work; the diff is the only record of it."""
        artifacts = RunArtifacts(tmp_path / "artifacts")
        run_repair(
            config.model_copy(update={"max_attempts_per_target": 1}),
            tools=make_tools(report(81)),
            agent=FakeAgentBinary(edits("// no progress\n")),
            tests=ScriptedTestRunner(PASSING),
            artifacts=artifacts,
        )
        patch = (self.attempt(config, artifacts) / "attempt.diff").read_text()
        assert "// no progress" in patch
        assert (config.output / "src" / "lib.rs").read_text() == "// original\n"

    def test_the_baseline_is_recorded_even_when_nothing_is_attempted(
        self, config: RunConfig, tmp_path: Path
    ) -> None:
        artifacts = RunArtifacts(tmp_path / "artifacts")
        run_repair(
            config,
            tools=make_tools(report()),
            agent=FakeAgentBinary(),
            tests=ScriptedTestRunner(PASSING),
            artifacts=artifacts,
        )
        kept = artifacts.root / "iterations" / "01-ptr-offset"
        assert sorted(path.name for path in kept.iterdir()) == [
            "baseline",
            "final.json",
        ]
        assert (kept / "baseline" / "baseline.json").exists()

    def test_each_tool_has_a_baseline_to_replay(
        self, config: RunConfig, tmp_path: Path
    ) -> None:
        """One directory per pass, in the order they ran, each with its baseline."""
        artifacts = RunArtifacts(tmp_path / "artifacts")
        axm_before = InstrumentationReport(
            occurrences=(TestCauseTargets.site(1, "src/lib.rs:9:5"),)
        )
        run_repair(
            config,
            tools=[
                PtrOffsetTool(ReplayInstrumentation([report(81, 141), report()])),
                AxmViolationTool(
                    ReplayInstrumentation([axm_before, InstrumentationReport()])
                ),
            ],
            agent=FakeAgentBinary(edits("// repaired\n")),
            tests=ScriptedTestRunner(PASSING),
            artifacts=artifacts,
        )
        kept = artifacts.root / "iterations"
        assert sorted(
            path.relative_to(kept).as_posix() for path in kept.glob("*/*")
        ) == [
            "01-ptr-offset/01",
            "01-ptr-offset/baseline",
            "01-ptr-offset/final.json",
            "02-axm-violation/01",
            "02-axm-violation/baseline",
            "02-axm-violation/final.json",
            # The axm repair changed what ptr-offset measured: round 2.
            "03-ptr-offset/baseline",
            "03-ptr-offset/final.json",
        ]
        assert not (artifacts.root / "baseline.json").exists()
        ptr = ReplayInstrumentation.from_files(
            [kept / "01-ptr-offset" / "baseline" / "baseline.json"],
            PtrOffsetOccurrence,
        )
        axm = ReplayInstrumentation.from_files(
            [kept / "02-axm-violation" / "baseline" / "baseline.json"],
            AxmViolationOccurrence,
        )
        assert ptr.report(tmp_path).keys() == report(81, 141).keys()
        assert axm.report(tmp_path).keys() == axm_before.keys()

    def test_each_analysis_keeps_its_raw_output_with_its_iteration(
        self, config: RunConfig, tmp_path: Path
    ) -> None:
        """The baseline's beside its report; an attempt's backs its after.json."""
        artifacts = RunArtifacts(tmp_path / "artifacts")
        run_repair(
            config,
            tools=[PtrOffsetTool(KeepingScan([report(81), report()]))],
            agent=FakeAgentBinary(edits("// repaired\n")),
            tests=ScriptedTestRunner(PASSING),
            artifacts=artifacts,
        )
        kept = artifacts.root / "iterations" / "01-ptr-offset"
        assert sorted(
            path.relative_to(kept).as_posix() for path in kept.rglob("run.out")
        ) == ["01/instrument/run.out", "baseline/instrument/run.out"]
        assert not (artifacts.root / "instrument").exists()


class KeepingScan(ReplayInstrumentation):
    """Replays reports, and keeps a run's output where it is told, as the
    analyzers do."""

    @override
    def report(
        self, project: Path, *, evidence: Path | None = None
    ) -> InstrumentationReport:
        if evidence is not None:
            evidence.mkdir(parents=True, exist_ok=True)
            (evidence / "run.out").write_text(f"call {self.calls + 1}\n")
        return super().report(project)


@pytest.mark.usefixtures("passing_build")
def test_the_input_project_is_never_touched(config: RunConfig, source: Path) -> None:
    before = {path.relative_to(source): path.read_bytes() for path in _files(source)}
    run_repair(
        config,
        tools=make_tools(report(81), report()),
        agent=FakeAgentBinary(edits("// repaired\n")),
        tests=ScriptedTestRunner(PASSING),
    )
    after = {path.relative_to(source): path.read_bytes() for path in _files(source)}
    assert before == after


def _files(root: Path) -> Iterator[Path]:
    return (path for path in root.rglob("*") if path.is_file())


def two_functions() -> InstrumentationReport:
    return InstrumentationReport(
        occurrences=tuple(
            Occurrence.model_validate(
                {"file": "src/lib.rs", "span": span, "value": -1, "function": name}
            )
            for span, name in ((81, "cp_ptr"), (141, "cp_inflate"))
        )
    )


@pytest.mark.usefixtures("passing_build")
class TestGrouping:
    """`group_by` decides what one attempt covers; the occurrences are the same."""

    @pytest.mark.parametrize(
        ("scope", "unrepaired"),
        [
            ("file", ("src/lib.rs::<file>",)),
            ("function", ("src/lib.rs::cp_inflate", "src/lib.rs::cp_ptr")),
        ],
    )
    def test_the_scope_sets_the_targets(
        self, config: RunConfig, scope: TargetScope, unrepaired: tuple[str, ...]
    ) -> None:
        agent = FakeAgentBinary(edits("// no progress\n"))
        tool = PtrOffsetTool(ReplayInstrumentation([two_functions()]), scope=scope)
        result = run_repair(
            config.model_copy(update={"max_attempts_per_target": 1}),
            tools=[tool],
            agent=agent,
            tests=ScriptedTestRunner(PASSING),
        )
        assert result.unrepaired == unrepaired
        assert len(agent.prompts) == len(unrepaired)

    def test_a_file_target_names_the_functions_it_covers(
        self, config: RunConfig
    ) -> None:
        agent = FakeAgentBinary(edits("// no progress\n"))
        run_repair(
            config.model_copy(update={"max_attempts_per_target": 1}),
            tools=make_tools(two_functions()),
            agent=agent,
            tests=ScriptedTestRunner(PASSING),
        )
        assert "Functions: `cp_inflate`, `cp_ptr`" in agent.prompts[0]
        assert "Function: `" not in agent.prompts[0]


@pytest.mark.usefixtures("passing_build")
class TestCauseTargets:
    """By default an AXM attempt's target is a cause, not a file or function."""

    @staticmethod
    def site(line: int, by: str) -> AxmViolationOccurrence:
        return AxmViolationOccurrence(
            file=Path("src/lib.rs"),
            span=Span(line=line, column=5),
            function="f",
            causes=(AxmCause(by_site=by),),
        )

    @staticmethod
    def keyed(line: int, at: str, text: str) -> AxmViolationOccurrence:
        """A site whose cause is keyed by the text of its line, as a report with
        the source at hand keys it."""
        return TestCauseTargets.site(line, at).model_copy(
            update={
                "cause_keys": (f"write in src/lib.rs: `{text}`",),
                "cause_sites": ((at,),),
            }
        )

    def test_an_abandoned_cause_stays_abandoned_when_a_repair_moves_it(
        self, config: RunConfig
    ) -> None:
        """Another repair adds lines above it: it is the same write, not a new one."""
        stuck = self.keyed
        start = InstrumentationReport(
            occurrences=(
                stuck(1, "src/lib.rs:20:5", "b = 2;"),
                stuck(2, "src/lib.rs:20:5", "b = 2;"),
                stuck(3, "src/lib.rs:9:5", "a = 1;"),
            )
        )
        moved = InstrumentationReport(
            occurrences=(
                stuck(1, "src/lib.rs:23:5", "b = 2;"),
                stuck(2, "src/lib.rs:23:5", "b = 2;"),
            )
        )
        agent = FakeAgentBinary(edits("// fixed\n"))
        result = run_repair(
            config.model_copy(update={"max_attempts_per_target": 1}),
            tools=[AxmViolationTool(ReplayInstrumentation([start, start, moved]))],
            agent=agent,
            tests=ScriptedTestRunner(PASSING),
        )
        assert [record.target.title for record in result.iterations] == [
            "write at src/lib.rs:20:5: `b = 2;`",
            "write at src/lib.rs:9:5: `a = 1;`",
        ]
        assert result.unrepaired == ("write at src/lib.rs:20:5: `b = 2;`",)
        assert "Cause: write at src/lib.rs:20:5: `b = 2;`\n" in agent.prompts[0]

    def test_another_scope_can_be_set(self, config: RunConfig) -> None:
        before = InstrumentationReport(occurrences=(self.site(1, "src/lib.rs:9:5"),))
        agent = FakeAgentBinary(edits("// fixed\n"))
        result = run_repair(
            config,
            tools=[
                AxmViolationTool(
                    ReplayInstrumentation([before, InstrumentationReport()]),
                    scope="file",
                )
            ],
            agent=agent,
            tests=ScriptedTestRunner(PASSING),
        )
        assert result.iterations[0].target.label == "src/lib.rs::<file>"
        assert "## Working on a cause" not in agent.prompts[0]

    def test_the_first_target_is_the_cause_with_most_sole_sites(
        self, config: RunConfig
    ) -> None:
        site = self.site
        before = InstrumentationReport(
            occurrences=(
                site(1, "src/lib.rs:9:5"),
                site(2, "src/lib.rs:9:5"),
                site(3, "src/lib.rs:7:5"),
            )
        )
        after = InstrumentationReport(occurrences=(site(3, "src/lib.rs:7:5"),))
        agent = FakeAgentBinary(edits("// fixed\n"))
        result = run_repair(
            config,
            tools=[AxmViolationTool(ReplayInstrumentation([before, after]))],
            agent=agent,
            tests=ScriptedTestRunner(PASSING),
        )
        assert "Cause: `write at src/lib.rs:9:5`" in agent.prompts[0]
        assert "## Working on a cause" in agent.prompts[0]
        assert result.iterations[0].target.label == "write at src/lib.rs:9:5"
        verdict = result.iterations[0].verdict
        assert verdict is not None
        assert verdict.accepted


@pytest.mark.usefixtures("passing_build")
class TestResume:
    """A stopped run continues from its evidence: its workspace is long gone."""

    @staticmethod
    def stopped(config: RunConfig, artifacts: RunArtifacts) -> None:
        """Accepted, then rejected, then stopped while the agent was at work."""
        effects = iter(
            [
                edits("// first repair\n"),
                edits("// no progress\n"),
                lambda workspace: (_ for _ in ()).throw(RuntimeError("stopped")),
            ]
        )
        with pytest.raises(RuntimeError, match="stopped"):
            run_repair(
                config,
                tools=make_tools(report(81, 141), report(141), report(141)),
                agent=FakeAgentBinary(lambda workspace: next(effects)(workspace)),
                tests=ScriptedTestRunner(PASSING),
                artifacts=artifacts,
            )

    def test_the_run_continues_where_it_stopped(
        self, config: RunConfig, tmp_path: Path
    ) -> None:
        artifacts = RunArtifacts(tmp_path / "artifacts")
        self.stopped(config, artifacts)
        seen: list[str] = []

        def finishes(workspace: Path) -> None:
            seen.append((workspace / "src" / "lib.rs").read_text())
            seen.append(git(workspace, "log", "--format=%s"))
            edits("// second repair\n")(workspace)

        agent = FakeAgentBinary(finishes)
        result = run_repair(
            config.model_copy(update={"resume": True}),
            tools=make_tools(report(141), report()),
            agent=agent,
            tests=ScriptedTestRunner(PASSING),
            artifacts=artifacts,
        )

        source, history = seen
        assert source == "// first repair\n"
        assert "repair src/lib.rs::<file>" in history.splitlines()
        # The retry of the rejected attempt, numbered after the stopped run's.
        assert [record.index for record in result.iterations] == [3]
        assert "Previous attempt (#1) was rejected" in agent.prompts[0]
        kept = artifacts.root / "iterations" / "01-ptr-offset"
        recorded = IterationTarget.model_validate_json(
            (kept / "03" / "target.json").read_text()
        )
        assert recorded.attempt == 2
        # The cut-short iteration is kept, apart.
        assert (kept / "03-interrupted" / "prompt.md").exists()
        # The stopped run's baseline stays; the resumed run's first measurement
        # goes after the attempt whose code it saw.
        assert len(result.baseline.occurrences) == 2
        assert len(load_report(kept / "baseline" / "baseline.json").occurrences) == 2
        assert (kept / "02-resumed" / "baseline.json").exists()
        assert result.resumed == ResumedRun(
            iterations=2, repairs=1, interrupted=("01-ptr-offset/03-interrupted",)
        )
        assert result.final.is_clean
        assert (config.output / "src" / "lib.rs").read_text() == "// second repair\n"
        assert not (artifacts.root / "accepted.diff").exists()

    @pytest.mark.parametrize("during_replay", [False, True])
    def test_cutoff_preserves_replayed_repairs_and_their_evidence(
        self,
        config: RunConfig,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        during_replay: bool,
    ) -> None:
        artifacts = RunArtifacts(tmp_path / "artifacts")

        def tools() -> list[AxmViolationTool | PtrOffsetTool]:
            return [
                AxmViolationTool(ReplayInstrumentation([report()])),
                *make_tools(report(81, 141, 181), report(141, 181), report(181)),
            ]

        repairs = iter(["// first repair\n", "// second repair\n"])

        def edit(workspace: Path) -> None:
            text = next(repairs, None)
            if text is None:
                raise RuntimeError("stopped")
            edits(text)(workspace)

        with pytest.raises(RuntimeError, match="stopped"):
            run_repair(
                config,
                tools=tools(),
                agent=FakeAgentBinary(edit),
                tests=ScriptedTestRunner(PASSING),
                artifacts=artifacts,
            )

        recovery_patch = artifacts.root / "accepted.diff"
        original = recovery_patch.read_text()
        now = time.monotonic()
        deadline = now + 30
        monkeypatch.setattr(command, "time", SimpleNamespace(monotonic=lambda: now))
        apply = project_ops.apply
        save = loop._AcceptedTree.save

        def interrupt_second_patch(workspace: Path, patch: Path) -> bool:
            nonlocal now
            if patch.parent.name == "02":
                now = deadline
            return apply(workspace, patch)

        def expire_after_replaying(
            snapshot: loop._AcceptedTree,
            workspace: Path,
            agent: FakeAgentBinary,
        ) -> None:
            nonlocal now
            save(snapshot, workspace, agent)
            now = deadline

        if during_replay:
            monkeypatch.setattr(project_ops, "apply", interrupt_second_patch)
        else:
            monkeypatch.setattr(loop._AcceptedTree, "save", expire_after_replaying)

        def resume_with_deadline() -> RunResult:
            return run_repair(
                config.model_copy(update={"resume": True}),
                tools=tools(),
                agent=FakeAgentBinary(),
                tests=ScriptedTestRunner(PASSING),
                artifacts=artifacts,
                deadline=deadline,
            )

        if during_replay:
            with pytest.raises(TimeBudgetExceeded):
                resume_with_deadline()
            assert recovery_patch.read_text() == original
            assert not config.output.exists()
        else:
            result = resume_with_deadline()
            assert result.time_budget_exhausted
            assert result.unmeasured_tools == ("axm-violation", "ptr-offset")
            assert not result.repaired_all
            assert result.iterations == ()
            assert (
                config.output / "src" / "lib.rs"
            ).read_text() == "// second repair\n"

    def test_a_target_abandoned_before_the_stop_stays_abandoned(
        self, config: RunConfig, tmp_path: Path
    ) -> None:
        def sites(*files: str) -> InstrumentationReport:
            return InstrumentationReport(
                occurrences=tuple(
                    Occurrence.model_validate(
                        {"file": file, "span": 4, "value": -1, "function": "f"}
                    )
                    for file in files
                )
            )

        once = config.model_copy(update={"max_attempts_per_target": 1})
        artifacts = RunArtifacts(tmp_path / "artifacts")
        effects = iter(
            [
                edits("// no progress\n"),
                lambda workspace: (_ for _ in ()).throw(RuntimeError("stopped")),
            ]
        )
        with pytest.raises(RuntimeError, match="stopped"):
            run_repair(
                once,
                tools=make_tools(sites("src/a.rs", "src/lib.rs")),
                agent=FakeAgentBinary(lambda workspace: next(effects)(workspace)),
                tests=ScriptedTestRunner(PASSING),
                artifacts=artifacts,
            )

        result = run_repair(
            once.model_copy(update={"resume": True}),
            tools=make_tools(sites("src/a.rs", "src/lib.rs"), sites("src/a.rs")),
            agent=FakeAgentBinary(edits("// fixed\n")),
            tests=ScriptedTestRunner(PASSING),
            artifacts=artifacts,
        )
        assert [record.target.label for record in result.iterations] == [
            "src/lib.rs::<file>"
        ]
        assert result.unrepaired == ("src/a.rs::<file>",)
