"""The CLI, which must behave exactly as the stage does.

Only the translation differs -- flags instead of an envelope -- so anything
learned here has to hold inside the pipeline too.  `test_runner.py` checks the
two against each other directly.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from dr_agent import cargo
from dr_agent import project as project_ops
from dr_agent.artifacts import LOG_NAME
from dr_agent.config import ARTIFACTS_DIRNAME, OUT_DIRNAME, WORK_DIRNAME, layout
from dr_agent.envelope import StageOutput
from dr_agent.main import main
from dr_agent.models import BuildResult
from dr_agent.runner import OUTPUT_NAME

CLEAN: dict[str, Any] = {"occurrences": []}
ONE_SITE: dict[str, Any] = {
    "occurrences": [
        {"file": "src/lib.rs", "span": 81, "value": -558, "function": "dequantize"}
    ]
}


@pytest.fixture
def source(tmp_path: Path) -> Path:
    project = tmp_path / "input"
    (project / "src").mkdir(parents=True)
    (project / "Cargo.toml").write_text("[package]\nname = 'bench'\n")
    (project / "src" / "lib.rs").write_text("// original\n")
    return project


@pytest.fixture
def passing_build(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        cargo, "build", lambda project, **_: BuildResult(ok=True, exit_code=0)
    )


class Run:
    """One CLI invocation and the run directory it produces."""

    def __init__(self, tmp_path: Path, source: Path) -> None:
        self.root = tmp_path
        self.source = source
        self.run_dir = tmp_path / "run"

    @property
    def project(self) -> Path:
        return layout(self.run_dir).project

    @property
    def artifacts(self) -> Path:
        return layout(self.run_dir).artifacts

    @property
    def work(self) -> Path:
        return layout(self.run_dir).workdir

    def reports(self, *payloads: dict[str, Any]) -> list[str]:
        paths: list[str] = []
        for index, payload in enumerate(payloads):
            path = self.root / f"report-{index}.json"
            path.write_text(json.dumps(payload))
            paths.append(str(path))
        return paths

    def invoke(self, *reports: dict[str, Any], extra: list[str] | None = None) -> int:
        argv = [
            "--rust-project",
            str(self.source),
            "--run-dir",
            str(self.run_dir),
            "--agent",
            "fake",
            "--test-runner",
            "null",
            *(extra or []),
        ]
        if reports:
            argv += ["--replay", *self.reports(*reports)]
        return main(argv)

    def result(self) -> StageOutput:
        return StageOutput.read(self.artifacts / OUTPUT_NAME)


@pytest.fixture
def run(tmp_path: Path, source: Path) -> Run:
    return Run(tmp_path, source)


class TestLayout:
    """The run directory is laid out the way the orchestrator lays out a stage."""

    def test_the_project_lands_under_rust(self, run: Run) -> None:
        run.invoke(CLEAN)
        assert (run.project / "Cargo.toml").exists()

    def test_the_two_outputs_share_out_and_scratch_does_not(self, run: Run) -> None:
        """Scratch is not an output, so it sits beside `out/`, not inside it."""
        run.invoke(CLEAN)
        assert run.project.parent.name == OUT_DIRNAME
        assert run.artifacts.parent.name == OUT_DIRNAME
        assert run.work.parent == run.run_dir
        assert not (run.run_dir / OUT_DIRNAME / WORK_DIRNAME).exists()

    def test_evidence_lands_under_artifacts(self, run: Run) -> None:
        run.invoke(CLEAN)
        for name in (LOG_NAME, "config.json", "report.json", OUTPUT_NAME):
            assert (run.artifacts / name).exists(), name

    def test_scratch_lands_under_work_and_cleans_up(self, run: Run) -> None:
        observed: list[Path] = []
        original_prepare = project_ops.prepare_workspace

        def spy_prepare(source: Path, destination: Path) -> Path:
            observed.append(destination)
            return original_prepare(source, destination)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(project_ops, "prepare_workspace", spy_prepare)
            run.invoke(CLEAN)

        assert len(observed) == 1
        assert observed[0].is_relative_to(run.work)
        assert not list(run.work.glob("dr-workspace-*"))

    def test_nothing_of_ours_is_in_the_deliverable(self, run: Run) -> None:
        """The project is what gets handed on; our bookkeeping is not part of it."""
        run.invoke(CLEAN)
        delivered = {path.name for path in run.project.iterdir()}
        assert delivered.isdisjoint({ARTIFACTS_DIRNAME, WORK_DIRNAME, ".dr_agent"})

    def test_the_input_project_is_untouched(self, run: Run) -> None:
        run.invoke(CLEAN)
        assert (run.source / "src" / "lib.rs").read_text() == "// original\n"


class TestExitCode:
    def test_a_completed_run_exits_zero(self, run: Run) -> None:
        assert run.invoke(CLEAN) == 0

    @pytest.mark.usefixtures("passing_build")
    def test_a_partial_repair_still_exits_zero(self, run: Run) -> None:
        """The residue is in `metrics`; the exit code only says whether we finished."""
        assert run.invoke(ONE_SITE, extra=["--tools", "ptr-offset"]) == 0

        metrics = run.result().metrics
        assert metrics["repaired_all"] is False
        assert metrics["remaining_occurrences"] == 1

    def test_a_run_that_cannot_start_exits_one(self, run: Run) -> None:
        run.source.joinpath("Cargo.toml").unlink()
        assert run.invoke(CLEAN) == 1

    def test_a_refused_configuration_exits_one(self, run: Run) -> None:
        assert run.invoke(CLEAN, extra=["--max-attempts", "0"]) == 1

    def test_function_targets_without_debug_info_are_refused(self, run: Run) -> None:
        extra = ["--ptr-offset-group-by", "function", "--no-debuginfo"]
        assert run.invoke(CLEAN, extra=extra) == 1


class TestTheEnvelope:
    def test_a_completed_run_is_a_success(self, run: Run) -> None:
        run.invoke(CLEAN)

        result = run.result()
        assert result.status == "success"
        assert result.error is None
        assert result.stage_id == "discipline_repair"

    def test_it_reports_where_things_went(self, run: Run) -> None:
        run.invoke(CLEAN)

        outputs = run.result().outputs
        assert outputs.rust_project == run.project
        assert outputs.artifacts_dir == run.artifacts

    def test_a_failure_says_why(self, run: Run) -> None:
        run.source.joinpath("Cargo.toml").unlink()
        run.invoke(CLEAN)

        result = run.result()
        assert result.status == "failure"
        assert "no Cargo.toml" in (result.error or "")

    def test_a_refused_configuration_still_leaves_one(self, run: Run) -> None:
        """No run means no log to write into, but an envelope is still owed."""
        run.invoke(CLEAN, extra=["--max-attempts", "0"])

        result = run.result()
        assert result.status == "failure"
        assert result.error

    def test_what_took_effect_is_reported(self, run: Run) -> None:
        run.invoke(CLEAN, extra=["--max-attempts", "3"])

        used = run.result().config_used
        assert used["agent"] == "fake"
        assert used["max_attempts_per_target"] == 3

    def test_model_flag_sets_agent_model(self, run: Run) -> None:
        run.invoke(CLEAN, extra=["--model", "opencode/x-preview-f-free"])
        used = run.result().config_used
        assert used["model"] == "opencode/x-preview-f-free"

    def test_an_unexpected_startup_exception_still_leaves_one(
        self, run: Run, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from dr_agent import runner

        def crash(*_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("unexpected startup crash")

        monkeypatch.setattr(runner, "execute", crash)
        assert run.invoke(CLEAN) == 1

        result = run.result()
        assert result.status == "failure"
        assert "unexpected startup crash" in (result.error or "")


def test_build_cli_config(tmp_path: Path) -> None:
    from dr_agent.main import build_cli_config, build_parser

    args = build_parser().parse_args(
        [
            "--rust-project",
            str(tmp_path / "in"),
            "--run-dir",
            str(tmp_path / "run"),
            "--agent",
            "fake",
            "--model",
            "test-model",
            "--max-attempts",
            "3",
            "--ptr-offset-group-by",
            "function",
            "--axm-group-by",
            "file",
        ]
    )
    config = build_cli_config(args)
    assert config.ptr_offset_group_by == "function"
    assert config.axm_group_by == "file"
    assert config.debuginfo is True
    assert (
        build_cli_config(
            build_parser().parse_args(
                ["--rust-project", "in", "--run-dir", "run", "--no-debuginfo"]
            )
        ).debuginfo
        is False
    )
    assert config.agent == "fake"
    assert config.model == "test-model"
    assert config.max_attempts_per_target == 3
    assert config.resume is False
    assert build_cli_config(
        build_parser().parse_args(
            ["--rust-project", "in", "--run-dir", "run", "--resume"]
        )
    ).resume


class TestSilence:
    def test_a_successful_run_says_nothing(
        self, run: Run, capsys: pytest.CaptureFixture[str]
    ) -> None:
        run.invoke(CLEAN)
        captured = capsys.readouterr()
        assert captured.out == ""
        assert captured.err == ""

    def test_a_failure_says_nothing_either(
        self, run: Run, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """An escaping traceback would print to the stderr the redirect restored."""
        run.source.joinpath("Cargo.toml").unlink()
        run.invoke(CLEAN)
        captured = capsys.readouterr()
        assert captured.out == ""
        assert captured.err == ""


class TestDefaults:
    def test_the_agent_is_never_the_fake_by_default(self) -> None:
        """A stand-in changes nothing and the run would still report success."""
        from dr_agent.main import build_parser

        default = build_parser().get_default("agent")
        assert default != "fake"
        assert default == "opencode"

    def test_each_tool_has_its_own_scope_by_default(self) -> None:
        from dr_agent.main import build_parser

        parser = build_parser()
        assert parser.get_default("ptr_offset_group_by") == "file"
        assert parser.get_default("axm_group_by") == "cause"


def test_the_cli_takes_test_vectors(tmp_path: Path) -> None:
    from dr_agent.main import build_cli_config, build_parser

    args = build_parser().parse_args(
        [
            "--rust-project",
            str(tmp_path / "in"),
            "--run-dir",
            str(tmp_path / "run"),
            "--test-vectors",
            str(tmp_path / "v"),
        ]
    )

    assert build_cli_config(args).test_vectors == tmp_path / "v"


class TestTimeouts:
    """Every RunConfig timeout is a flag of the same name, set as the stage sets it."""

    def test_every_timeout_has_a_flag(self) -> None:
        from dr_agent.config import RunConfig
        from dr_agent.main import build_parser

        flags = {action.dest for action in build_parser()._actions}
        fields = RunConfig.model_fields
        timeouts = {name for name in fields if name.endswith("_timeout_s")}
        assert timeouts <= flags

    def test_unset_flags_leave_the_config_defaults(self, tmp_path: Path) -> None:
        from dr_agent.config import RunConfig
        from dr_agent.main import build_cli_config, build_parser

        args = build_parser().parse_args(
            ["--rust-project", str(tmp_path / "in"), "--run-dir", str(tmp_path / "run")]
        )
        config = build_cli_config(args)
        for field in RunConfig.model_fields:
            if field.endswith("_timeout_s"):
                assert getattr(config, field) == RunConfig.model_fields[field].default

    @pytest.mark.parametrize(
        "field",
        [
            "agent_timeout_s",
            "build_timeout_s",
            "test_timeout_s",
            "test_vector_timeout_s",
            "ptr_offset_analyzer_timeout_s",
            "ptr_offset_vector_timeout_s",
            "axm_analyzer_timeout_s",
            "axm_vector_timeout_s",
        ],
    )
    def test_the_cli_sets_it_as_the_stage_does(
        self, tmp_path: Path, field: str
    ) -> None:
        from dr_agent.envelope import StageInput
        from dr_agent.main import build_cli_config, build_parser
        from dr_agent.stage import build_stage_config

        args = build_parser().parse_args(
            [
                "--rust-project",
                str(tmp_path / "in"),
                "--run-dir",
                str(tmp_path / "run"),
                f"--{field.replace('_', '-')}",
                "7.5",
            ]
        )
        stage_input = StageInput.model_validate(
            {
                "schema_version": 1,
                "run_id": "r",
                "stage_id": "discipline_repair",
                "stage_index": 2,
                "inputs": {"rust_project": str(tmp_path / "in")},
                "outputs": {"rust_project": str(tmp_path / "out")},
                "config": {field: 7.5},
                "framework": {},
            }
        )

        assert getattr(build_cli_config(args), field) == 7.5
        assert getattr(build_stage_config(stage_input), field) == 7.5


@pytest.mark.parametrize("field", ["replay", "ptr_offset_replay", "axm_replay"])
def test_the_cli_sets_a_replay_as_the_stage_does(tmp_path: Path, field: str) -> None:
    from dr_agent.envelope import StageInput
    from dr_agent.main import build_cli_config, build_parser
    from dr_agent.stage import build_stage_config

    reports = [tmp_path / "a.json", tmp_path / "b.json"]
    args = build_parser().parse_args(
        [
            "--rust-project",
            str(tmp_path / "in"),
            "--run-dir",
            str(tmp_path / "run"),
            f"--{field.replace('_', '-')}",
            *map(str, reports),
        ]
    )
    stage_input = StageInput.model_validate(
        {
            "schema_version": 1,
            "run_id": "r",
            "stage_id": "discipline_repair",
            "stage_index": 2,
            "inputs": {"rust_project": str(tmp_path / "in")},
            "outputs": {"rust_project": str(tmp_path / "out")},
            "config": {field: list(map(str, reports))},
            "framework": {},
        }
    )

    assert getattr(build_cli_config(args), field) == tuple(reports)
    assert getattr(build_stage_config(stage_input), field) == tuple(reports)


def test_the_cli_sets_the_rounds_as_the_stage_does(tmp_path: Path) -> None:
    from dr_agent.config import RunConfig
    from dr_agent.envelope import StageInput
    from dr_agent.main import build_cli_config, build_parser
    from dr_agent.stage import build_stage_config

    base = ["--rust-project", str(tmp_path / "in"), "--run-dir", str(tmp_path / "run")]
    stage_input = StageInput.model_validate(
        {
            "schema_version": 1,
            "run_id": "r",
            "stage_id": "discipline_repair",
            "stage_index": 2,
            "inputs": {"rust_project": str(tmp_path / "in")},
            "outputs": {"rust_project": str(tmp_path / "out")},
            "config": {"max_rounds": 3},
            "framework": {},
        }
    )
    default = build_cli_config(build_parser().parse_args(base)).max_rounds
    assert default == RunConfig.model_fields["max_rounds"].default == 2
    args = build_parser().parse_args([*base, "--max-rounds", "3"])
    assert build_cli_config(args).max_rounds == 3
    assert build_stage_config(stage_input).max_rounds == 3
