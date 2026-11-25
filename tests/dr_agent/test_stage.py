"""The stage entry point, against `proctor/docs/stage-contract.md`.

Every path must end in an envelope: a stack trace and no `stage_output.json` is
a contract violation, and the orchestrator reads `error` to decide whether the
pipeline goes on.
"""

from __future__ import annotations

import json
import time
import tomllib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from dr_agent import cargo, command, runner
from dr_agent import project as project_ops
from dr_agent.agents.fake import FakeAgentBinary
from dr_agent.artifacts import LOG_NAME
from dr_agent.config import RunConfig
from dr_agent.envelope import StageInput, StageOutput
from dr_agent.instrument import (
    InstrumentationError,
    ReplayInstrumentation,
    parse_report,
)
from dr_agent.models import BuildResult, InstrumentationReport
from dr_agent.runner import OUTPUT_NAME, STAGE_ID, STAGE_VERSION, Terminated
from dr_agent.stage import build_stage_config, main
from dr_agent.tools.axm_violation.discipline import AxmViolationTool
from dr_agent.tools.ptr_offset.discipline import PtrOffsetTool

CLEAN: dict[str, Any] = {"occurrences": []}
ONE_SITE: dict[str, Any] = {
    "occurrences": [
        {"file": "src/lib.rs", "span": 81, "value": -558, "function": "dequantize"}
    ]
}


@pytest.fixture
def source(tmp_path: Path) -> Path:
    project = tmp_path / "in" / "rust"
    (project / "src").mkdir(parents=True)
    (project / "Cargo.toml").write_text("[package]\nname = 'bench'\n")
    (project / "src" / "lib.rs").write_text("// original\n")
    (project / "proctor.toml").write_text('target_kind = "library"\n')
    return project


@pytest.fixture
def passing_build(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        cargo, "build", lambda project, **_: BuildResult(ok=True, exit_code=0)
    )


class Envelope:
    """One stage invocation, laid out the way the orchestrator lays it out."""

    def __init__(self, tmp_path: Path, source: Path) -> None:
        self.root = tmp_path
        self.source = source
        self.rust_out = tmp_path / "out" / "rust"
        self.artifacts = tmp_path / "out" / "artifacts"
        self.workdir = tmp_path / "work"
        self.artifacts.mkdir(parents=True)
        self.workdir.mkdir(parents=True)
        self.input = tmp_path / "stage_input.json"
        self.output = tmp_path / "stage_output.json"

    def write(
        self, *, no_fail: bool = False, timeout_s: int | None = None, **overrides: Any
    ) -> Envelope:
        payload: dict[str, Any] = {
            "schema_version": 1,
            "run_id": "test-run",
            "stage_id": "discipline_repair",
            "stage_index": 3,
            "item": "Public-Tests/B01_organic/dequantize_granule_lib",
            "inputs": {
                "c_project": None,
                "rust_project": str(self.source),
                "test_package": None,
                "rule_set": None,
            },
            "outputs": {
                "rust_project": str(self.rust_out),
                "rule_set": None,
                "artifacts_dir": str(self.artifacts),
            },
            "framework": {
                "workdir": str(self.workdir),
                "no_fail": no_fail,
                "timeout_s": timeout_s,
            },
        }
        config_payload = {"agent": "fake", "test_runner": "null"}
        if "config" in overrides:
            config_payload.update(overrides.pop("config"))
        payload["config"] = config_payload
        payload.update(overrides)
        self.input.write_text(json.dumps(payload))
        return self

    def reports(self, *payloads: dict[str, Any]) -> list[str]:
        paths: list[str] = []
        for index, payload in enumerate(payloads):
            path = self.root / f"report-{index}.json"
            path.write_text(json.dumps(payload))
            paths.append(str(path))
        return paths

    def run(self) -> int:
        return main(["--input", str(self.input), "--output", str(self.output)])

    def result(self) -> StageOutput:
        return StageOutput.read(self.output)


@pytest.fixture
def envelope(tmp_path: Path, source: Path) -> Envelope:
    return Envelope(tmp_path, source)


class TestASuccessfulRun:
    @pytest.mark.parametrize("no_fail", [False, True])
    def test_a_clean_project_still_produces_the_output(
        self, envelope: Envelope, no_fail: bool
    ) -> None:
        """The orchestrator named a destination; we honour it even with no work."""
        envelope.write(
            no_fail=no_fail,
            config={"agent": "fake", "replay": envelope.reports(CLEAN)},
        )
        assert envelope.run() == 0

        result = envelope.result()
        assert result.status == "success"
        assert result.error is None
        assert (envelope.rust_out / "Cargo.toml").exists()

    def test_the_stage_id_echoes_the_input(self, envelope: Envelope) -> None:
        envelope.write(
            stage_id="discipline_repair_v2",
            config={"agent": "fake", "replay": envelope.reports(CLEAN)},
        )
        envelope.run()
        assert envelope.result().stage_id == "discipline_repair_v2"

    def test_the_reported_outputs_are_where_things_went(
        self, envelope: Envelope
    ) -> None:
        envelope.write(config={"agent": "fake", "replay": envelope.reports(CLEAN)})
        envelope.run()

        outputs = envelope.result().outputs
        assert outputs.rust_project == envelope.rust_out
        assert outputs.artifacts_dir == envelope.artifacts

    def test_the_input_project_is_untouched(self, envelope: Envelope) -> None:
        envelope.write(config={"agent": "fake", "replay": envelope.reports(CLEAN)})
        envelope.run()
        assert (envelope.source / "src" / "lib.rs").read_text() == "// original\n"

    def test_the_manifest_travels_with_the_project(self, envelope: Envelope) -> None:
        """Case A changes no wrappers, so proctor.toml passes through unedited."""
        envelope.write(config={"agent": "fake", "replay": envelope.reports(CLEAN)})
        envelope.run()
        assert (envelope.rust_out / "proctor.toml").read_text() == (
            'target_kind = "library"\n'
        )


class TestPlacement:
    """Nothing of ours belongs in the deliverable or in the input tree."""

    def test_evidence_goes_to_the_artifacts_dir(self, envelope: Envelope) -> None:
        envelope.write(config={"agent": "fake", "replay": envelope.reports(CLEAN)})
        envelope.run()

        assert (envelope.artifacts / LOG_NAME).exists()
        assert (envelope.artifacts / "config.json").exists()
        assert (envelope.artifacts / "report.json").exists()
        assert not (envelope.rust_out / "artifacts").exists()

    def test_the_log_is_named_relative_to_the_artifacts_dir(
        self, envelope: Envelope
    ) -> None:
        envelope.write(config={"agent": "fake", "replay": envelope.reports(CLEAN)})
        envelope.run()

        logs = envelope.result().logs
        assert logs == (LOG_NAME,)
        assert (envelope.artifacts / logs[0]).exists()

    def test_scratch_goes_to_the_framework_workdir_and_cleans_up(
        self, envelope: Envelope
    ) -> None:
        observed: list[Path] = []
        original_prepare = project_ops.prepare_workspace

        def spy_prepare(source: Path, destination: Path) -> Path:
            observed.append(destination)
            return original_prepare(source, destination)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(project_ops, "prepare_workspace", spy_prepare)
            envelope.write(config={"agent": "fake", "replay": envelope.reports(CLEAN)})
            envelope.run()

        assert len(observed) == 1
        assert observed[0] == envelope.workdir / "rust"
        assert not (envelope.workdir / "rust").exists()

    def test_workdir_is_swept_clean_preserving_nested_artifacts(
        self, envelope: Envelope
    ) -> None:
        nested_artifacts = envelope.workdir / "artifacts"
        nested_artifacts.mkdir(parents=True)
        (envelope.workdir / "stray.txt").write_text("hello")
        envelope.write(
            outputs={
                "rust_project": str(envelope.rust_out),
                "rule_set": None,
                "artifacts_dir": str(nested_artifacts),
            },
            config={"agent": "fake", "replay": envelope.reports(CLEAN)},
        )
        assert envelope.run() == 0
        assert not (envelope.workdir / "stray.txt").exists()
        assert not (envelope.workdir / "rust").exists()
        assert (nested_artifacts / LOG_NAME).exists()

    def test_evidence_falls_back_beside_the_output(self, envelope: Envelope) -> None:
        """artifacts_dir is optional in the envelope, so we need somewhere to go."""
        envelope.write(
            outputs={
                "rust_project": str(envelope.rust_out),
                "rule_set": None,
                "artifacts_dir": None,
            },
            config={"agent": "fake", "replay": envelope.reports(CLEAN)},
        )
        assert envelope.run() == 0
        assert (envelope.rust_out.parent / "artifacts" / LOG_NAME).exists()


@pytest.mark.usefixtures("passing_build")
class TestPartialRepair:
    @pytest.mark.parametrize("no_fail", [False, True])
    def test_occurrences_left_behind_are_reported_not_failed(
        self, envelope: Envelope, no_fail: bool
    ) -> None:
        """The project still builds, so a partial repair is worth passing on."""
        envelope.write(
            no_fail=no_fail,
            config={
                "agent": "fake",
                "tools": ["ptr-offset"],
                "replay": envelope.reports(ONE_SITE),
            },
        )
        assert envelope.run() == 0

        result = envelope.result()
        assert result.status == "success"
        assert result.metrics["baseline_occurrences"] == 1
        assert result.metrics["remaining_occurrences"] == 1
        assert result.metrics["repaired_all"] is False
        assert result.metrics["unrepaired_targets"] == 1
        assert result.metrics["iterations"] == 2

    def test_a_full_repair_says_so(self, envelope: Envelope) -> None:
        envelope.write(
            config={
                "agent": "fake",
                "tools": ["ptr-offset"],
                "replay": envelope.reports(ONE_SITE, CLEAN),
            }
        )
        envelope.run()

        metrics = envelope.result().metrics
        assert metrics["repaired_all"] is True
        assert metrics["remaining_occurrences"] == 0
        assert metrics["iterations"] == 1


class TestTimeBudget:
    @pytest.mark.parametrize("repairs", [0, 1])
    def test_expiry_during_an_attempt_publishes_only_accepted_repairs(
        self, envelope: Envelope, monkeypatch: pytest.MonkeyPatch, repairs: int
    ) -> None:
        now = time.monotonic()
        monkeypatch.setattr(command, "time", SimpleNamespace(monotonic=lambda: now))
        (envelope.source / ".gitignore").write_text("src/ignored.rs\n")
        (envelope.source / "src" / "ignored.rs").write_text("// ignored input\n")
        (envelope.source / "src" / "unused.rs").touch()

        attempts = 0

        def edit(workspace: Path) -> None:
            nonlocal attempts, now
            attempts += 1
            source = workspace / "src" / "lib.rs"
            if attempts <= repairs:
                source.write_text("// accepted\n")
                (workspace / "src" / "ignored.rs").write_text(
                    "// accepted dependency\n"
                )
                (workspace / "src" / "unused.rs").unlink()
            else:
                source.write_text("// interrupted\n")
                (workspace / "src" / "unfinished.rs").touch()
                (workspace / "src" / "ignored.rs").write_text("// interrupted\n")
                (workspace / ".git" / "index.lock").touch()
                now += 91

        monkeypatch.setattr(runner, "get_agent", lambda *_: FakeAgentBinary(edit))

        def build(project: Path, **_: object) -> BuildResult:
            dependency = (project / "src" / "ignored.rs").read_text()
            ok = dependency == "// accepted dependency\n"
            return BuildResult(ok=ok, exit_code=0 if ok else 1)

        monkeypatch.setattr(cargo, "build", build)
        first_site = ONE_SITE["occurrences"][0]
        two_sites = {"occurrences": [first_site, {**first_site, "span": 82}]}
        reports = envelope.reports(CLEAN, two_sites, ONE_SITE)
        envelope.write(
            timeout_s=100,
            config={
                "tools": ["axm-violation", "ptr-offset"],
                "axm_replay": reports[:1],
                "ptr_offset_replay": reports[1:],
            },
        )

        assert envelope.run() == 0
        assert attempts == repairs + 1
        result = envelope.result()
        assert result.metadata["stop_reason"] == "time_budget"
        if repairs:
            assert result.status == "success"
            assert result.outputs.rust_project == envelope.rust_out
            assert (envelope.rust_out / "src" / "lib.rs").read_text() == "// accepted\n"
            assert not (envelope.rust_out / "src" / "unfinished.rs").exists()
            assert not (envelope.rust_out / "src" / "unused.rs").exists()
            assert not (envelope.rust_out / ".git" / "index.lock").exists()
            assert build(envelope.rust_out).ok
            assert result.metrics["iterations"] == 1
            assert result.metrics["remaining_occurrences"] is None
            assert result.metrics["repaired_all"] is False
            assert result.metadata["unmeasured_tools"] == ["axm-violation"]
            assert result.metrics["occurrences_by_tool"] == {
                "axm-violation": {"baseline": 0, "remaining": None},
                "ptr-offset": {"baseline": 2, "remaining": 1},
            }
        else:
            assert result.status == "skipped"
            assert result.outputs.rust_project is None
            assert not envelope.rust_out.exists()
        assert (envelope.source / "src" / "lib.rs").read_text() == "// original\n"
        assert (
            envelope.source / "src" / "ignored.rs"
        ).read_text() == "// ignored input\n"
        assert not list(envelope.workdir.iterdir())

    def test_the_launch_deadline_accounts_for_startup(
        self, envelope: Envelope, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("PROCTOR_STAGE_DEADLINE_MONOTONIC", str(time.monotonic()))
        envelope.write(timeout_s=3600, config={"replay": envelope.reports(CLEAN)})

        assert envelope.run() == 0
        result = envelope.result()
        assert result.status == "skipped"
        assert result.metadata["stop_reason"] == "time_budget"
        assert not envelope.rust_out.exists()


class TestFailure:
    def test_an_unreadable_envelope_still_produces_one(
        self, envelope: Envelope
    ) -> None:
        envelope.input.write_text("{not json")
        assert envelope.run() == 1

        result = envelope.result()
        assert result.status == "failure"
        assert result.error
        assert result.stage_version == STAGE_VERSION

    def test_a_missing_input_project_is_refused_by_name(
        self, envelope: Envelope
    ) -> None:
        envelope.write(
            inputs={
                "c_project": None,
                "rust_project": None,
                "test_package": None,
                "rule_set": None,
            }
        )
        assert envelope.run() == 1
        assert "inputs.rust_project" in (envelope.result().error or "")

    def test_a_missing_output_destination_is_refused_by_name(
        self, envelope: Envelope
    ) -> None:
        envelope.write(
            outputs={"rust_project": None, "rule_set": None, "artifacts_dir": None}
        )
        assert envelope.run() == 1
        assert "outputs.rust_project" in (envelope.result().error or "")

    def test_a_run_that_cannot_start_reports_why(self, envelope: Envelope) -> None:
        """The reason has to survive: `error` is all the orchestrator sees."""
        envelope.source.joinpath("Cargo.toml").unlink()
        envelope.write(config={"agent": "fake", "replay": envelope.reports(CLEAN)})
        assert envelope.run() == 1
        assert "no Cargo.toml" in (envelope.result().error or "")

    def test_failed_stage_run_does_not_deliver_rust_project(
        self, envelope: Envelope
    ) -> None:
        envelope.source.joinpath("Cargo.toml").unlink()
        envelope.write(config={"agent": "fake", "replay": envelope.reports(CLEAN)})
        assert envelope.run() == 1
        assert not envelope.rust_out.exists()
        assert envelope.result().outputs.rust_project is None

    def test_a_bad_config_value_is_a_failure_not_a_crash(
        self, envelope: Envelope
    ) -> None:
        envelope.write(config={"agent": "fake", "max_attempts_per_target": 0})
        assert envelope.run() == 1
        assert envelope.result().status == "failure"

    def test_nothing_reaches_the_console(
        self, envelope: Envelope, capsys: pytest.CaptureFixture[str]
    ) -> None:
        envelope.source.joinpath("Cargo.toml").unlink()
        envelope.write(config={"agent": "fake", "replay": envelope.reports(CLEAN)})
        envelope.run()

        captured = capsys.readouterr()
        assert captured.out == ""
        assert captured.err == ""


class TestNoFail:
    @pytest.mark.parametrize(
        ("config", "reason"),
        [
            ({"max_attempts_per_target": 0}, "max_attempts_per_target"),
            ({"unknown_option": True}, "unknown_option"),
            ({"tools": ["unknown"]}, "unknown discipline repair tool"),
        ],
    )
    def test_config_and_setup_failures_skip_with_a_reason(
        self, envelope: Envelope, config: dict[str, Any], reason: str
    ) -> None:
        envelope.write(no_fail=True, stage_id="repair", config=config)
        assert envelope.run() == 0
        output = envelope.result()
        assert output.status == "skipped"
        assert output.stage_id == "repair"
        assert output.error is None
        assert output.metadata["no_fail"] is True
        assert reason in output.metadata["skip_reason"]
        assert output.outputs.rust_project is None
        assert not envelope.rust_out.exists()

    def test_artifact_setup_failures_also_skip(self, envelope: Envelope) -> None:
        blocked = envelope.root / "blocked"
        blocked.write_text("not a directory")
        envelope.write(no_fail=True, config={"artifacts_dir": str(blocked)})
        assert envelope.run() == 0
        output = envelope.result()
        assert output.status == "skipped"
        assert str(blocked) in output.metadata["skip_reason"]
        assert (envelope.source / "src" / "lib.rs").read_text() == "// original\n"

    @pytest.mark.parametrize("no_fail", [False, True])
    def test_an_unusable_workdir_does_not_bypass_no_fail(
        self, envelope: Envelope, no_fail: bool
    ) -> None:
        blocked = envelope.root / "blocked"
        blocked.write_text("not a directory")
        envelope.write(framework={"workdir": str(blocked), "no_fail": no_fail})
        assert envelope.run() == (0 if no_fail else 1)
        output = envelope.result()
        assert output.status == ("skipped" if no_fail else "failure")
        assert output.outputs.rust_project is None
        assert (envelope.source / "src" / "lib.rs").read_text() == "// original\n"

    @pytest.mark.parametrize("missing", [None, "missing"])
    def test_an_unavailable_input_cannot_be_forwarded(
        self, envelope: Envelope, missing: str | None
    ) -> None:
        envelope.write(
            no_fail=True,
            inputs={"rust_project": str(envelope.root / missing) if missing else None},
        )
        assert envelope.run() == 1
        assert envelope.result().status == "failure"

    @pytest.mark.usefixtures("passing_build")
    @pytest.mark.parametrize("no_fail", [False, True])
    def test_instrumentation_failure_discards_earlier_repairs(
        self, envelope: Envelope, monkeypatch: pytest.MonkeyPatch, no_fail: bool
    ) -> None:
        def repair(workspace: Path) -> None:
            (workspace / "src" / "lib.rs").write_text("// repaired\n")

        def crash(
            _self: AxmViolationTool, workspace: Path, *, evidence: Path | None = None
        ) -> InstrumentationReport:
            assert (workspace / "src" / "lib.rs").read_text() == "// repaired\n"
            raise InstrumentationError("instrumented test execution failed: SIGSEGV")

        tools = (
            PtrOffsetTool(
                ReplayInstrumentation([parse_report(ONE_SITE), parse_report(CLEAN)])
            ),
            AxmViolationTool(ReplayInstrumentation([parse_report(CLEAN)])),
        )
        monkeypatch.setattr(runner, "active_tools_for", lambda *_: tools)
        monkeypatch.setattr(runner, "get_agent", lambda *_: FakeAgentBinary(repair))
        monkeypatch.setattr(AxmViolationTool, "report", crash)
        envelope.write(no_fail=no_fail)

        assert envelope.run() == (0 if no_fail else 1)
        output = envelope.result()
        assert output.status == ("skipped" if no_fail else "failure")
        reason = output.metadata["skip_reason"] if no_fail else output.error
        assert reason is not None
        assert "instrumented test execution failed: SIGSEGV" in reason
        assert output.outputs.rust_project is None
        assert not envelope.rust_out.exists()
        assert (envelope.source / "src" / "lib.rs").read_text() == "// original\n"
        assert not (envelope.source / ".git").exists()
        attempt_dir = envelope.artifacts / "iterations" / "01-ptr-offset" / "01"
        verdict = json.loads((attempt_dir / "verdict.json").read_text())
        assert verdict["decision"] == "accept"
        assert StageOutput.read(envelope.artifacts / OUTPUT_NAME) == output
        assert "SIGSEGV" in (envelope.artifacts / LOG_NAME).read_text()
        assert not list(envelope.workdir.iterdir())

    @pytest.mark.parametrize("cleanup_fails", [False, True])
    def test_explicit_termination_remains_a_failure(
        self,
        envelope: Envelope,
        monkeypatch: pytest.MonkeyPatch,
        cleanup_fails: bool,
    ) -> None:
        def stopped(*_: Any, **__: Any) -> None:
            raise Terminated("received SIGTERM")

        original_iterdir = Path.iterdir

        def iterdir(path: Path) -> Any:
            if cleanup_fails and path == envelope.workdir:
                raise OSError("workdir is unreadable")
            return original_iterdir(path)

        monkeypatch.setattr(runner, "run", stopped)
        monkeypatch.setattr(Path, "iterdir", iterdir)
        envelope.write(no_fail=True)
        assert envelope.run() == 1
        output = envelope.result()
        assert output.status == "failure"
        assert "Terminated: received SIGTERM" in (output.error or "")
        assert StageOutput.read(envelope.artifacts / OUTPUT_NAME) == output


class TestConfigTable:
    def test_an_unknown_key_is_refused_by_name(self, envelope: Envelope) -> None:
        """The table is this stage's own: an unknown key is a typo or outdated."""
        envelope.write(
            config={
                "agent": "fake",
                "replay": envelope.reports(CLEAN),
                "max_iterations": 3,
            }
        )
        assert envelope.run() == 1
        result = envelope.result()
        assert result.status == "failure"
        assert "max_iterations" in (result.error or "")

    def test_what_took_effect_is_reported(self, envelope: Envelope) -> None:
        envelope.write(
            config={
                "agent": "fake",
                "max_attempts_per_target": 3,
                "replay": envelope.reports(CLEAN),
            }
        )
        envelope.run()

        used = envelope.result().config_used
        assert used["agent"] == "fake"
        assert used["max_attempts_per_target"] == 3

    def test_a_pinned_model_is_reported(self, envelope: Envelope) -> None:
        envelope.write(
            config={
                "agent": "claude-code",
                "model": "anthropic/claude-opus-4-8",
                "replay": envelope.reports(CLEAN),
            },
            framework={
                "workdir": str(envelope.workdir),
                "llm": {"provider": "anthropic", "model": "ignored-when-config-wins"},
            },
        )
        envelope.run()

        models = envelope.result().models
        assert len(models) == 1
        assert models[0].provider == "claude-code"
        assert models[0].model == "anthropic/claude-opus-4-8"

    def test_framework_llm_is_ignored_when_config_model_unset(
        self, envelope: Envelope
    ) -> None:
        """The model comes from the stage config only; framework.llm is not consumed."""
        envelope.write(
            config={"agent": "claude-code", "replay": envelope.reports(CLEAN)},
            framework={
                "workdir": str(envelope.workdir),
                "llm": {"provider": "anthropic", "model": "claude-opus-4-8"},
            },
        )
        envelope.run()
        assert envelope.result().models[0].model == "claude-code"

    def test_an_unpinned_model_falls_back_to_agent_binary(
        self, envelope: Envelope
    ) -> None:
        envelope.write(config={"agent": "opencode", "replay": envelope.reports(CLEAN)})
        envelope.run()

        result = envelope.result()
        assert len(result.models) == 1
        assert result.models[0].provider == "opencode"
        assert result.models[0].model == "opencode"

    def test_usage_and_models_reported_for_agent(self, envelope: Envelope) -> None:
        envelope.write(config={"agent": "opencode", "replay": envelope.reports(CLEAN)})
        envelope.run()

        result = envelope.result()
        assert result.usage is not None
        assert result.usage.calls == 0
        assert result.usage.input_tokens == 0
        assert result.usage.cached_input_tokens == 0
        assert result.usage.reasoning_tokens == 0
        assert len(result.models) == 1

    def test_usage_is_null_for_fake_agent(self, envelope: Envelope) -> None:
        envelope.write(config={"agent": "fake", "replay": envelope.reports(CLEAN)})
        envelope.run()

        result = envelope.result()
        assert result.usage is None
        assert result.models == ()

    def test_stage_passes_through_analyzer_roots_and_options(
        self, envelope: Envelope
    ) -> None:
        envelope.write(
            config={
                "agent": "fake",
                "ptr_offset_analyzer_root": str(envelope.root / "ptr_root"),
                "testinfra_root": str(envelope.root / "testinfra_root"),
                "keep_instrument_workspaces": True,
                "ptr_offset_group_by": "function",
                "debuginfo": True,
                "replay": envelope.reports(CLEAN),
            }
        )
        assert envelope.run() == 0

        recorded_config = json.loads(
            (envelope.artifacts / "config.json").read_text(encoding="utf-8")
        )
        assert recorded_config["ptr_offset_analyzer_root"] == str(
            envelope.root / "ptr_root"
        )
        assert recorded_config["testinfra_root"] == str(
            envelope.root / "testinfra_root"
        )
        assert recorded_config["keep_instrument_workspaces"] is True
        assert recorded_config["ptr_offset_group_by"] == "function"
        assert recorded_config["debuginfo"] is True


def _stage_input(tmp_path: Path, **config: object) -> StageInput:
    return StageInput.model_validate(
        {
            "schema_version": 1,
            "run_id": "r",
            "stage_id": "discipline_repair",
            "stage_index": 2,
            "inputs": {
                "rust_project": str(tmp_path / "in"),
                "test_package": str(tmp_path / "package"),
            },
            "outputs": {"rust_project": str(tmp_path / "out")},
            "config": config,
            "framework": {},
        }
    )


def test_the_envelope_test_package_is_not_used_as_vectors(tmp_path: Path) -> None:
    config = build_stage_config(_stage_input(tmp_path))

    assert config.test_vectors is None


def test_the_stage_config_can_name_external_vectors(tmp_path: Path) -> None:
    config = build_stage_config(
        _stage_input(tmp_path, test_vectors=str(tmp_path / "v"))
    )

    assert config.test_vectors == tmp_path / "v"


def test_inputs_c_project_is_ignored_by_stage_config(tmp_path: Path) -> None:
    stage_input = _stage_input(tmp_path)
    stage_input = stage_input.model_copy(
        update={
            "inputs": stage_input.inputs.model_copy(
                update={"c_project": tmp_path / "c"}
            )
        }
    )
    config = build_stage_config(stage_input)
    assert not hasattr(config, "c_project")


MANIFEST = Path(__file__).resolve().parents[2] / "stage.toml"


def _documented() -> dict[str, dict[str, Any]]:
    return tomllib.loads(MANIFEST.read_text(encoding="utf-8"))["config"]


class TestManifest:
    """`stage.toml` documents the config table; it must not drift from RunConfig."""

    def test_the_manifest_names_the_stage_the_code_reports(self) -> None:
        """`stage_output.json` carries STAGE_ID/STAGE_VERSION, not the manifest's."""
        manifest = tomllib.loads(MANIFEST.read_text(encoding="utf-8"))
        assert (manifest["id"], manifest["version"]) == (STAGE_ID, STAGE_VERSION)

    def test_every_documented_key_is_accepted(self) -> None:
        """RunConfig refuses unknown keys: a documented one it lacks fails runs."""
        assert set(_documented()) <= set(RunConfig.model_fields)

    @pytest.mark.parametrize("key", sorted(_documented()))
    def test_a_documented_default_is_the_real_one(self, key: str) -> None:
        entry = _documented()[key]
        default = RunConfig.model_fields[key].default
        if "default" not in entry:
            assert default is None, f"{key} has a default; document it"
            return
        if isinstance(default, tuple):
            default = list(default)
        assert entry["default"] == default
