"""The stage envelope, against the contract it restates.

`CONTRACT_INPUT` and `CONTRACT_OUTPUT` are copied verbatim from the examples in
`proctor/docs/stage-contract.md`, so a change upstream shows up here.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from dr_agent.envelope import (
    ContractError,
    InputArtifacts,
    ModelInfo,
    OutputDestinations,
    StageInput,
    StageOutput,
    UsageSummary,
)

CONTRACT_INPUT: dict[str, Any] = {
    "schema_version": 1,
    "run_id": "baseline-20260721-a1b2c3d",
    "stage_id": "abstraction_recovery",
    "stage_index": 2,
    "item": "Public-Tests/B01_synthetic/001_helloworld",
    "inputs": {
        "c_project": "/runs/.../inputs/c",
        "rust_project": "/runs/.../stages/01-translation/out/rust",
        "test_package": "/runs/.../inputs/tests",
        "rule_set": None,
    },
    "outputs": {
        "rust_project": "/runs/.../stages/02-abstraction_recovery/out/rust",
        "rule_set": None,
        "artifacts_dir": "/runs/.../stages/02-abstraction_recovery/out/artifacts",
    },
    "config": {"max_iterations": 5},
    "framework": {
        "llm": {"provider": "anthropic", "model": "claude-opus-4-8"},
        "usage_log": "/runs/.../02-abstraction_recovery/usage.jsonl",
        "prompt_library": "/abs/proctor/prompts/templates",
        "workdir": "/runs/.../02-abstraction_recovery/work",
        "budget": {"max_usd": 5.0, "max_tokens": None},
        "timeout_s": 3600,
    },
}

CONTRACT_OUTPUT: dict[str, Any] = {
    "schema_version": 1,
    "status": "success",
    "stage_id": "abstraction_recovery",
    "stage_version": "0.1.0",
    "outputs": {"rust_project": "/runs/.../out/rust", "rule_set": None},
    "config_used": {"max_iterations": 5},
    "models": [{"provider": "anthropic", "model": "claude-opus-4-8"}],
    "usage": {
        "calls": 14,
        "input_tokens": 182304,
        "cached_input_tokens": 120000,
        "output_tokens": 21044,
        "reasoning_tokens": 0,
        "cost_usd": 1.42,
    },
    "prompts": [{"id": "wrapper_preserve_update", "version": 3}],
    "metrics": {"iterations": 3, "build_ok": True, "tests_passed": True},
    "logs": ["stdout.log", "stderr.log"],
    "metadata": {},
    "error": None,
}


def written(model: StageInput | StageOutput, tmp_path: Path) -> dict[str, Any]:
    path = tmp_path / "envelope.json"
    model.write(path)
    return json.loads(path.read_text())


class TestTheContractExamples:
    def test_the_input_example_parses(self) -> None:
        envelope = StageInput.model_validate(CONTRACT_INPUT)
        assert envelope.stage_index == 2
        assert envelope.inputs.rust_project == Path(
            "/runs/.../stages/01-translation/out/rust"
        )
        assert envelope.inputs.rule_set is None
        assert envelope.config["max_iterations"] == 5
        assert envelope.framework.workdir == Path(
            "/runs/.../02-abstraction_recovery/work"
        )
        assert envelope.framework.budget.max_usd == 5.0
        assert envelope.framework.no_fail is False

    def test_the_output_example_parses(self) -> None:
        envelope = StageOutput.model_validate(CONTRACT_OUTPUT)
        assert envelope.status == "success"
        assert envelope.models[0].model == "claude-opus-4-8"
        assert envelope.usage is not None
        assert envelope.usage.cached_input_tokens == 120000
        assert envelope.prompts[0].version == 3
        assert envelope.logs == ("stdout.log", "stderr.log")


class TestRoundTrip:
    @pytest.mark.parametrize("no_fail", [False, True])
    def test_no_fail_survives_a_round_trip(self, tmp_path: Path, no_fail: bool) -> None:
        envelope = StageInput.model_validate(
            {
                **CONTRACT_INPUT,
                "framework": {**CONTRACT_INPUT["framework"], "no_fail": no_fail},
            }
        )
        path = tmp_path / "stage_input.json"
        envelope.write(path)
        assert StageInput.read(path).framework.no_fail is no_fail

    def test_an_input_survives_a_write_and_a_read(self, tmp_path: Path) -> None:
        envelope = StageInput.model_validate(CONTRACT_INPUT)
        path = tmp_path / "stage_input.json"
        envelope.write(path)
        assert StageInput.read(path) == envelope

    def test_an_output_survives_a_write_and_a_read(self, tmp_path: Path) -> None:
        envelope = StageOutput.model_validate(CONTRACT_OUTPUT)
        path = tmp_path / "stage_output.json"
        envelope.write(path)
        assert StageOutput.read(path) == envelope

    def test_paths_are_written_as_strings(self, tmp_path: Path) -> None:
        envelope = StageOutput(
            status="success",
            stage_id="discipline_repair",
            outputs=OutputDestinations(rust_project=Path("/out/rust")),
        )
        assert written(envelope, tmp_path)["outputs"]["rust_project"] == "/out/rust"

    def test_absent_fields_are_still_written(self, tmp_path: Path) -> None:
        """The orchestrator reads keys, so an omitted one is not the same as null."""
        envelope = StageOutput(status="skipped", stage_id="discipline_repair")
        payload = written(envelope, tmp_path)
        assert payload["outputs"]["rule_set"] is None
        assert payload["error"] is None
        assert payload["usage"] is None


class TestCompatibility:
    @pytest.mark.parametrize("value", ["true", 1, 0, None, [], {}])
    def test_no_fail_requires_a_boolean(self, value: object) -> None:
        with pytest.raises(ValueError, match="no_fail"):
            StageInput.model_validate(
                {
                    **CONTRACT_INPUT,
                    "framework": {**CONTRACT_INPUT["framework"], "no_fail": value},
                }
            )

    def test_a_newer_schema_is_refused(self) -> None:
        """The orchestrator refuses envelopes it does not understand; so do we."""
        with pytest.raises(ValueError, match="newer than this stage"):
            StageInput.model_validate({**CONTRACT_INPUT, "schema_version": 2})

    def test_a_nonsensical_schema_version_is_refused(self) -> None:
        with pytest.raises(ValueError):
            StageInput.model_validate({**CONTRACT_INPUT, "schema_version": 0})

    def test_unknown_fields_are_ignored(self) -> None:
        """Additive evolution: a field we have never heard of is not an error."""
        envelope = StageInput.model_validate(
            {
                **CONTRACT_INPUT,
                "invented_later": {"anything": 1},
                "inputs": {**CONTRACT_INPUT["inputs"], "header_package": "/somewhere"},
            }
        )
        assert envelope.run_id == "baseline-20260721-a1b2c3d"

    def test_a_missing_required_field_is_a_contract_error(self, tmp_path: Path) -> None:
        payload = {
            key: value for key, value in CONTRACT_INPUT.items() if key != "inputs"
        }
        path = tmp_path / "stage_input.json"
        path.write_text(json.dumps(payload))
        with pytest.raises(ContractError, match="does not match the contract"):
            StageInput.read(path)

    def test_unreadable_input_is_a_contract_error(self, tmp_path: Path) -> None:
        path = tmp_path / "stage_input.json"
        path.write_text("{not json")
        with pytest.raises(ContractError):
            StageInput.read(path)

    def test_a_missing_file_is_a_contract_error(self, tmp_path: Path) -> None:
        with pytest.raises(ContractError, match="does not exist"):
            StageInput.read(tmp_path / "absent.json")


class TestStatusAndError:
    """`error` is how the orchestrator decides whether the pipeline goes on."""

    def test_a_failure_must_say_why(self) -> None:
        with pytest.raises(ValueError, match="non-empty 'error'"):
            StageOutput(status="failure", stage_id="discipline_repair")

    def test_an_empty_reason_is_no_reason(self) -> None:
        with pytest.raises(ValueError, match="non-empty 'error'"):
            StageOutput(status="failure", stage_id="discipline_repair", error="")

    def test_a_success_must_not_carry_one(self) -> None:
        with pytest.raises(ValueError, match="must have 'error' null"):
            StageOutput(
                status="success", stage_id="discipline_repair", error="but it worked"
            )

    def test_a_skip_must_not_carry_one(self) -> None:
        with pytest.raises(ValueError, match="must have 'error' null"):
            StageOutput(
                status="skipped", stage_id="discipline_repair", error="nothing to do"
            )

    def test_a_failure_with_a_reason_is_accepted(self) -> None:
        envelope = StageOutput(
            status="failure", stage_id="discipline_repair", error="no Cargo.toml"
        )
        assert envelope.error == "no Cargo.toml"

    def test_an_unknown_status_is_refused(self) -> None:
        with pytest.raises(ValueError):
            StageOutput.model_validate(
                {"status": "partial", "stage_id": "discipline_repair"}
            )


class TestUsage:
    def test_counters_cannot_be_negative(self) -> None:
        with pytest.raises(ValueError):
            UsageSummary(calls=-1)

    def test_an_unmeasured_run_reports_no_usage(self) -> None:
        """Null is honest when nothing was counted; zero would be a claim."""
        envelope = StageOutput(status="success", stage_id="discipline_repair")
        assert envelope.usage is None
        assert envelope.models == ()


class TestConstruction:
    def test_an_empty_stage_id_is_refused(self) -> None:
        with pytest.raises(ValueError):
            StageOutput(status="success", stage_id="")

    def test_a_model_needs_both_halves(self) -> None:
        with pytest.raises(ValueError):
            ModelInfo(provider="anthropic", model="")

    def test_absent_artifacts_default_to_none(self) -> None:
        assert InputArtifacts().rust_project is None
