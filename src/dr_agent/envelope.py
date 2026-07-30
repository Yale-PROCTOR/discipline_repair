"""The proctor stage envelope: `stage_input.json` and `stage_output.json`.

Our restatement of the orchestrator's contract,
documented in `proctor/docs/stage-contract.md` and
implemented there by `proctor/contracts/stage_io.py`.
We model it ourselves rather than depend on that package.

The compatibility rules the contract asks both sides to honour:

- `schema_version` bumps only on a breaking change, and a reader refuses a
  version newer than it understands;
- additive fields never bump it, so unknown fields are ignored, never an error.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

SCHEMA_VERSION = 1

Status = Literal["success", "failure", "skipped"]


class ContractError(ValueError):
    """A payload does not conform to the stage envelope contract."""


class _Envelope(BaseModel):
    """Shared shape: frozen, forgiving of unknown fields, version-checked."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    schema_version: int = Field(default=SCHEMA_VERSION, ge=1)

    @model_validator(mode="after")
    def _refuse_a_newer_schema(self) -> Self:
        if self.schema_version > SCHEMA_VERSION:
            raise ValueError(
                f"schema_version {self.schema_version} is newer than this stage "
                f"understands (max {SCHEMA_VERSION})"
            )
        return self

    @classmethod
    def read(cls, path: Path) -> Self:
        try:
            return cls.model_validate_json(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise ContractError(f"{path} does not exist") from None
        except ValidationError as error:
            raise ContractError(
                f"{path} does not match the contract: {error}"
            ) from None

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8")


class InputArtifacts(BaseModel):
    """Read-only artifact paths handed to a stage.  Absent kinds are None."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    c_project: Path | None = None
    rust_project: Path | None = None
    test_package: Path | None = None
    rule_set: Path | None = None


class OutputDestinations(BaseModel):
    """Where a stage must create its outputs, or where it reports having."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    rust_project: Path | None = None
    rule_set: Path | None = None
    artifacts_dir: Path | None = None


class Budget(BaseModel):
    """Advisory spend ceiling for a stage's LLM usage."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    max_usd: float | None = None
    max_tokens: int | None = None


class FrameworkSettings(BaseModel):
    """Advisory settings for stages built on the shared components.

    We are self-contained and use only `workdir`, but the whole table is kept so
    it survives a round trip.
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    llm: dict[str, Any] = Field(default_factory=dict)
    usage_log: Path | None = None
    prompt_library: Path | None = None
    workdir: Path | None = None
    budget: Budget = Field(default_factory=Budget)
    timeout_s: int | None = None


class StageInput(_Envelope):
    """`stage_input.json`, written by the orchestrator."""

    run_id: str = Field(min_length=1)
    stage_id: str = Field(min_length=1)
    stage_index: int
    inputs: InputArtifacts
    outputs: OutputDestinations
    item: str | None = None
    config: dict[str, Any] = Field(default_factory=dict)
    framework: FrameworkSettings = Field(default_factory=FrameworkSettings)


class ModelInfo(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)


class UsageSummary(BaseModel):
    """Aggregate LLM usage for one stage invocation."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    calls: int = Field(default=0, ge=0)
    input_tokens: int = Field(default=0, ge=0)
    cached_input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    reasoning_tokens: int | None = None
    cost_usd: float | None = None


class PromptUse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    id: str = Field(min_length=1)
    version: int


class StageOutput(_Envelope):
    """`stage_output.json`, written by the stage.

    A failure must say why, and a success must not: the orchestrator reads
    `error` to decide whether the pipeline can go on.
    """

    status: Status
    stage_id: str = Field(min_length=1)
    stage_version: str | None = None
    outputs: OutputDestinations = Field(default_factory=OutputDestinations)
    config_used: dict[str, Any] = Field(default_factory=dict)
    models: tuple[ModelInfo, ...] = ()
    usage: UsageSummary | None = None
    prompts: tuple[PromptUse, ...] = ()
    metrics: dict[str, Any] = Field(default_factory=dict)
    logs: tuple[str, ...] = ()
    metadata: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None

    @model_validator(mode="after")
    def _error_matches_status(self) -> Self:
        if self.status == "failure" and not self.error:
            raise ValueError("a failure output must carry a non-empty 'error'")
        if self.status != "failure" and self.error is not None:
            raise ValueError(f"a {self.status} output must have 'error' null")
        return self


def load_json(path: Path) -> dict[str, Any]:
    """Read a JSON object, reporting anything else as a contract violation."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ContractError(f"{path} does not exist") from None
    except json.JSONDecodeError as error:
        raise ContractError(f"{path} is not valid JSON: {error}") from None
    if not isinstance(payload, dict):
        raise ContractError(f"{path} must contain a JSON object")
    return payload
