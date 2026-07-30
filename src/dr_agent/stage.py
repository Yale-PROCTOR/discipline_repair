"""The proctor pipeline stage entry point.

`proctor/docs/stage-contract.md`: read `stage_input.json`, do the work, write
`stage_output.json`.  A stack trace and no envelope is a contract violation, so
every path through here ends in an envelope.

The CLI in `main.py` is the same run described a different way; both build a
`RunConfig` and hand it to `runner.run`.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

from dr_agent import runner
from dr_agent.artifacts import ARTIFACT_DIR, LOG_NAME, RunArtifacts, redirect_streams
from dr_agent.config import RunConfig
from dr_agent.envelope import (
    ContractError,
    ModelInfo,
    OutputDestinations,
    StageInput,
    StageOutput,
)
from dr_agent.models import RunResult

logger = logging.getLogger(__name__)

STAGE_ID = "discipline_repair"
STAGE_VERSION = "0.1.0"

DEFAULT_AGENT = "claude-code"
"""What a pipeline run drives when its config names nothing.

Never the fake: a stand-in that changes nothing would leave every occurrence in
place and still report success.
"""

_PASSED_THROUGH = (
    "max_iterations",
    "max_attempts_per_target",
    "agent_timeout_s",
    "build_timeout_s",
    "test_timeout_s",
    "instrument_timeout_s",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dr-stage",
        description="Run discipline repair as a proctor pipeline stage.",
    )
    parser.add_argument("--input", required=True, type=Path, help="stage_input.json")
    parser.add_argument("--output", required=True, type=Path, help="stage_output.json")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    output = _run(args.input)
    output.write(args.output)
    return 1 if output.status == "failure" else 0


def _run(input_path: Path) -> StageOutput:
    try:
        stage_input = StageInput.read(input_path)
    except ContractError as error:
        return _failure(STAGE_ID, str(error))

    try:
        config = _config(stage_input)
    except (ContractError, ValueError) as error:
        return _failure(stage_input.stage_id, str(error))

    artifacts = RunArtifacts(_evidence_dir(config))
    with redirect_streams(artifacts.log):
        logging.basicConfig(
            level=logging.DEBUG,
            format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
            force=True,
        )
        try:
            result = runner.run(config, artifacts)
        except Exception as error:
            logger.exception("the stage failed")
            return _failure(stage_input.stage_id, f"{type(error).__name__}: {error}")

        return _success(stage_input, config, result)


def _config(stage_input: StageInput) -> RunConfig:
    """Describe the run the envelope is asking for.

    Every data path arrives absolute, so nothing here is resolved against the
    working directory -- which the orchestrator sets to the stage's own root.
    """
    rust_project = stage_input.inputs.rust_project
    output = stage_input.outputs.rust_project
    if rust_project is None:
        raise ContractError("inputs.rust_project is required by this stage")
    if output is None:
        raise ContractError("outputs.rust_project is required by this stage")

    config = stage_input.config
    llm = stage_input.framework.llm

    return RunConfig(
        rust_project=rust_project,
        output=output,
        test_package=stage_input.inputs.test_package,
        c_project=stage_input.inputs.c_project,
        artifacts_dir=stage_input.outputs.artifacts_dir,
        workdir=stage_input.framework.workdir,
        agent_binary=str(config.get("agent", DEFAULT_AGENT)),
        agent_model=_model(config, llm),
        replay=tuple(Path(str(name)) for name in config.get("replay", ())),
        # Unknown config keys are ignored: the table evolves additively.
        **{key: config[key] for key in _PASSED_THROUGH if key in config},
    )


def _model(config: dict[str, Any], llm: dict[str, Any]) -> str | None:
    """The model to pin, from the stage's config or the framework's default."""
    chosen = config.get("model") or llm.get("model")
    return None if chosen is None else str(chosen)


def _evidence_dir(config: RunConfig) -> Path:
    """`artifacts_dir` when the orchestrator named one; our own beside the output."""
    return config.artifacts_dir or config.output / ARTIFACT_DIR


def _success(
    stage_input: StageInput, config: RunConfig, result: RunResult
) -> StageOutput:
    """A completed run, whatever it managed to repair.

    Occurrences left behind are reported rather than treated as a failure: the
    output project builds, and a partial repair is still worth passing on.
    """
    return StageOutput(
        status="success",
        stage_id=stage_input.stage_id,
        stage_version=STAGE_VERSION,
        outputs=OutputDestinations(
            rust_project=config.output,
            artifacts_dir=_evidence_dir(config),
        ),
        config_used={
            "agent": config.agent_binary,
            "model": config.agent_model,
            "max_iterations": config.max_iterations,
            "max_attempts_per_target": config.max_attempts_per_target,
        },
        models=_models(stage_input, config),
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


def _models(stage_input: StageInput, config: RunConfig) -> tuple[ModelInfo, ...]:
    """Only a model we actually pinned, never one we merely ran beside.

    The agent binary picks its own otherwise, and we have no way to observe it.
    """
    if config.agent_binary == "fake" or config.agent_model is None:
        return ()
    provider = str(stage_input.framework.llm.get("provider") or config.agent_binary)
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


def _failure(stage_id: str, error: str) -> StageOutput:
    return StageOutput(
        status="failure",
        stage_id=stage_id,
        stage_version=STAGE_VERSION,
        error=error,
    )


if __name__ == "__main__":
    raise SystemExit(main())
