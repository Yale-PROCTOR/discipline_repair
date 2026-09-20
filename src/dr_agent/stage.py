"""The proctor pipeline stage entry point.

`proctor/docs/stage-contract.md`: read `stage_input.json`, do the work, write
`stage_output.json`.  A stack trace and no envelope is a contract violation, so
every path through here ends in one.

Only the translation is here.  The run itself is `runner.execute`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from dr_agent import runner
from dr_agent.config import RunConfig
from dr_agent.envelope import ContractError, StageInput, StageOutput
from dr_agent.runner import STAGE_ID

_PASSED_THROUGH = (
    "max_attempts_per_target",
    "agent_timeout_s",
    "build_timeout_s",
    "test_timeout_s",
    "instrument_timeout_s",
    "test_runner",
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
        return runner.failure(STAGE_ID, str(error))

    try:
        config = _config(stage_input)
    except (ContractError, ValueError) as error:
        return runner.failure(stage_input.stage_id, str(error))

    return runner.execute(config, stage_id=stage_input.stage_id)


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
    agent = config.get("agent")

    return RunConfig(
        rust_project=rust_project,
        output=output,
        test_package=stage_input.inputs.test_package,
        c_project=stage_input.inputs.c_project,
        artifacts_dir=stage_input.outputs.artifacts_dir,
        workdir=stage_input.framework.workdir,
        agent_provider=_text(llm.get("provider")),
        agent_model=_text(config.get("model") or llm.get("model")),
        replay=tuple(Path(str(name)) for name in config.get("replay", ())),
        **(
            {"tools": tuple(str(t) for t in config["tools"])}
            if "tools" in config
            else {}
        ),
        **(
            {"axm_analyzer_root": Path(str(config["axm_analyzer_root"]))}
            if "axm_analyzer_root" in config
            else {}
        ),
        # Unknown config keys are ignored: the table evolves additively.
        **({"agent_binary": str(agent)} if agent else {}),
        **{key: config[key] for key in _PASSED_THROUGH if key in config},
    )


def _text(value: Any) -> str | None:
    return None if value is None else str(value)


if __name__ == "__main__":
    raise SystemExit(main())
