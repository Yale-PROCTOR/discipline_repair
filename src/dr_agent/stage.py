"""The proctor pipeline stage entry point.

`proctor/docs/stage-contract.md`: read `stage_input.json`, do the work, write
`stage_output.json`.  A stack trace and no envelope is a contract violation, so
every path through here ends in one.

Only the translation is here.  The run itself is `runner.execute`.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Any

from dr_agent import project as project_ops
from dr_agent import runner
from dr_agent.config import RunConfig
from dr_agent.envelope import ContractError, StageInput, StageOutput
from dr_agent.runner import STAGE_ID

_MAX_FINALIZATION_RESERVE_S = 300.0
_MIN_FINALIZATION_RESERVE_S = 2.0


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
    return run_stage(args.input, args.output)


def run_stage(input_path: Path, output_path: Path) -> int:
    try:
        output = _run(input_path)
    except Exception as error:
        output = runner.failure(STAGE_ID, str(error))

    output.write(output_path)
    return 1 if output.status == "failure" else 0


def _run(input_path: Path) -> StageOutput:
    started = time.monotonic()
    try:
        stage_input = StageInput.read(input_path)
    except Exception as error:
        return runner.failure(STAGE_ID, str(error))

    workdir = stage_input.framework.workdir
    artifacts_dir = stage_input.outputs.artifacts_dir
    rust_project = stage_input.inputs.rust_project
    no_fail = (
        stage_input.framework.no_fail
        and rust_project is not None
        and rust_project.is_dir()
    )
    try:
        config = build_stage_config(stage_input)
        deadline = None
        if (timeout_s := stage_input.framework.timeout_s) is not None:
            hard_deadline = started + timeout_s
            launched_deadline = os.environ.get("PROCTOR_STAGE_DEADLINE_MONOTONIC")
            if launched_deadline is not None:
                hard_deadline = min(hard_deadline, float(launched_deadline))
            reserve = min(
                _MAX_FINALIZATION_RESERVE_S,
                timeout_s / 2,
                max(_MIN_FINALIZATION_RESERVE_S, timeout_s / 10),
            )
            deadline = hard_deadline - reserve
        return runner.execute(
            config, stage_id=stage_input.stage_id, no_fail=no_fail, deadline=deadline
        )
    except Exception as error:
        return runner.failure(stage_input.stage_id, str(error), no_fail=no_fail)
    finally:
        if workdir is not None:
            project_ops.clean_workdir(workdir, preserve=artifacts_dir)


def build_stage_config(stage_input: StageInput) -> RunConfig:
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

    raw_config: dict[str, Any] = dict(stage_input.config)
    raw_config["rust_project"] = rust_project
    raw_config["output"] = output
    if (
        stage_input.outputs.artifacts_dir is not None
        and "artifacts_dir" not in raw_config
    ):
        raw_config["artifacts_dir"] = stage_input.outputs.artifacts_dir
    if stage_input.framework.workdir is not None and "workdir" not in raw_config:
        raw_config["workdir"] = stage_input.framework.workdir

    return RunConfig.model_validate(raw_config)


_config = build_stage_config


if __name__ == "__main__":
    raise SystemExit(main())
