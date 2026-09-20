"""The command-line entry point."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dr_agent import runner
from dr_agent.agents.registry import available
from dr_agent.config import (
    ARTIFACTS_DIRNAME,
    OUT_DIRNAME,
    PROJECT_DIRNAME,
    RunConfig,
    layout,
)
from dr_agent.envelope import StageOutput


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dr-agent",
        description="Repair negative pointer offsets in a translated Rust project.",
    )
    parser.add_argument(
        "--rust-project",
        type=Path,
        required=True,
        help="input Rust project (read-only)",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help=(
            "directory for this run, laid out as the pipeline lays out a stage: "
            f"{OUT_DIRNAME}/{PROJECT_DIRNAME} is the repaired project, "
            f"{OUT_DIRNAME}/{ARTIFACTS_DIRNAME} the evidence"
        ),
    )
    parser.add_argument(
        "--test-package", type=Path, default=None, help="test package for the project"
    )
    parser.add_argument(
        "--c-project", type=Path, default=None, help="the original C project"
    )
    parser.add_argument(
        "--agent",
        default=RunConfig.model_fields["agent_binary"].default,
        choices=available(),
        help="coding agent binary to drive",
    )
    parser.add_argument(
        "--agent-model",
        "--model",
        dest="agent_model",
        default=None,
        help="pin the agent binary to this model (default: the binary's own)",
    )
    parser.add_argument(
        "--agent-provider",
        default=None,
        help="who serves --agent-model (default: the binary's own name)",
    )
    parser.add_argument(
        "--replay",
        type=Path,
        nargs="+",
        default=None,
        metavar="REPORT",
        help="replay these reports instead of running the instrumentation tool",
    )
    parser.add_argument(
        "--tools",
        nargs="+",
        default=list(RunConfig.model_fields["tools"].default),
        choices=["ptr-offset", "axm-violation"],
        help="discipline repair tools to run in sequence",
    )
    parser.add_argument(
        "--analyzer-root",
        type=Path,
        default=None,
        help="ptr_offset_analyzer checkout (default: the vendored copy)",
    )
    parser.add_argument(
        "--axm-analyzer-root",
        type=Path,
        default=None,
        help="axm_violation_analyzer checkout (default: the vendored copy)",
    )
    parser.add_argument(
        "--test-runner",
        choices=["null", "testinfra"],
        default=RunConfig.model_fields["test_runner"].default,
        help="test oracle to evaluate repair attempts",
    )
    parser.add_argument(
        "--testinfra-root",
        type=Path,
        default=None,
        help="test_infrastructure checkout (default: the vendored copy)",
    )
    parser.add_argument(
        "--max-attempts",
        "--max-attempts-per-target",
        dest="max_attempts_per_target",
        type=int,
        default=RunConfig.model_fields["max_attempts_per_target"].default,
        help="maximum repair attempts per target function before abandonment",
    )
    parser.add_argument(
        "--keep-instrument-workspaces",
        action="store_true",
        help="retain each staged copy the analyzer builds, cargo output included",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Repair one project.  The exit code and the run's own envelope are the report."""
    args = build_parser().parse_args(argv)

    try:
        output = runner.execute(_config(args), stage_id=runner.STAGE_ID)
    except ValueError as error:
        # The configuration itself was refused, so there is no run to redirect
        # into.  An envelope is still owed, in the place one always appears.
        output = runner.failure(runner.STAGE_ID, str(error))
        output.write(layout(args.run_dir).artifacts / runner.OUTPUT_NAME)

    return _exit_code(output)


def _exit_code(output: StageOutput) -> int:
    """Zero for a run that finished, whatever it repaired.

    What is left over is in the envelope's `metrics`, not in this number.
    """
    return 1 if output.status == "failure" else 0


def _config(args: argparse.Namespace) -> RunConfig:
    return RunConfig.under(
        args.run_dir,
        rust_project=args.rust_project,
        test_package=args.test_package,
        c_project=args.c_project,
        agent_binary=args.agent,
        agent_model=args.agent_model,
        agent_provider=args.agent_provider,
        max_attempts_per_target=args.max_attempts_per_target,
        replay=tuple(args.replay or ()),
        tools=tuple(args.tools),
        analyzer_root=args.analyzer_root,
        axm_analyzer_root=args.axm_analyzer_root,
        test_runner=args.test_runner,
        testinfra_root=args.testinfra_root,
        keep_instrument_workspaces=args.keep_instrument_workspaces,
    )


if __name__ == "__main__":
    sys.exit(main())
