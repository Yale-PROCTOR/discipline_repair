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
        description=(
            "Repair C idioms that break Rust safety disciplines in a translated "
            "Rust project."
        ),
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
        "--test-vectors",
        type=Path,
        default=None,
        help="external test vectors for testinfra, instead of the project's own",
    )
    parser.add_argument(
        "--agent",
        default=RunConfig.model_fields["agent"].default,
        choices=available(),
        help="coding agent binary to drive",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="pin the agent binary to this model (default: the binary's own)",
    )
    parser.add_argument(
        "--replay",
        type=Path,
        nargs="+",
        default=None,
        metavar="REPORT",
        help=(
            "replay these reports instead of running every tool's instrumentation "
            "(each tool replays them from the first)"
        ),
    )
    parser.add_argument(
        "--ptr-offset-replay",
        type=Path,
        nargs="+",
        default=None,
        metavar="REPORT",
        help="replay these reports instead of running the ptr-offset analyzer",
    )
    parser.add_argument(
        "--axm-replay",
        type=Path,
        nargs="+",
        default=None,
        metavar="REPORT",
        help="replay these reports instead of running the axm-violation analyzer",
    )
    parser.add_argument(
        "--tools",
        nargs="+",
        default=list(RunConfig.model_fields["tools"].default),
        choices=["ptr-offset", "axm-violation"],
        help="discipline repair tools to run in sequence",
    )
    parser.add_argument(
        "--ptr-offset-analyzer-root",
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
        "--ptr-offset-group-by",
        choices=["file", "function", "cause"],
        default=RunConfig.model_fields["ptr_offset_group_by"].default,
        help=(
            "scope of one ptr-offset attempt: all sites in a file, or those in one "
            "function (it records no causes: cause groups by file)"
        ),
    )
    parser.add_argument(
        "--axm-group-by",
        choices=["file", "function", "cause"],
        default=RunConfig.model_fields["axm_group_by"].default,
        help=(
            "scope of one axm-violation attempt: the sites of one cause (those "
            "with no located cause by file), all sites in a file, or those in one "
            "function"
        ),
    )
    parser.add_argument(
        "--max-attempts",
        "--max-attempts-per-target",
        dest="max_attempts_per_target",
        type=int,
        default=RunConfig.model_fields["max_attempts_per_target"].default,
        help="maximum repair attempts per target before abandonment",
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=RunConfig.model_fields["max_rounds"].default,
        help=(
            "rounds over the tools: after the first, a tool runs again only when a "
            "later repair may have changed its sites; when they run out, such a "
            "tool is measured, not repaired"
        ),
    )
    parser.add_argument(
        "--no-debuginfo",
        dest="debuginfo",
        action="store_false",
        help=(
            "build the instrumented project without debug info; enclosing "
            "functions are not recovered (not with a group-by of function)"
        ),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "continue the stopped run in --run-dir: replay its accepted repairs "
            "onto the input and carry over its targets' attempts"
        ),
    )
    parser.add_argument(
        "--keep-instrument-workspaces",
        action="store_true",
        help="retain each staged copy the analyzer builds, cargo output included",
    )
    parser.add_argument(
        "--agent-timeout-s",
        type=float,
        default=RunConfig.model_fields["agent_timeout_s"].default,
        metavar="SECONDS",
        help="timeout for one agent invocation",
    )
    parser.add_argument(
        "--build-timeout-s",
        type=float,
        default=RunConfig.model_fields["build_timeout_s"].default,
        metavar="SECONDS",
        help="timeout for one cargo build",
    )
    parser.add_argument(
        "--test-timeout-s",
        type=float,
        default=RunConfig.model_fields["test_timeout_s"].default,
        metavar="SECONDS",
        help="timeout for one test suite run",
    )
    parser.add_argument(
        "--test-vector-timeout-s",
        type=float,
        default=RunConfig.model_fields["test_vector_timeout_s"].default,
        metavar="SECONDS",
        help="timeout for one test vector in a test suite run",
    )
    parser.add_argument(
        "--ptr-offset-analyzer-timeout-s",
        type=float,
        default=RunConfig.model_fields["ptr_offset_analyzer_timeout_s"].default,
        metavar="SECONDS",
        help=(
            "timeout for each command of a ptr-offset pass: the rewriting build, "
            "then the run"
        ),
    )
    parser.add_argument(
        "--ptr-offset-vector-timeout-s",
        type=float,
        default=RunConfig.model_fields["ptr_offset_vector_timeout_s"].default,
        metavar="SECONDS",
        help="timeout for one test vector under ptr-offset instrumentation",
    )
    parser.add_argument(
        "--axm-analyzer-timeout-s",
        type=float,
        default=RunConfig.model_fields["axm_analyzer_timeout_s"].default,
        metavar="SECONDS",
        help=(
            "timeout for each command of an axm-violation pass: building the "
            "analyzer, the rewriting build, then the run"
        ),
    )
    parser.add_argument(
        "--axm-vector-timeout-s",
        type=float,
        default=RunConfig.model_fields["axm_vector_timeout_s"].default,
        metavar="SECONDS",
        help="timeout for one test vector under axm-violation instrumentation",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Repair one project.  The exit code and the run's own envelope are the report."""
    args = build_parser().parse_args(argv)

    try:
        config = build_cli_config(args)
        output = runner.execute(config, stage_id=runner.STAGE_ID)
    except Exception as error:
        # The configuration itself was refused or an unexpected failure occurred
        # before stream redirection.  An envelope is still owed, in the place one
        # always appears.
        output = runner.failure(runner.STAGE_ID, str(error))
        output.write(layout(args.run_dir).artifacts / runner.OUTPUT_NAME)

    return _exit_code(output)


def _exit_code(output: StageOutput) -> int:
    """Zero for a run that finished, whatever it repaired.

    What is left over is in the envelope's `metrics`, not in this number.
    """
    return 1 if output.status == "failure" else 0


def build_cli_config(args: argparse.Namespace) -> RunConfig:
    return RunConfig.under(
        args.run_dir,
        rust_project=args.rust_project,
        test_vectors=args.test_vectors,
        agent=args.agent,
        model=args.model,
        ptr_offset_group_by=args.ptr_offset_group_by,
        axm_group_by=args.axm_group_by,
        max_attempts_per_target=args.max_attempts_per_target,
        max_rounds=args.max_rounds,
        replay=tuple(args.replay or ()),
        ptr_offset_replay=tuple(args.ptr_offset_replay or ()),
        axm_replay=tuple(args.axm_replay or ()),
        tools=tuple(args.tools),
        ptr_offset_analyzer_root=args.ptr_offset_analyzer_root,
        axm_analyzer_root=args.axm_analyzer_root,
        test_runner=args.test_runner,
        testinfra_root=args.testinfra_root,
        debuginfo=args.debuginfo,
        keep_instrument_workspaces=args.keep_instrument_workspaces,
        resume=args.resume,
        agent_timeout_s=args.agent_timeout_s,
        build_timeout_s=args.build_timeout_s,
        test_timeout_s=args.test_timeout_s,
        test_vector_timeout_s=args.test_vector_timeout_s,
        ptr_offset_analyzer_timeout_s=args.ptr_offset_analyzer_timeout_s,
        ptr_offset_vector_timeout_s=args.ptr_offset_vector_timeout_s,
        axm_analyzer_timeout_s=args.axm_analyzer_timeout_s,
        axm_vector_timeout_s=args.axm_vector_timeout_s,
    )


_config = build_cli_config


if __name__ == "__main__":
    sys.exit(main())
