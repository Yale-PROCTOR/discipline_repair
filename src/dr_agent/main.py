from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from dr_agent import agents
from dr_agent.analyzer import DEFAULT_RUN_ARGV, PtrOffsetAnalyzer
from dr_agent.artifacts import ARTIFACT_DIR, RunArtifacts, redirect_streams
from dr_agent.config import RunConfig
from dr_agent.instrument import ReplayInstrumentation
from dr_agent.loop import run_repair
from dr_agent.models import RunResult
from dr_agent.ports import Instrumentation
from dr_agent.testrunner import NullTestRunner

logger = logging.getLogger(__name__)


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
        "--output",
        type=Path,
        required=True,
        help="destination for the repaired project",
    )
    parser.add_argument("--test-package", type=Path, default=None)
    parser.add_argument("--c-project", type=Path, default=None)
    parser.add_argument(
        "--agent",
        default="fake",
        choices=agents.available(),
        help="coding agent binary to drive",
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
        "--analyzer-root",
        type=Path,
        default=None,
        help="ptr_offset_analyzer checkout (default: the vendored copy)",
    )
    parser.add_argument(
        "--instrument-run",
        nargs="+",
        default=list(DEFAULT_RUN_ARGV),
        metavar="ARG",
        help="command exercising the instrumented project; {manifest} is substituted",
    )
    parser.add_argument("--max-iterations", type=int, default=6)
    parser.add_argument(
        "--keep-instrument-workspaces",
        action="store_true",
        help="retain each staged copy the analyzer builds, cargo output included",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Repair one project.  The exit code is the caller's only signal."""
    args = build_parser().parse_args(argv)
    artifacts = RunArtifacts(args.output / ARTIFACT_DIR)

    with redirect_streams(artifacts.log):
        logging.basicConfig(
            level=logging.DEBUG,
            format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
            force=True,
        )
        try:
            config = RunConfig(
                rust_project=args.rust_project,
                output=args.output,
                test_package=args.test_package,
                c_project=args.c_project,
                agent_binary=args.agent,
                max_iterations=args.max_iterations,
            )
            result = _repair(config, args, artifacts)
        except Exception:
            logger.exception("the run failed")
            return 1

        logger.info(
            "%s: %d occurrence(s) remain",
            "repaired" if result.repaired_all else "incomplete",
            len(result.final.occurrences),
        )
        return 0 if result.repaired_all else 1


def _repair(
    config: RunConfig, args: argparse.Namespace, artifacts: RunArtifacts
) -> RunResult:
    artifacts.write_model("config.json", config)

    instrumentation: Instrumentation = (
        ReplayInstrumentation.from_files(args.replay)
        if args.replay
        else PtrOffsetAnalyzer(
            args.analyzer_root,
            run_argv=args.instrument_run,
            timeout_s=config.instrument_timeout_s,
            artifacts=artifacts.path("instrument"),
            work_root=(
                artifacts.path("workspaces")
                if args.keep_instrument_workspaces
                else None
            ),
        )
    )

    result = run_repair(
        config,
        instrumentation=instrumentation,
        agent=agents.get_agent(config.agent_binary),
        tests=NullTestRunner(),
        artifacts=artifacts,
    )

    artifacts.write_model("report.json", result)
    _report(result)
    return result


def _report(result: RunResult) -> None:
    lines = ""

    lines += f"baseline occurrences: {len(result.baseline.occurrences)}\n"
    lines += f"remaining occurrences: {len(result.final.occurrences)}\n"
    lines += f"iterations: {len(result.iterations)}\n"

    for record in result.iterations:
        index = record.index
        label = record.target.label
        verdict = record.verdict
        status = "accepted" if verdict and verdict.accepted else "rejected"
        detail = "; ".join(verdict.reasons) if verdict and verdict.reasons else ""
        lines += f"  {index}. {label}: {status} {detail}\n"

    if result.unrepaired:
        lines += f"unrepaired targets: {', '.join(result.unrepaired)}"

    logger.info(f"Report:\n{lines}")


if __name__ == "__main__":
    sys.exit(main())
