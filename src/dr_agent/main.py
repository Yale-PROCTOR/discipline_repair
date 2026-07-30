from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from dr_agent import agents, runner
from dr_agent.analyzer import DEFAULT_RUN_ARGV
from dr_agent.artifacts import ARTIFACT_DIR, RunArtifacts, redirect_streams
from dr_agent.config import RunConfig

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
        "--agent-model",
        default=None,
        help="pin the agent binary to this model (default: the binary's own)",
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
            result = runner.run(_config(args), artifacts)
        except Exception:
            logger.exception("the run failed")
            return 1

        logger.info(
            "%s: %d occurrence(s) remain",
            "repaired" if result.repaired_all else "incomplete",
            len(result.final.occurrences),
        )
        return 0 if result.repaired_all else 1


def _config(args: argparse.Namespace) -> RunConfig:
    return RunConfig(
        rust_project=args.rust_project,
        output=args.output,
        test_package=args.test_package,
        c_project=args.c_project,
        agent_binary=args.agent,
        agent_model=args.agent_model,
        max_iterations=args.max_iterations,
        replay=tuple(args.replay or ()),
        analyzer_root=args.analyzer_root,
        instrument_run=tuple(args.instrument_run),
        keep_instrument_workspaces=args.keep_instrument_workspaces,
    )


if __name__ == "__main__":
    sys.exit(main())
