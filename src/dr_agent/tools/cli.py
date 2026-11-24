"""The analyzer commands (`axm-violation-analyzer`, `ptr-offset-analyzer`).

One command line for every tool. By default it prints the site document (JSON, as
`dr_agent.tools.sites` renders it for the agent). The agent's check script asks for a
summary against the attempt's start instead (`--since`), with the document in a
file (`--sites`); `--report` prints the sites for a reader.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Protocol

from dr_agent.artifacts import setup_logging
from dr_agent.models import InstrumentationReport
from dr_agent.tools.axm_violation import analyzer as axm_violation
from dr_agent.tools.base import Occurrence, normalise_path
from dr_agent.tools.ptr_offset import analyzer as ptr_offset
from dr_agent.tools.sites import (
    Snapshot,
    compare,
    position,
    render,
    site_document,
    summary,
)

logger = logging.getLogger(__name__)

OBSERVED = "by the check"


class Analyzer(Protocol):
    def report(
        self,
        project: Path,
        *,
        compile_only: bool = False,
        evidence: Path | None = None,
    ) -> InstrumentationReport: ...


def build_parser(
    name: str, description: str, *, default_toolchain: str
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=name, description=description)
    parser.add_argument(
        "--rust-project",
        type=Path,
        required=True,
        help="input Rust project directory",
    )
    output = parser.add_argument_group(
        "output", "by default, the sites of the whole project as JSON on stdout"
    )
    output.add_argument(
        "--report",
        action="store_true",
        help="print the sites for a reader instead, by function",
    )
    output.add_argument(
        "-f",
        "--function",
        type=str,
        default=None,
        help="with --report, only the sites in this function",
    )
    output.add_argument(
        "--since",
        type=Path,
        default=None,
        help=(
            "print a summary against this earlier site document instead: the count "
            "then and now, the causes gone and new, the causes now, what is newly "
            "hidden"
        ),
    )
    output.add_argument(
        "--sites",
        type=Path,
        default=None,
        help="write the site document (JSON) to this file instead of stdout",
    )
    output.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help=(
            "write the full InstrumentationReport (JSON, as dr-agent records and "
            "replays it) to this file"
        ),
    )
    output.add_argument(
        "--log-file",
        type=Path,
        default=None,
        help="write the log to this file instead of stderr",
    )
    parser.add_argument(
        "--compile-only",
        action="store_true",
        help=(
            "only run compilation/static instrumentation pass (cargo build), "
            "skipping dynamic execution"
        ),
    )
    parser.add_argument(
        "--analyzer-root",
        type=Path,
        default=None,
        help=f"{name.removesuffix('-analyzer')} analyzer checkout (default: vendored)",
    )
    parser.add_argument(
        "--testinfra-root",
        type=Path,
        default=None,
        help="test_infrastructure checkout (default: vendored copy)",
    )
    parser.add_argument(
        "--test-vectors",
        type=Path,
        default=None,
        help="external test vectors for testinfra, instead of the project's own",
    )
    parser.add_argument(
        "--toolchain",
        default=None,
        help=(
            f"rustup toolchain override (default: auto-detect from project, "
            f"fallback: {default_toolchain})"
        ),
    )
    parser.add_argument(
        "--timeout-s",
        type=float,
        default=900.0,
        help="timeout in seconds for each command of the analyzer run",
    )
    parser.add_argument(
        "--vector-timeout-s",
        type=float,
        default=120.0,
        help="timeout in seconds for one test vector under instrumentation",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=None,
        help="artifacts directory to save run logs and outputs",
    )
    parser.add_argument(
        "--no-debuginfo",
        dest="debuginfo",
        action="store_false",
        help="build without debug info; the enclosing functions are not recovered",
    )
    return parser


def run(
    argv: Sequence[str] | None,
    *,
    name: str,
    description: str,
    analyzer: Callable[..., Analyzer],
    default_toolchain: str,
) -> int:
    """Parse `argv`, run the analyzer `analyzer(**options)` makes, print or write."""
    parser = build_parser(name, description, default_toolchain=default_toolchain)
    args = parser.parse_args(argv)
    _log_to(args.log_file)

    try:
        report = analyzer(
            root=args.analyzer_root,
            testinfra_root=args.testinfra_root,
            test_vectors=args.test_vectors,
            toolchain=args.toolchain,
            timeout_s=args.timeout_s,
            vector_timeout_s=args.vector_timeout_s,
            debuginfo=args.debuginfo,
        ).report(
            args.rust_project,
            compile_only=args.compile_only,
            evidence=args.artifacts_dir,
        )
    except Exception as exc:
        logger.error("instrumentation failed: %s", exc)
        where = f" (log: {args.log_file})" if args.log_file else ""
        print(f"Error: {exc}{where}", file=sys.stderr)
        return 1

    if args.output is not None:
        _write(args.output, report.model_dump_json(indent=2))
        logger.info("wrote report to %s", args.output)
    document = render(site_document(report, observed=OBSERVED))
    if args.sites is not None:
        _write(args.sites, document)

    if args.report:
        print(format_report(report, function=args.function))
    elif args.since is not None:
        print(_summary(report, args.since, sites=args.sites))
    elif args.sites is None and args.output is None:
        print(document, end="")
    return 0


def _summary(report: InstrumentationReport, since: Path, *, sites: Path | None) -> str:
    now = Snapshot.of(report)
    try:
        start = Snapshot.of_document(json.loads(since.read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        logger.warning("cannot read %s: %s", since, exc)
        text = f"{summary(now)}\n(Not compared: cannot read {since}.)"
    else:
        progress = compare(start, now)
        text = summary(now, progress, since="the start of this attempt")
    if sites is not None:
        text += f"\nThe whole list: {sites}"
    return text


def _log_to(path: Path | None) -> None:
    if path is None:
        setup_logging(level=logging.INFO)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        filename=path,
        filemode="w",
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def format_report(report: InstrumentationReport, *, function: str | None = None) -> str:
    """The sites for a reader: by function, each as `describe()` gives it, then
    the places hidden from the analysis, whatever the function."""
    if function is not None:
        report = report.for_function(function)
    total = len(report.occurrences)
    plural = "s" if total != 1 else ""
    groups = _by_function(report.occurrences)
    if function is not None:
        header = f"{total} site{plural} in function `{function}`"
    else:
        header = f"{total} site{plural} in {len(groups)} function(s)"
    lines = [header]
    for (file, name), occurrences in groups.items():
        where = name or "<unknown function>"
        lines.extend(["", f"{file}::{where}: {len(occurrences)}:"])
        for occurrence in occurrences:
            first, *rest = occurrence.describe().splitlines()
            lines.append(f"  - {first}")
            lines.extend(f"    {line}" for line in rest)
    if report.concealed:
        lines.extend(
            [
                "",
                (
                    f"Hidden from the analysis: {len(report.concealed)} site(s). It "
                    "cannot check what is reached through them, and a repair that "
                    "adds one is rejected:"
                ),
            ]
        )
        lines.extend(f"  - {site.describe()}" for site in report.concealed)
    return "\n".join(lines)


def _by_function(
    occurrences: Iterable[Occurrence],
) -> dict[tuple[str, str | None], list[Occurrence]]:
    """By file and function, in position order."""
    groups: dict[tuple[str, str | None], list[Occurrence]] = {}
    for occurrence in sorted(occurrences, key=position):
        file = normalise_path(occurrence.file)
        groups.setdefault((file, occurrence.function), []).append(occurrence)
    return dict(sorted(groups.items(), key=lambda item: (item[0][0], item[0][1] or "")))


def axm_violation_main(argv: Sequence[str] | None = None) -> int:
    return run(
        argv,
        name="axm-violation-analyzer",
        description="Run the AXM violation analyzer on a Rust project's test suite.",
        analyzer=axm_violation.AxmViolationAnalyzer,
        default_toolchain=axm_violation.DEFAULT_TOOLCHAIN,
    )


def ptr_offset_main(argv: Sequence[str] | None = None) -> int:
    return run(
        argv,
        name="ptr-offset-analyzer",
        description="Run the negative pointer offset analyzer on a Rust project's "
        "test suite.",
        analyzer=ptr_offset.PtrOffsetAnalyzer,
        default_toolchain=ptr_offset.DEFAULT_TOOLCHAIN,
    )
