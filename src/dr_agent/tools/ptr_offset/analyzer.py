"""The `ptr_offset_analyzer` adapter."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple, override

from dr_agent.artifacts import setup_logging
from dr_agent.command import CommandResult, run_command
from dr_agent.instrument import (
    KEPT_LOG_SUFFIX,
    InstrumentationError,
    keep_log,
    open_log,
)
from dr_agent.models import InstrumentationReport
from dr_agent.targets import build_targets
from dr_agent.testrunner import default_testinfra_root
from dr_agent.tools.base import Instrumentation, Span, normalise_path
from dr_agent.tools.ptr_offset.discipline import PtrOffsetOccurrence

logger = logging.getLogger(__name__)

WORK_DIRNAME = "dr-instrument"  # under the project's target/
LOG_NAME = "PTR_ANALYSIS.jsonl"
DEFAULT_TOOLCHAIN = "nightly-2025-06-23"

_FRAME = re.compile(
    r"^\s*\d+:\s+(?P<symbol>\S.*?)\n\s+at (?P<file>.+):(?P<line>\d+):(?P<column>\d+)$",
    re.MULTILINE,
)


def detect_toolchain(
    project: Path | None = None, fallback: str = DEFAULT_TOOLCHAIN
) -> str:
    """Read toolchain from project's `rust-toolchain` / `rust-toolchain.toml`."""
    if project is not None:
        pin = project / "rust-toolchain"
        if pin.is_file():
            text = pin.read_text(encoding="utf-8").strip()
            if text:
                return text
        pin_toml = project / "rust-toolchain.toml"
        if pin_toml.is_file():
            for line in pin_toml.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line.startswith("channel"):
                    val = line.split("=", 1)[-1].strip().strip('"').strip("'")
                    if val:
                        return val
    return fallback


def default_root() -> Path:
    """The analyzer checkout vendored alongside the package."""
    return Path(__file__).resolve().parents[3] / "resources" / "ptr_offset_analyzer"


def parse_log(lines: str | Iterable[str]) -> Iterator[dict[str, Any]]:
    """Decode the tool's JSON-lines log lazily, skipping anything unreadable.

    The runtime logs a line per dynamic hit, with its backtrace, so a log can reach
    gigabytes: given an open file, records are decoded one at a time.
    """
    if isinstance(lines, str):
        lines = lines.splitlines()
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            logger.warning("skipping unreadable log line %d", number)
            continue
        if not isinstance(record, dict):
            logger.warning("skipping non-object log line %d", number)
            continue
        yield record


def enclosing_function(
    backtrace: str, *, file: str, line: int, column: int
) -> str | None:
    """Recover the function containing a logged site from its backtrace.

    The frame reporting the site's own location is the caller of the shim.
    """
    for frame in _FRAME.finditer(backtrace):
        frame_file = normalise_path(frame["file"])
        if (
            int(frame["line"]) == line
            and int(frame["column"]) == column
            and (frame_file == file or frame_file.endswith(f"/{file}"))
        ):
            return _function_name(frame["symbol"])
    return None


class _Record(NamedTuple):
    """One log line with its source location and occurrence metadata."""

    file: str
    line: int
    column: int
    value: int
    backtrace: str


def _read(raw: Mapping[str, Any], *, root: Path | None) -> _Record | None:
    try:
        file = normalise_path(_relative(str(raw["file"]), root))
        reported = int(raw["line"])
        column = int(raw["col"] if "col" in raw else raw["column"])
        value = int(raw["value"])
    except (KeyError, TypeError, ValueError):
        logger.warning("skipping log record without a usable site: %r", raw)
        return None

    return _Record(
        file=file,
        line=reported,
        column=column,
        value=value,
        backtrace=str(raw.get("bt", "")),
    )


def build_report(
    records: Iterable[Mapping[str, Any]],
    *,
    root: Path | None = None,
) -> InstrumentationReport:
    """Aggregate raw log records into one occurrence per site.

    The tool logs a line per dynamic hit, in no particular order, so hits are
    counted and sites are sorted positionally.  Only a site's first record is kept,
    and its function recovered from that record's backtrace alone: memory and time
    then follow the number of sites, not of hits.
    """
    first: dict[tuple[str, int, int], _Record] = {}
    hits: Counter[tuple[str, int, int]] = Counter()
    for raw in records:
        record = _read(raw, root=root)
        if record is None:
            continue
        site = (record.file, record.line, record.column)
        first.setdefault(site, record)
        hits[site] += 1

    ordinals: Counter[tuple[str, str | None, int]] = Counter()
    occurrences: list[PtrOffsetOccurrence] = []
    for site in sorted(first):
        record = first[site]
        function = enclosing_function(
            record.backtrace, file=record.file, line=record.line, column=record.column
        )
        group = (record.file, function, record.column)
        occurrences.append(
            PtrOffsetOccurrence(
                file=Path(record.file),
                span=Span(line=record.line, column=record.column),
                value=record.value,
                function=function,
                ordinal=ordinals[group],
                extra={"hits": hits[site]},
            )
        )
        ordinals[group] += 1

    return InstrumentationReport(occurrences=tuple(occurrences))


class PtrOffsetAnalyzer(Instrumentation):
    """Drives the analyzer directly over a project.

    The tool rewrites sources in memory using VirtualFileLoader, so sources on
    disk are never modified. `CARGO_TARGET_DIR` isolates instrumented build
    artifacts under `project/target/instrumented`.
    """

    name = "ptr-offset"

    def __init__(
        self,
        root: Path | None = None,
        *,
        testinfra_root: Path | None = None,
        test_vectors: Path | None = None,
        toolchain: str | None = None,
        timeout_s: float = 900.0,
        vector_timeout_s: float = 120.0,
        artifacts: Path | None = None,
        debuginfo: bool = True,
    ) -> None:
        self._root = root if root is not None else default_root()
        self._testinfra_root = (testinfra_root or default_testinfra_root()).resolve()
        self._test_vectors = test_vectors.resolve() if test_vectors else None
        self._toolchain = toolchain
        self._timeout_s = timeout_s
        self._vector_timeout_s = vector_timeout_s
        self._artifacts = artifacts
        self._debuginfo = debuginfo
        self._built: str | None = None
        self._calls = 0

    @override
    def report(
        self, project: Path, *, compile_only: bool = False
    ) -> InstrumentationReport:
        project_abs = project.resolve()
        toolchain = self._toolchain or detect_toolchain(project_abs)
        self._build_tool(toolchain=toolchain)
        self._calls += 1
        target_dir = project_abs / "target" / "instrumented"

        # The runtime writes its log in the project's target/, as it does its build:
        # on disk, in the workspace (the log can reach gigabytes, and /tmp may be RAM),
        # and not in the evidence until the run is over (`_keep` compresses it there).
        log = project_abs / "target" / WORK_DIRNAME / LOG_NAME
        log.parent.mkdir(parents=True, exist_ok=True)
        log.unlink(missing_ok=True)  # the runtime appends
        try:
            # Phase A: Compile and instrument the crate
            compile_res = self._compile(
                project_abs, toolchain=toolchain, target_dir=target_dir
            )
            if not compile_res.ok:
                self._keep(compile_res, log=log)
                raise InstrumentationError(
                    f"the instrumented compilation failed "
                    f"(exit {compile_res.exit_code}): {compile_res.output}"
                )

            if compile_only:
                self._keep(compile_res, log=log)
                logger.info("compile-only pass succeeded for %s", project)
                return InstrumentationReport()

            # Phase B: Dynamic test driving via testinfra
            exercise = self._drive_testinfra(
                project_abs,
                toolchain=toolchain,
                log=log,
            )
            log = self._keep(exercise, log=log)

            if not exercise.ok:
                raise InstrumentationError(
                    f"the instrumented test execution failed "
                    f"(exit {exercise.exit_code}): {exercise.output}"
                )

            if not log.exists():
                logger.info("no negative offsets logged for %s", project)
                return InstrumentationReport()

            with open_log(log) as lines:
                report = build_report(parse_log(lines), root=project_abs)
            logger.info("%d site(s) reported for %s", len(report.occurrences), project)
            return report
        finally:
            if self._artifacts is None:
                log.unlink(missing_ok=True)

    def _compile(
        self, project: Path, *, toolchain: str, target_dir: Path
    ) -> CommandResult:
        """Phase A: compile target under RUSTC_WORKSPACE_WRAPPER."""
        argv = ["cargo", "build", "--manifest-path", str(project / "Cargo.toml")]
        return run_command(
            argv,
            cwd=project,
            timeout_s=self._timeout_s,
            env=self._env(toolchain=toolchain, wrapper=True, target_dir=target_dir),
        )

    def _drive_testinfra(
        self,
        project: Path,
        *,
        toolchain: str,
        log: Path,
    ) -> CommandResult:
        """Phase B: dynamically drive tests using testinfra."""
        cmd = [
            "uv",
            "run",
            "--directory",
            str(self._testinfra_root),
            "testinfra",
            "run",
            "--project-dir",
            str(project.resolve()),
            "--vector-timeout",
            str(self._vector_timeout_s),
        ]
        if self._test_vectors is not None:
            cmd.extend(["--test-vectors", str(self._test_vectors.resolve())])

        return run_command(
            cmd,
            cwd=project,
            timeout_s=self._timeout_s,
            env=self._testinfra_env(project, toolchain=toolchain, log=log),
        )

    def _testinfra_env(
        self, project: Path, *, toolchain: str, log: Path
    ) -> dict[str, str]:
        """Environment passed to testinfra with wrapper, logger and runtime settings."""
        runtime = self._root / "runtime" / "target" / "release"
        env = dict(os.environ)
        env["ANALYZER_LOG_FILE"] = str(log.resolve())
        env["RUSTUP_TOOLCHAIN"] = toolchain
        env["RUSTC_WORKSPACE_WRAPPER"] = str(
            self._root / "instrumenter" / "target" / "release" / "instrumenter"
        )
        env["RUSTFLAGS"] = (
            f"-L {runtime / 'deps'} "
            f"--extern runtime_logger={runtime / 'libruntime.rlib'} "
            f"-C instrument-coverage"
        )
        profdata_dir = project.resolve() / "target" / "profdata"
        profdata_dir.mkdir(parents=True, exist_ok=True)
        env["LLVM_PROFILE_FILE"] = str(profdata_dir / "%m_%p.profraw")
        if self._debuginfo:
            # testinfra builds `--release`, which has no debug info: the runtime's
            # backtraces then carry neither locations nor the right symbols, and
            # `enclosing_function` recovers nothing.
            env["CARGO_PROFILE_RELEASE_DEBUG"] = "true"
        return env

    def _keep(self, exercise: CommandResult, *, log: Path) -> Path:
        """Record the call's output, and move its log into the artifacts, compressed.

        Returns where the log now is: in the artifacts (`keep_log`), or where it was
        written when there are none.
        """
        if self._artifacts is None:
            return log
        into = self._artifacts / f"{self._calls:03d}"
        into.mkdir(parents=True, exist_ok=True)
        (into / "run.out").write_text(exercise.output, encoding="utf-8")
        kept = into / (LOG_NAME + KEPT_LOG_SUFFIX)
        kept.unlink(missing_ok=True)
        (into / LOG_NAME).unlink(missing_ok=True)  # kept uncompressed before
        if log.exists():
            keep_log(log, into)
        return kept

    def _build_tool(self, *, toolchain: str) -> None:
        """Build the instrumenter and the runtime shim; cargo no-ops when fresh."""
        if self._built == toolchain:
            return
        for package in ("instrumenter", "runtime"):
            manifest = self._root / package / "Cargo.toml"
            result = run_command(
                ["cargo", "build", "--release", "--manifest-path", str(manifest)],
                cwd=self._root,
                timeout_s=self._timeout_s,
                env=self._build_env(toolchain=toolchain),
            )
            if not result.ok:
                raise InstrumentationError(
                    f"could not build the analyzer's {package} "
                    f"(exit {result.exit_code}): {result.output}"
                )
        self._built = toolchain

    @staticmethod
    def _build_env(*, toolchain: str) -> dict[str, str]:
        """Environment for building the analyzer itself: the toolchain, and none of
        the flags meant for the project under analysis (or set by the caller)."""
        env = {
            key: value
            for key, value in os.environ.items()
            if key not in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS")
        }
        env["RUSTUP_TOOLCHAIN"] = toolchain
        return env

    def _env(
        self,
        *,
        toolchain: str,
        wrapper: bool = False,
        log: Path | None = None,
        target_dir: Path | None = None,
    ) -> dict[str, str]:
        """Inherit environment variables and inject instrumenter/runtime settings.

        `RUSTUP_TOOLCHAIN` sets the toolchain for the compiler and wrapper.
        `CARGO_TARGET_DIR` isolates instrumented build artifacts under
        `project/target/instrumented`.
        `LLVM_PROFILE_FILE` isolates coverage profraw files under target profdata.
        """
        runtime = self._root / "runtime" / "target" / "release"
        env = dict(os.environ)
        env["RUSTUP_TOOLCHAIN"] = toolchain
        env["RUSTFLAGS"] = (
            f"-L {runtime / 'deps'} "
            f"--extern runtime_logger={runtime / 'libruntime.rlib'} "
            f"-C instrument-coverage"
        )
        if wrapper:
            env["RUSTC_WORKSPACE_WRAPPER"] = str(
                self._root / "instrumenter" / "target" / "release" / "instrumenter"
            )
            if target_dir is not None:
                env["CARGO_TARGET_DIR"] = str(target_dir)
                profdata_dir = target_dir / "profdata"
                profdata_dir.mkdir(parents=True, exist_ok=True)
                env["LLVM_PROFILE_FILE"] = str(profdata_dir / "%m_%p.profraw")
        if log is not None:
            env["ANALYZER_LOG_FILE"] = str(log)
        return env


def _relative(value: str, root: Path | None) -> str:
    """Render a reported path relative to the project it was reported from."""
    path = Path(value)
    if root is None or not path.is_absolute():
        return value
    try:
        return str(path.relative_to(root))
    except ValueError:
        logger.debug("reported path lies outside the project: %s", path)
        return value


def _function_name(symbol: str) -> str:
    """Reduce a backtrace symbol to the function's own name."""
    return symbol.split("::{{closure}}")[0].rsplit("::", 1)[-1]


def format_report(report: InstrumentationReport, *, function: str | None = None) -> str:
    """Format an instrumentation report grouped by target function."""
    if function is not None:
        report = report.for_function(function)
        if not report.occurrences:
            return (
                f"All negative pointer offsets in function `{function}` "
                "resolved! (0 occurrences)"
            )
        total = len(report.occurrences)
        header = (
            f"Negative Pointer Offset Report for function `{function}`: "
            f"{total} occurrence(s)"
        )
    else:
        if not report.occurrences:
            return "All negative pointer offsets resolved! (0 occurrences)"
        total = len(report.occurrences)
        targets = build_targets(report)
        header = (
            f"Negative Pointer Offset Report: {total} occurrence(s) "
            f"across {len(targets)} function(s)"
        )

    targets = build_targets(report)
    lines = [header, ""]
    for target in targets:
        fn = target.function or "<unknown function>"
        count = len(target.occurrences)
        lines.append(f"Function: {target.file}::{fn} ({count} occurrence(s)):")
        for occ in target.occurrences:
            span = occ.span
            loc = (
                f"Line {span.line}, Col {span.column}" if span.line else span.identity()
            )
            val = (
                f" | value: {occ.value}" if isinstance(occ, PtrOffsetOccurrence) else ""
            )
            hits = f" | hits: {occ.extra['hits']}" if "hits" in occ.extra else ""
            lines.append(f"  - {loc}{val}{hits}")
        lines.append("")
    return "\n".join(lines).strip()


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for standalone ptr_offset_analyzer execution."""
    parser = argparse.ArgumentParser(
        description="Run ptr_offset_analyzer dynamic instrumentation on a Rust project."
    )
    parser.add_argument(
        "--rust-project",
        type=Path,
        required=True,
        help="input Rust project directory",
    )
    parser.add_argument(
        "-f",
        "--function",
        type=str,
        default=None,
        help="filter report occurrences to a specific function name",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="output JSON file for InstrumentationReport (default: stdout)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="output raw JSON instead of formatted summary (when --output is unset)",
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
        help="ptr_offset_analyzer checkout (default: vendored copy)",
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
            f"fallback: {DEFAULT_TOOLCHAIN})"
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


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for running ptr_offset_analyzer standalone."""
    parser = build_parser()
    args = parser.parse_args(argv)

    setup_logging(level=logging.INFO)

    analyzer = PtrOffsetAnalyzer(
        root=args.analyzer_root,
        testinfra_root=args.testinfra_root,
        test_vectors=args.test_vectors,
        toolchain=args.toolchain,
        timeout_s=args.timeout_s,
        vector_timeout_s=args.vector_timeout_s,
        artifacts=args.artifacts_dir,
        debuginfo=args.debuginfo,
    )

    try:
        report = analyzer.report(args.rust_project, compile_only=args.compile_only)
    except Exception as exc:
        logger.error("instrumentation failed: %s", exc)
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.function is not None:
        report = report.for_function(args.function)

    report_json = report.model_dump_json(indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report_json, encoding="utf-8")
        logger.info("wrote report to %s", args.output)
    elif args.json:
        print(report_json)
    else:
        print(format_report(report, function=args.function))

    return 0


if __name__ == "__main__":
    sys.exit(main())
