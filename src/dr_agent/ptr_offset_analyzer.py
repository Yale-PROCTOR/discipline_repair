"""The `ptr_offset_analyzer` adapter."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
import sys
import tempfile
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, NamedTuple

from dr_agent import project as project_ops
from dr_agent.artifacts import setup_logging
from dr_agent.command import CommandResult, run_command
from dr_agent.instrument import InstrumentationError
from dr_agent.models import (
    InstrumentationReport,
    Occurrence,
    Span,
    normalise_path,
)

logger = logging.getLogger(__name__)

LOG_NAME = "PTR_ANALYSIS.jsonl"

DEFAULT_RUN_ARGV = ("cargo", "run", "--manifest-path", "{manifest}")
DEFAULT_TOOLCHAIN = "nightly"

_OBSTACLES = ("rust-toolchain", "rust-toolchain.toml")

_FRAME = re.compile(
    r"^\s*\d+:\s+(?P<symbol>\S.*?)\n\s+at (?P<file>.+):(?P<line>\d+):(?P<column>\d+)$",
    re.MULTILINE,
)


def default_root() -> Path:
    """The analyzer checkout vendored alongside the package."""
    return Path(__file__).resolve().parent.parent / "resources" / "ptr_offset_analyzer"


def parse_log(text: str) -> list[dict[str, Any]]:
    """Decode the tool's JSON-lines log, skipping anything unreadable."""
    records: list[dict[str, Any]] = []
    for number, line in enumerate(text.splitlines(), start=1):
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
        records.append(record)
    return records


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


def build_report(
    records: Sequence[Mapping[str, Any]],
    *,
    root: Path | None = None,
) -> InstrumentationReport:
    """Aggregate raw log records into one occurrence per site.

    The tool logs a line per dynamic hit, in no particular order, so hits are
    counted and sites are sorted positionally.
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
    occurrences: list[Occurrence] = []
    for site in sorted(first):
        record = first[site]
        group = (record.file, record.function, record.column)
        occurrences.append(
            Occurrence(
                file=Path(record.file),
                span=Span(line=record.line, column=record.column),
                value=record.value,
                function=record.function,
                ordinal=ordinals[group],
                extra={"hits": hits[site]},
            )
        )
        ordinals[group] += 1

    return InstrumentationReport(occurrences=tuple(occurrences))


class PtrOffsetAnalyzer:
    """Drives the analyzer over a throwaway copy of the project.

    The tool rewrites sources in memory using VirtualFileLoader, so it is never
    pointed at the workspace the agent edits.
    """

    name = "ptr-offset"

    def __init__(
        self,
        root: Path | None = None,
        *,
        run_argv: Sequence[str] = DEFAULT_RUN_ARGV,
        toolchain: str = DEFAULT_TOOLCHAIN,
        timeout_s: float = 900.0,
        work_root: Path | None = None,
        artifacts: Path | None = None,
    ) -> None:
        self._root = root if root is not None else default_root()
        self._run_argv = tuple(run_argv)
        self._toolchain = toolchain
        self._timeout_s = timeout_s
        self._work_root = work_root
        self._artifacts = artifacts
        self._built = False
        self._calls = 0

    def report(
        self, project: Path, *, compile_only: bool = False
    ) -> InstrumentationReport:
        self._build_tool()
        with self._workdir() as work:
            staged, run = work / "project", work / "run"
            run.mkdir(parents=True)

            project_ops.stage_copy(project, staged)
            _clear_obstacles(staged)

            log = run / LOG_NAME
            if compile_only:
                exercise = self._compile_check(staged, cwd=run)
                self._keep(exercise, log=log)
                if not exercise.ok:
                    raise InstrumentationError(
                        "the instrumented compilation failed "
                        f"(exit {exercise.exit_code}): {exercise.output}"
                    )
                logger.info("compile-only pass succeeded for %s", project)
                return InstrumentationReport()

            exercise = self._exercise(staged, cwd=run, log=log)

            self._keep(exercise, log=log)

            if not exercise.ok:
                raise InstrumentationError(
                    f"the instrumented program failed (exit {exercise.exit_code}): "
                    f"{exercise.output}"
                )
            if not log.exists():
                logger.info("no negative offsets logged for %s", project)
                return InstrumentationReport()

            report = build_report(parse_log(log.read_text()), root=staged)
            logger.info("%d site(s) reported for %s", len(report.occurrences), project)
            return report

    def _keep(
        self,
        exercise: CommandResult,
        *,
        log: Path,
    ) -> None:
        """Copy out what explains this pass; the staged tree does not survive it."""
        if self._artifacts is None:
            return
        into = self._artifacts / f"{self._calls:03d}"
        into.mkdir(parents=True, exist_ok=True)
        (into / "run.out").write_text(exercise.output, encoding="utf-8")
        if log.exists():
            shutil.copyfile(log, into / LOG_NAME)

    def _build_tool(self) -> None:
        """Build the instrumenter and the runtime shim; cargo no-ops when fresh."""
        if self._built:
            return
        for package in ("instrumenter", "runtime"):
            manifest = self._root / package / "Cargo.toml"
            result = run_command(
                ["cargo", "build", "--release", "--manifest-path", str(manifest)],
                cwd=self._root,
                timeout_s=self._timeout_s,
                env=self._env(),
            )
            if not result.ok:
                raise InstrumentationError(
                    f"could not build the analyzer's {package} "
                    f"(exit {result.exit_code}): {result.output}"
                )
        self._built = True

    def _compile_check(self, staged: Path, *, cwd: Path) -> CommandResult:
        """Run cargo check with the instrumenter wrapper to test compilation only."""
        argv = [
            "cargo",
            "check",
            "--manifest-path",
            str(staged / "Cargo.toml"),
        ]
        return run_command(
            argv,
            cwd=cwd,
            timeout_s=self._timeout_s,
            env=self._env(wrapper=True),
        )

    def _exercise(self, staged: Path, *, cwd: Path, log: Path) -> CommandResult:
        """Run the instrumented program, which appends the log to `log`."""
        argv = []
        for part in self._run_argv:
            if part == "{manifest}":
                argv.append(str(staged / "Cargo.toml"))
            elif part == "{project}":
                argv.append(str(staged))
            else:
                argv.append(part)
        return run_command(
            argv,
            cwd=cwd,
            timeout_s=self._timeout_s,
            env=self._env(wrapper=True, log=log),
        )

    def _env(self, *, wrapper: bool = False, log: Path | None = None) -> dict[str, str]:
        """`run_command` replaces the environment, so inherit it explicitly.

        `RUSTUP_TOOLCHAIN` overrides any pin the project carries: the instrumenter
        is dynamically linked against its own toolchain's `librustc_driver`.
        """
        runtime = self._root / "runtime" / "target" / "release"
        env = dict(os.environ)
        env["RUSTUP_TOOLCHAIN"] = self._toolchain
        env["RUSTFLAGS"] = (
            f"-L {runtime / 'deps'} "
            f"--extern runtime_logger={runtime / 'libruntime.rlib'}"
        )
        if wrapper:
            env["RUSTC_WORKSPACE_WRAPPER"] = str(
                self._root / "instrumenter" / "target" / "release" / "instrumenter"
            )
        if log is not None:
            env["ANALYZER_LOG_FILE"] = str(log)
        return env

    @contextmanager
    def _workdir(self) -> Iterator[Path]:
        """A directory for one run, discarded unless `work_root` was configured."""
        self._calls += 1
        if self._work_root is None:
            with tempfile.TemporaryDirectory(prefix="dr-instrument-") as name:
                yield Path(name)
            return
        work = self._work_root / f"instrument-{self._calls:03d}"
        work.mkdir(parents=True)
        logger.info("keeping instrumentation workspace %s", work)
        yield work


class _Record(NamedTuple):
    """One log line with its source location and occurrence metadata."""

    file: str
    line: int
    column: int
    value: int
    function: str | None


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
        function=enclosing_function(
            str(raw.get("bt", "")), file=file, line=reported, column=column
        ),
    )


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


def _clear_obstacles(staged: Path) -> None:
    """Remove toolchain pin files from the staged project copy.

    `rust-toolchain` and `rust-toolchain.toml` displace the host nightly
    toolchain against which the instrumenter is dynamically linked.  `build.rs`
    is retained as the compiler callback allows compilation to continue.
    """
    for name in _OBSTACLES:
        path = staged / name
        if path.exists():
            path.unlink()
            logger.debug("removed %s from the staged copy", name)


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
        "-o",
        "--output",
        type=Path,
        default=None,
        help="output JSON file for InstrumentationReport (default: stdout)",
    )
    parser.add_argument(
        "--compile-only",
        action="store_true",
        help=(
            "only run compilation/static instrumentation check (cargo check), "
            "skipping dynamic execution"
        ),
    )
    parser.add_argument(
        "--instrument-run",
        nargs="+",
        default=list(DEFAULT_RUN_ARGV),
        metavar="ARG",
        help=(
            "command exercising the instrumented project; "
            "{manifest} and {project} are substituted"
        ),
    )
    parser.add_argument(
        "--analyzer-root",
        type=Path,
        default=None,
        help="ptr_offset_analyzer checkout (default: vendored copy)",
    )
    parser.add_argument(
        "--toolchain",
        default=DEFAULT_TOOLCHAIN,
        help="rustup toolchain override (default: nightly)",
    )
    parser.add_argument(
        "--timeout-s",
        type=float,
        default=900.0,
        help="timeout in seconds for analyzer run",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=None,
        help="artifacts directory to save run logs and outputs",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="keep staged instrumentation workspaces in this directory",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for running ptr_offset_analyzer standalone."""
    parser = build_parser()
    args = parser.parse_args(argv)

    setup_logging(level=logging.INFO)

    analyzer = PtrOffsetAnalyzer(
        root=args.analyzer_root,
        run_argv=tuple(args.instrument_run),
        toolchain=args.toolchain,
        timeout_s=args.timeout_s,
        work_root=args.work_dir,
        artifacts=args.artifacts_dir,
    )

    try:
        report = analyzer.report(args.rust_project, compile_only=args.compile_only)
    except Exception as exc:
        logger.error("instrumentation failed: %s", exc)
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    report_json = report.model_dump_json(indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report_json, encoding="utf-8")
        logger.info("wrote report to %s", args.output)
    else:
        print(report_json)

    return 0


if __name__ == "__main__":
    sys.exit(main())
