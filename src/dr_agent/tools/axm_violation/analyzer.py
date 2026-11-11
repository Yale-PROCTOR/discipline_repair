"""The `axm_violation_analyzer` adapter."""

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
from dr_agent.models import ConcealedSite, InstrumentationReport
from dr_agent.targets import build_targets
from dr_agent.testrunner import default_testinfra_root
from dr_agent.tools.axm_violation.discipline import (
    MAX_CAUSES,
    AxmCause,
    AxmViolationOccurrence,
    cause_key,
)
from dr_agent.tools.base import Instrumentation, Span, normalise_path

logger = logging.getLogger(__name__)

WORK_DIRNAME = "dr-instrument"  # under the project's target/
LOG_NAME = "AXM_ANALYSIS.jsonl"
LINEAGE_NAME = "AXM_LINEAGE.jsonl"
"""Where the runtime records lost lineage, beside the log: evidence, and the source
of the report's concealed sites (`concealed_sites`)."""
CONCEALING_REASONS = {"Integer": "made from an integer"}
"""Lost-lineage reasons that only code hiding a pointer produces: a pointer made
from an integer comes from nowhere the analysis can follow. The other reasons
also come from code written in good faith (a new `Vec`, a pointer loaded from
memory)."""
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
    return Path(__file__).resolve().parents[3] / "resources" / "axm_violation_analyzer"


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
    access: str
    cause: AxmCause
    backtrace: str


def _format_site(site: Mapping[str, Any], root: Path | None) -> str:
    """`file:line:column`, or as much of it as the record has."""
    file = _relative(str(site.get("file", "")), root)
    line = site.get("line")
    column = site.get("column", site.get("col"))
    if line is not None and column is not None:
        return f"{file}:{line}:{column}"
    if line is not None:
        return f"{file}:{line}"
    return file


def _tag(raw: Any, root: Path | None) -> tuple[str, str, str]:
    """The name of a record's tag, the site where it got its value, and the named
    pointer it derives from (temporaries only).

    Older logs carry tags as plain ids, which name nothing, and no `from`.
    """
    if not isinstance(raw, Mapping):
        return "", "", ""
    metadata = raw.get("metadata", raw)
    if not isinstance(metadata, Mapping):
        return "", "", ""
    site = metadata.get("site")
    return (
        str(metadata.get("name", "")),
        _format_site(site, root) if isinstance(site, Mapping) else "",
        str(metadata.get("from", "")),
    )


def _read(raw: Mapping[str, Any], *, root: Path | None) -> _Record | None:
    try:
        if "file" in raw and "line" in raw:
            raw_file = str(raw["file"])
            reported = int(raw["line"])
            column = int(raw.get("col", raw.get("column", 0)))
            backtrace = str(raw.get("bt", ""))
        elif "site" in raw:
            site_val = raw["site"]
            if isinstance(site_val, Mapping):
                raw_file = str(site_val.get("file", ""))
                reported = int(site_val.get("line", 0))
                column = int(site_val.get("column", site_val.get("col", 0)))
                backtrace = str(site_val.get("backtrace", raw.get("bt", "")))
            else:
                parts = str(site_val).rsplit(":", 2)
                if len(parts) == 3:
                    raw_file, reported, column = parts[0], int(parts[1]), int(parts[2])
                elif len(parts) == 2:
                    raw_file, reported, column = parts[0], int(parts[1]), 0
                else:
                    raw_file, reported, column = parts[0], 0, 0
                backtrace = str(raw.get("bt", ""))
        else:
            logger.warning("skipping log record without a usable site: %r", raw)
            return None

        file = normalise_path(_relative(raw_file, root))
        access = str(raw.get("access", "read")).lower()
        by_site_raw = raw.get("by_site", "")
        if isinstance(by_site_raw, Mapping):
            by_site = _format_site(by_site_raw, root)
        else:
            by_site = _relative(str(by_site_raw), root)
        pointer, pointer_site, pointer_from = _tag(raw.get("tag"), root)
        by_pointer, by_pointer_site, by_pointer_from = _tag(raw.get("by_tag"), root)
        hit, hit_site, hit_from = _tag(raw.get("hit_tag"), root)
        outside_raw = raw.get("outside")
        outside = (
            _format_site(outside_raw, root) if isinstance(outside_raw, Mapping) else ""
        )
    except (KeyError, TypeError, ValueError):
        logger.warning("skipping log record with invalid fields: %r", raw)
        return None

    return _Record(
        file=file,
        line=reported,
        column=column,
        access=access,
        cause=AxmCause(
            by_site=by_site,
            pointer=pointer,
            pointer_site=pointer_site,
            by_pointer=by_pointer,
            by_pointer_site=by_pointer_site,
            pointer_from=pointer_from,
            by_pointer_from=by_pointer_from,
            hit=hit,
            hit_site=hit_site,
            hit_from=hit_from,
            outside=outside,
        ),
        backtrace=backtrace,
    )


def concealed_sites(
    records: Iterable[Mapping[str, Any]], *, root: Path | None = None
) -> tuple[ConcealedSite, ...]:
    """The pointers hidden from the analysis, one per site, from the lineage log's
    records of `CONCEALING_REASONS`."""
    sites: dict[tuple[str, int, int], ConcealedSite] = {}
    for raw in records:
        how = CONCEALING_REASONS.get(str(raw.get("reason", "")))
        site = raw.get("site")
        if how is None or not isinstance(site, Mapping):
            continue
        try:
            file = normalise_path(_relative(str(site["file"]), root))
            line = int(site["line"])
            column = int(site.get("column", 0))
        except (KeyError, TypeError, ValueError):
            logger.warning("skipping lineage record without a usable site: %r", raw)
            continue
        name = str(raw.get("name", ""))
        pointer = (
            f"pointer `{name}`" if name and not name.startswith("<") else "pointer"
        )
        sites.setdefault(
            (file, line, column),
            ConcealedSite(
                file=Path(file), line=line, column=column, what=f"{pointer} {how}"
            ),
        )
    return tuple(sites[position] for position in sorted(sites))


def _site_order(site: str) -> tuple[str, int, int]:
    """Sorts `file:line:column` by position, not as text."""
    file, numbers = site, []
    for _ in range(2):
        head, sep, tail = file.rpartition(":")
        if not sep or not tail.isdigit():
            break
        file, numbers = head, [int(tail), *numbers]
    line, column = [*numbers, 0, 0][:2]
    return file, line, column


def _cause_order(cause: AxmCause) -> tuple[Any, ...]:
    return (
        _site_order(cause.by_site),
        _site_order(cause.pointer_site),
        _site_order(cause.by_pointer_site),
        cause.pointer,
        cause.by_pointer,
        cause.pointer_from,
        cause.by_pointer_from,
        _site_order(cause.hit_site),
        _site_order(cause.outside),
        cause.hit,
        cause.hit_from,
    )


def build_report(
    records: Iterable[Mapping[str, Any]],
    *,
    root: Path | None = None,
) -> InstrumentationReport:
    """Aggregate raw log records into one occurrence per site.

    The tool logs a line per dynamic hit, in no particular order; sites are sorted
    positionally.  A site's function is recovered from its first record's backtrace
    alone, and its distinct causes are collected, sorted by position, and kept up
    to `MAX_CAUSES`, with where each one is fixed (`cause_keys`) for all of them:
    memory and time then follow the number of sites and causes, not of hits.
    """
    first: dict[tuple[str, int, int], _Record] = {}
    causes: dict[tuple[str, int, int], set[AxmCause]] = {}
    for raw in records:
        record = _read(raw, root=root)
        if record is None:
            continue
        site = (record.file, record.line, record.column)
        first.setdefault(site, record)
        if record.cause != AxmCause():
            causes.setdefault(site, set()).add(record.cause)

    ordinals: Counter[tuple[str, str | None, int]] = Counter()
    occurrences: list[AxmViolationOccurrence] = []
    for site in sorted(first):
        record = first[site]
        function = enclosing_function(
            record.backtrace, file=record.file, line=record.line, column=record.column
        )
        group = (record.file, function, record.column)
        site_causes = sorted(causes.get(site, ()), key=_cause_order)
        occurrences.append(
            AxmViolationOccurrence(
                file=Path(record.file),
                span=Span(line=record.line, column=record.column),
                access=record.access,
                causes=tuple(site_causes[:MAX_CAUSES]),
                more_causes=max(len(site_causes) - MAX_CAUSES, 0),
                cause_keys=tuple(dict.fromkeys(map(cause_key, site_causes))),
                function=function,
                ordinal=ordinals[group],
            )
        )
        ordinals[group] += 1

    return InstrumentationReport(occurrences=tuple(occurrences))


class AxmViolationAnalyzer(Instrumentation):
    """Drives the AXM violation analyzer directly over a project.

    The tool rewrites sources in memory using VirtualFileLoader, so sources on
    disk are never modified. `CARGO_TARGET_DIR` isolates instrumented build
    artifacts under `project/target/instrumented`.
    """

    name = "axm-violation"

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
        lineage = log.with_name(LINEAGE_NAME)
        log.unlink(missing_ok=True)  # the runtime appends, to both
        lineage.unlink(missing_ok=True)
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
            # Kept beside the log, compressed as it is.
            kept_lineage = log.with_name(LINEAGE_NAME + log.name.removeprefix(LOG_NAME))

            if not exercise.ok:
                raise InstrumentationError(
                    f"the instrumented test execution failed "
                    f"(exit {exercise.exit_code}): {exercise.output}"
                )

            if log.exists():
                with open_log(log) as lines:
                    report = build_report(parse_log(lines), root=project_abs)
            else:
                logger.info("no AXM violations logged for %s", project)
                report = InstrumentationReport()
            if kept_lineage.exists():
                with open_log(kept_lineage) as lines:
                    concealed = concealed_sites(parse_log(lines), root=project_abs)
                report = report.model_copy(update={"concealed": concealed})
            logger.info(
                "%d site(s) reported, %d concealed, for %s",
                len(report.occurrences),
                len(report.concealed),
                project,
            )
            return report
        finally:
            if self._artifacts is None:
                log.unlink(missing_ok=True)
                lineage.unlink(missing_ok=True)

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
            f"--extern runtime_logger={runtime / 'libruntime.rlib'}"
        )
        if self._debuginfo:
            # testinfra builds `--release`, which has no debug info: the runtime's
            # backtraces then carry neither locations nor the right symbols, and
            # `enclosing_function` recovers nothing.
            env["CARGO_PROFILE_RELEASE_DEBUG"] = "true"
        return env

    def _keep(self, exercise: CommandResult, *, log: Path) -> Path:
        """Record the call's output, and move its logs into the artifacts, compressed.

        The lineage log, if the runtime wrote one, goes beside the violation log.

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
        lineage = log.with_name(LINEAGE_NAME)
        (into / (LINEAGE_NAME + KEPT_LOG_SUFFIX)).unlink(missing_ok=True)
        if lineage.exists():
            keep_log(lineage, into)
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
        """Inherit environment variables and inject instrumenter/runtime settings."""
        runtime = self._root / "runtime" / "target" / "release"
        env = dict(os.environ)
        env["RUSTUP_TOOLCHAIN"] = toolchain
        env["RUSTFLAGS"] = (
            f"-L {runtime / 'deps'} "
            f"--extern runtime_logger={runtime / 'libruntime.rlib'}"
        )
        if wrapper:
            env["RUSTC_WORKSPACE_WRAPPER"] = str(
                self._root / "instrumenter" / "target" / "release" / "instrumenter"
            )
            if target_dir is not None:
                env["CARGO_TARGET_DIR"] = str(target_dir)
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
    """Format an instrumentation report grouped by target function, then the
    sites the code hides from the analysis, whatever the function."""
    body = _format_occurrences(report, function=function)
    if not report.concealed:
        return body
    lines = [
        body,
        "",
        (
            f"Hidden from the analysis: {len(report.concealed)} site(s). It cannot "
            "check what is reached through them, and a repair that adds one is "
            "rejected:"
        ),
    ]
    lines.extend(f"  - {site.describe()}" for site in report.concealed)
    return "\n".join(lines)


def _format_occurrences(
    report: InstrumentationReport, *, function: str | None = None
) -> str:
    if function is not None:
        report = report.for_function(function)
        if not report.occurrences:
            return (
                f"All AXM violations in function `{function}` resolved! (0 occurrences)"
            )
        total = len(report.occurrences)
        header = (
            f"AXM Violation Report for function `{function}`: {total} occurrence(s)"
        )
    else:
        if not report.occurrences:
            return "All AXM violations resolved! (0 occurrences)"
        total = len(report.occurrences)
        targets = build_targets(report)
        header = (
            f"AXM Violation Report: {total} occurrence(s) "
            f"across {len(targets)} function(s)"
        )

    targets = build_targets(report)
    lines = [header, ""]
    for target in targets:
        fn = target.function or "<unknown function>"
        count = len(target.occurrences)
        lines.append(f"Function: {target.file}::{fn} ({count} occurrence(s)):")
        for occ in target.occurrences:
            # As the repair prompt shows it, so the agent reads one format.
            first, *rest = occ.describe().splitlines()
            lines.append(f"  - {first}")
            lines.extend(f"    {line}" for line in rest)
        lines.append("")
    return "\n".join(lines).strip()


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for standalone axm_violation_analyzer execution."""
    parser = argparse.ArgumentParser(
        description=(
            "Run axm_violation_analyzer dynamic instrumentation on a Rust project."
        )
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
        help="axm_violation_analyzer checkout (default: vendored copy)",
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
    """CLI entry point for running axm_violation_analyzer standalone."""
    parser = build_parser()
    args = parser.parse_args(argv)

    setup_logging(level=logging.INFO)

    analyzer = AxmViolationAnalyzer(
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
