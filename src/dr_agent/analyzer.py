"""The `ptr_offset_analyzer` adapter.

The tool works in two phases: a wrapped `cargo check` rewrites every raw-pointer
`.offset()` call in place, then the program is run and the shim appends a JSON line
per negative offset.  `notes/ptr_offset_analyzer/instructions.md` records its
behaviour in detail.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import tempfile
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, NamedTuple

from dr_agent import project as project_ops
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
IMPORT_LINE = "use runtime_logger::RawPtrLoggerExt as _;"
"""Prepended by the rewriter to every file it instruments."""

DEFAULT_RUN_ARGV = ("cargo", "run", "--manifest-path", "{manifest}")
DEFAULT_TOOLCHAIN = "nightly"

_OBSTACLES = ("build.rs", "rust-toolchain", "rust-toolchain.toml")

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
        if (
            int(frame["line"]) == line
            and int(frame["column"]) == column
            and frame["file"].endswith(file)
        ):
            return _function_name(frame["symbol"])
    return None


def build_report(
    records: Sequence[Mapping[str, Any]],
    *,
    root: Path | None = None,
    shifted: Sequence[str] = (),
) -> InstrumentationReport:
    """Aggregate raw log records into one occurrence per site.

    The tool logs a line per dynamic hit, in no particular order, so hits are
    counted and sites are sorted positionally.  `shifted` names the files the
    rewriter prepended its import to, whose reported lines are one too high.
    """
    shift = frozenset(normalise_path(name) for name in shifted)

    first: dict[tuple[str, int, int], _Record] = {}
    hits: Counter[tuple[str, int, int]] = Counter()
    for raw in records:
        record = _read(raw, root=root, shift=shift)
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

    The tool rewrites the sources it instruments, so it is never pointed at the
    workspace the agent edits.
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

    def report(self, project: Path) -> InstrumentationReport:
        self._build_tool()
        with self._workdir() as work:
            staged, run = work / "project", work / "run"
            run.mkdir(parents=True)

            project_ops.stage_copy(project, staged)
            _clear_obstacles(staged)

            rewrite = self._instrument(staged, cwd=run)
            shifted = _rewritten_files(staged)
            logger.debug("instrumented %d file(s)", len(shifted))
            exercise = self._exercise(staged, cwd=run)

            log = run / LOG_NAME
            self._keep(rewrite, exercise, shifted=shifted, log=log)

            if not exercise.ok:
                raise InstrumentationError(
                    f"the instrumented program failed (exit {exercise.exit_code}): "
                    f"{exercise.output}"
                )
            if not log.exists():
                logger.info("no negative offsets logged for %s", project)
                return InstrumentationReport()

            report = build_report(
                parse_log(log.read_text()), root=staged, shifted=shifted
            )
            logger.info("%d site(s) reported for %s", len(report.occurrences), project)
            return report

    def _keep(
        self,
        rewrite: CommandResult,
        exercise: CommandResult,
        *,
        shifted: Sequence[str],
        log: Path,
    ) -> None:
        """Copy out what explains this pass; the staged tree does not survive it."""
        if self._artifacts is None:
            return
        into = self._artifacts / f"{self._calls:03d}"
        into.mkdir(parents=True, exist_ok=True)
        (into / "rewrite.out").write_text(rewrite.output, encoding="utf-8")
        (into / "run.out").write_text(exercise.output, encoding="utf-8")
        (into / "rewritten.txt").write_text("\n".join(shifted), encoding="utf-8")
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

    def _instrument(self, staged: Path, *, cwd: Path) -> CommandResult:
        """Rewrite the staged sources in place.

        A non-zero exit is not conclusive: the plugin halts compilation before
        codegen, which cargo reports as a failure whenever something downstream
        needed the output.  The rewrite itself has already happened by then.
        """
        return run_command(
            ["cargo", "check", "--manifest-path", str(staged / "Cargo.toml")],
            cwd=cwd,
            timeout_s=self._timeout_s,
            env=self._env(wrapper=True),
        )

    def _exercise(self, staged: Path, *, cwd: Path) -> CommandResult:
        """Run the instrumented program, which appends the log to `cwd`."""
        argv = [
            str(staged / "Cargo.toml") if part == "{manifest}" else part
            for part in self._run_argv
        ]
        return run_command(argv, cwd=cwd, timeout_s=self._timeout_s, env=self._env())

    def _env(self, *, wrapper: bool = False) -> dict[str, str]:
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
    """One log line, with its location mapped back onto the pristine source."""

    file: str
    line: int
    column: int
    value: int
    function: str | None


def _read(
    raw: Mapping[str, Any], *, root: Path | None, shift: frozenset[str]
) -> _Record | None:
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
        line=reported - 1 if file in shift else reported,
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
    """Remove what would stop the instrumenter from running.

    A `build.rs` is itself compiled through the wrapper, which halts before
    codegen, so the build-script binary is never produced and cargo aborts.  A
    `rust-toolchain` pin displaces the toolchain the instrumenter is linked
    against.
    """
    for name in _OBSTACLES:
        path = staged / name
        if path.exists():
            path.unlink()
            logger.debug("removed %s from the staged copy", name)


def _rewritten_files(staged: Path) -> tuple[str, ...]:
    """Find the instrumented files by the import prepended to each.

    Every line below that import has moved down by one.
    """
    build_output = staged / "target"
    rewritten: list[str] = []
    for path in sorted(staged.rglob("*.rs")):
        if path.is_relative_to(build_output):
            continue
        try:
            with path.open() as handle:
                first = handle.readline()
        except OSError:
            continue
        if first.strip() == IMPORT_LINE:
            rewritten.append(normalise_path(path.relative_to(staged)))
    return tuple(rewritten)
