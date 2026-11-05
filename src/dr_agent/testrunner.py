"""Test oracles."""

from __future__ import annotations

import abc
import json
import os
from pathlib import Path
from typing import Any, override

from dr_agent.command import run_command
from dr_agent.models import TestOutcome, TestResult


class TestRunner(abc.ABC):
    """The base class for test oracles."""

    __test__ = False

    name: str

    vector_dirs: tuple[str, ...] = ()
    """Where the oracle reads its test vectors, relative to the project, with a
    trailing `/`.  A vector added there is kept; one already there is protected."""

    @abc.abstractmethod
    def run(self, project: Path) -> TestResult:
        """Execute the test suite against a built `project`."""

    def prepare(self, project: Path) -> TestResult | None:
        """Run the suite once before any repair, so a suite that already fails
        is warned about early.

        Called once per tool, before its first attempt.  The result is never a
        verdict: the run goes on whatever it says.  `None` when the oracle has no
        early run.
        """
        del project
        return None

    def protected_paths(self, project: Path) -> tuple[str, ...]:
        """The oracle's own files in `project`, which the agent may not change.

        Relative to the project; a trailing `/` covers a whole directory.
        """
        del project
        return ()


def default_testinfra_root() -> Path:
    """The test_infrastructure checkout location.

    Checks the ``PROCTOR_TESTINFRA_ROOT`` environment variable first,
    falling back to the vendored copy under ``src/resources/test_infrastructure``.
    """
    env_root = os.environ.get("PROCTOR_TESTINFRA_ROOT")
    if env_root and env_root.strip():
        return Path(env_root.strip())
    return Path(__file__).resolve().parent.parent / "resources" / "test_infrastructure"


def _find_json(stdout: str) -> dict[str, Any] | None:
    """The evaluation, printed as JSON in stdout."""
    candidates = [stdout.strip()]
    candidates.extend(
        line for line in reversed(stdout.splitlines()) if line.lstrip().startswith("{")
    )

    for text in candidates:
        try:
            payload = json.loads(text)
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError):
            continue
        if isinstance(payload, dict):
            return payload

    return None


def parse_evaluation(payload: dict[str, Any]) -> TestResult:
    """Map an evaluation payload from testinfra onto a `TestResult`.

    The `status` indicates what the counts mean. Raises ValueError on an unknown status.
    """
    if "status" not in payload:
        return TestResult(
            outcome=TestOutcome.FAILED,
            detail="testinfra result has no 'status': is test_infrastructure too old?",
        )

    status = payload.get("status")
    warnings = tuple(str(w) for w in payload.get("warnings") or ())
    execution_error = str(payload.get("execution_error") or "")
    tests_count = payload.get("tests_count")
    successes_count = payload.get("successes_count")
    failures_count = payload.get("failures_count")
    errors_count = payload.get("errors_count")
    skipped_count = payload.get("skipped_count")
    coverage_percent = payload.get("coverage_percent")
    coverage_summary = payload.get("coverage_summary")

    detail_lines: list[str] = []

    if status in ("ok", "failed"):
        passed = status == "ok"
        outcome = TestOutcome.PASSED if passed else TestOutcome.FAILED
        raw_fail_cases = payload.get("failing_testcases") or ()
        failing_testcases = tuple(
            dict(tc) for tc in raw_fail_cases if isinstance(tc, dict)
        )
        raw_comp_errors = payload.get("compiler_errors") or ()
        compiler_errors = tuple(str(e) for e in raw_comp_errors)

        if successes_count is not None and tests_count is not None:
            detail_lines.append(f"{successes_count}/{tests_count} tests passed")
        if coverage_percent is not None:
            detail_lines.append(f"{coverage_percent:.1f}% coverage")
        if compiler_errors:
            detail_lines.extend(compiler_errors)
        if execution_error:
            detail_lines.append(execution_error)
        for tc in failing_testcases:
            msg = tc.get("message") or tc.get("failure") or "failed"
            name = tc.get("name", "test")
            detail_lines.append(f"{name}: {msg}")

        detail = (
            "\n".join(detail_lines)
            if detail_lines
            else ("all tests passed" if passed else "tests failed")
        )
        return TestResult(
            outcome=outcome,
            detail=detail,
            status=status,
            passed=passed,
            tests_count=tests_count,
            successes_count=successes_count,
            failures_count=failures_count,
            errors_count=errors_count,
            skipped_count=skipped_count,
            compiler_errors=compiler_errors,
            execution_error=execution_error,
            failing_testcases=failing_testcases,
            coverage_percent=coverage_percent,
            coverage_summary=coverage_summary,
            warnings=warnings,
        )

    if status == "build_failed":
        compiler_errors = tuple(str(e) for e in payload.get("compiler_errors") or ())
        failure_msg = "\n".join(compiler_errors) or execution_error
        entry = {"name": "build", "message": failure_msg, "failure": failure_msg}
        failing_testcases = (entry,)
        if compiler_errors:
            detail_lines.extend(compiler_errors)
        if execution_error:
            detail_lines.append(execution_error)
        detail = "\n".join(detail_lines) if detail_lines else "cargo build failed"
        return TestResult(
            outcome=TestOutcome.FAILED,
            detail=detail,
            status=status,
            passed=False,
            tests_count=tests_count or 0,
            successes_count=0,
            failures_count=0,
            errors_count=1,
            skipped_count=skipped_count or 0,
            compiler_errors=compiler_errors,
            execution_error=execution_error,
            failing_testcases=failing_testcases,
            coverage_percent=coverage_percent,
            coverage_summary=coverage_summary,
            warnings=warnings,
        )

    if status == "harness_error":
        entry = {
            "name": "harness",
            "message": execution_error,
            "failure": execution_error,
        }
        failing_testcases = (entry,)
        detail = execution_error or "harness error"
        return TestResult(
            outcome=TestOutcome.FAILED,
            detail=detail,
            status=status,
            passed=False,
            tests_count=tests_count or 0,
            successes_count=0,
            failures_count=0,
            errors_count=1,
            skipped_count=skipped_count or 0,
            compiler_errors=(),
            execution_error=execution_error,
            failing_testcases=failing_testcases,
            coverage_percent=coverage_percent,
            coverage_summary=coverage_summary,
            warnings=warnings,
        )

    if status == "no_tests":
        failure_msg = execution_error or "the project has no test vectors"
        entry = {"name": "no_tests", "message": failure_msg, "failure": failure_msg}
        failing_testcases = (entry,)
        detail = failure_msg
        return TestResult(
            outcome=TestOutcome.FAILED,
            detail=detail,
            status=status,
            passed=False,
            tests_count=tests_count or 0,
            successes_count=0,
            failures_count=0,
            errors_count=1,
            skipped_count=skipped_count or 0,
            compiler_errors=(),
            execution_error=execution_error,
            failing_testcases=failing_testcases,
            coverage_percent=coverage_percent,
            coverage_summary=coverage_summary,
            warnings=warnings,
        )

    raise ValueError(f"unknown testinfra status: {status!r}")


class NullTestRunner(TestRunner):
    """Stands in until a real oracle exists.  Never reports success."""

    __test__ = False

    name: str = "null"

    @override
    def run(self, project: Path) -> TestResult:
        del project
        return TestResult(
            outcome=TestOutcome.UNVERIFIED,
            detail="no test oracle configured",
        )


class ScriptedTestRunner(TestRunner):
    """Returns predetermined results, for testing the loop."""

    __test__ = False

    name: str = "scripted"

    def __init__(self, results: list[TestResult]) -> None:
        if not results:
            raise ValueError("ScriptedTestRunner needs at least one result")
        self._results = list(results)
        self._calls = 0

    @property
    def calls(self) -> int:
        return self._calls

    @override
    def run(self, project: Path) -> TestResult:
        del project
        index = min(self._calls, len(self._results) - 1)
        self._calls += 1
        return self._results[index]


class TestinfraRunner(TestRunner):
    """Runs tests via the `testinfra` CLI in its own uv environment."""

    __test__ = False

    name: str = "testinfra"
    vector_dirs = ("test_vectors/",)

    def __init__(
        self,
        *,
        root: Path | None = None,
        test_vectors: Path | None = None,
        timeout_s: float = 600.0,
        vector_timeout_s: float = 30.0,
        coverage: bool = False,
    ) -> None:
        self._root = (root or default_testinfra_root()).resolve()
        self._test_vectors = test_vectors.resolve() if test_vectors else None
        self._timeout_s = timeout_s
        self._vector_timeout_s = vector_timeout_s
        self._coverage = coverage

    @property
    def root(self) -> Path:
        return self._root

    @override
    def prepare(self, project: Path) -> TestResult | None:
        return self.run(project)

    @override
    def protected_paths(self, project: Path) -> tuple[str, ...]:
        vectors = sorted(
            path.relative_to(project).as_posix()
            for directory in self.vector_dirs
            if (project / directory).is_dir()
            for path in (project / directory).rglob("*")
            if path.is_file()
        )
        return (
            "runner/",
            ".scripts/run_tests.sh",
            "testinfra.toml",
            "proctor.toml",
            *vectors,
        )

    @override
    def run(self, project: Path) -> TestResult:
        if not self._root.exists():
            return TestResult(
                outcome=TestOutcome.UNVERIFIED,
                detail=f"test_infrastructure root not found at {self._root}",
            )

        cmd = [
            "uv",
            "run",
            "--directory",
            str(self._root),
            "testinfra",
            "run",
            "--project-dir",
            str(project.resolve()),
            "--json",
            "--vector-timeout",
            str(self._vector_timeout_s),
        ]
        if self._test_vectors is not None:
            cmd.extend(["--test-vectors", str(self._test_vectors)])
        if self._coverage:
            cmd.append("--coverage")

        result = run_command(cmd, timeout_s=self._timeout_s)

        if result.timed_out:
            return TestResult(
                outcome=TestOutcome.FAILED,
                detail=f"tests timed out after {self._timeout_s:.1f}s\n{result.output}",
            )

        payload = _find_json(result.stdout)
        if payload is not None:
            return parse_evaluation(payload)

        if result.ok:
            return TestResult(outcome=TestOutcome.PASSED, detail=result.output.strip())
        return TestResult(outcome=TestOutcome.FAILED, detail=result.output.strip())

        if result.ok:
            return TestResult(outcome=TestOutcome.PASSED, detail=result.output.strip())
        return TestResult(outcome=TestOutcome.FAILED, detail=result.output.strip())
