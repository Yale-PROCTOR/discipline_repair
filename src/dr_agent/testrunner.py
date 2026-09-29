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

    @abc.abstractmethod
    def run(self, project: Path) -> TestResult:
        """Execute the test suite against a built `project`."""


def default_testinfra_root() -> Path:
    """The test_infrastructure checkout location.

    Checks the ``PROCTOR_TESTINFRA_ROOT`` environment variable first,
    falling back to the vendored copy under ``src/resources/test_infrastructure``.
    """
    env_root = os.environ.get("PROCTOR_TESTINFRA_ROOT")
    if env_root and env_root.strip():
        return Path(env_root.strip())
    return Path(__file__).resolve().parent.parent / "resources" / "test_infrastructure"


def _extract_json_payload(text: str) -> dict[str, Any] | None:
    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
        try:
            return json.loads(text[first_brace : last_brace + 1])
        except json.JSONDecodeError:
            return None
    return None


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

    def __init__(
        self,
        *,
        root: Path | None = None,
        test_package: Path | None = None,
        timeout_s: float = 600.0,
        coverage: bool = False,
    ) -> None:
        self._root = (root or default_testinfra_root()).resolve()
        self._test_package = test_package.resolve() if test_package else None
        self._timeout_s = timeout_s
        self._coverage = coverage

    @property
    def root(self) -> Path:
        return self._root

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
        ]
        if self._test_package is not None:
            cmd.extend(["--vectors", str(self._test_package)])
        if self._coverage:
            cmd.append("--coverage")

        result = run_command(cmd, timeout_s=self._timeout_s)

        if result.timed_out:
            return TestResult(
                outcome=TestOutcome.FAILED,
                detail=f"tests timed out after {self._timeout_s:.1f}s\n{result.output}",
            )

        payload = _extract_json_payload(result.output)
        if payload is not None:
            passed = bool(payload.get("passed", False))
            detail_lines: list[str] = []

            if "successes_count" in payload and "tests_count" in payload:
                passed_n = payload["successes_count"]
                total_n = payload["tests_count"]
                detail_lines.append(f"{passed_n}/{total_n} tests passed")
            if payload.get("coverage_percent") is not None:
                detail_lines.append(f"{payload['coverage_percent']:.1f}% coverage")
            if payload.get("compiler_errors"):
                detail_lines.extend(payload["compiler_errors"])
            if payload.get("failing_testcases"):
                for tc in payload["failing_testcases"]:
                    msg = tc.get("message") or "failed"
                    detail_lines.append(f"{tc.get('name', 'test')}: {msg}")

            summary = str(payload.get("summary") or "")
            detail = (
                "\n".join(detail_lines)
                if detail_lines
                else (summary or result.output.strip())
            )
            raw_comp_errors = payload.get("compiler_errors") or ()
            raw_fail_cases = payload.get("failing_testcases") or ()
            return TestResult(
                outcome=TestOutcome.PASSED if passed else TestOutcome.FAILED,
                detail=detail,
                passed=passed,
                tests_count=payload.get("tests_count"),
                successes_count=payload.get("successes_count"),
                failures_count=payload.get("failures_count"),
                errors_count=payload.get("errors_count"),
                skipped_count=payload.get("skipped_count"),
                summary=summary,
                compiler_errors=tuple(str(e) for e in raw_comp_errors),
                execution_error=str(payload.get("execution_error") or ""),
                failing_testcases=tuple(
                    dict(tc) for tc in raw_fail_cases if isinstance(tc, dict)
                ),
                coverage_percent=payload.get("coverage_percent"),
                coverage_summary=payload.get("coverage_summary"),
            )

        if result.ok:
            return TestResult(outcome=TestOutcome.PASSED, detail=result.output.strip())
        return TestResult(outcome=TestOutcome.FAILED, detail=result.output.strip())
