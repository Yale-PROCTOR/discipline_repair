"""Test oracles."""

from __future__ import annotations

from pathlib import Path

from dr_agent.command import run_command
from dr_agent.models import TestOutcome, TestResult


def default_testinfra_root() -> Path:
    """The test_infrastructure checkout vendored alongside the package."""
    return Path(__file__).resolve().parent.parent / "resources" / "test_infrastructure"


class NullTestRunner:
    """Stands in until a real oracle exists.  Never reports success."""

    __test__ = False  # not a pytest class, despite the name

    name = "null"

    def run(self, project: Path) -> TestResult:
        del project
        return TestResult(
            outcome=TestOutcome.UNVERIFIED,
            detail="no test oracle configured",
        )


class ScriptedTestRunner:
    """Returns predetermined results, for testing the loop."""

    __test__ = False  # not a pytest class, despite the name

    name = "scripted"

    def __init__(self, results: list[TestResult]) -> None:
        if not results:
            raise ValueError("ScriptedTestRunner needs at least one result")
        self._results = list(results)
        self._calls = 0

    @property
    def calls(self) -> int:
        return self._calls

    def run(self, project: Path) -> TestResult:
        del project
        index = min(self._calls, len(self._results) - 1)
        self._calls += 1
        return self._results[index]


class TestinfraRunner:
    """Runs tests via the `testinfra` CLI in its own uv environment."""

    __test__ = False  # not a pytest class, despite the name

    name = "testinfra"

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
        if result.ok:
            return TestResult(outcome=TestOutcome.PASSED, detail=result.output)
        return TestResult(outcome=TestOutcome.FAILED, detail=result.output)
