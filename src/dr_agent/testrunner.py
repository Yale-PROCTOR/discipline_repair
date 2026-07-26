"""Test oracles."""

from __future__ import annotations

from pathlib import Path

from dr_agent.models import TestOutcome, TestResult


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
