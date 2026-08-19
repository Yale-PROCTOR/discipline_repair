from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from dr_agent.command import CommandResult
from dr_agent.models import TestOutcome, TestResult
from dr_agent.testrunner import (
    NullTestRunner,
    ScriptedTestRunner,
    TestinfraRunner,
    default_testinfra_root,
)


def test_null_test_runner() -> None:
    runner = NullTestRunner()
    assert runner.name == "null"
    res = runner.run(Path("/tmp/proj"))
    assert res.outcome == TestOutcome.UNVERIFIED
    assert "no test oracle configured" in (res.detail or "")


def test_scripted_test_runner() -> None:
    results = [
        TestResult(outcome=TestOutcome.FAILED, detail="fail 1"),
        TestResult(outcome=TestOutcome.PASSED, detail="pass 2"),
    ]
    runner = ScriptedTestRunner(results)
    assert runner.name == "scripted"
    assert runner.calls == 0

    res1 = runner.run(Path("/tmp/proj"))
    assert res1.outcome == TestOutcome.FAILED
    assert runner.calls == 1

    res2 = runner.run(Path("/tmp/proj"))
    assert res2.outcome == TestOutcome.PASSED
    assert runner.calls == 2

    # Subsequent calls repeat the final result
    res3 = runner.run(Path("/tmp/proj"))
    assert res3.outcome == TestOutcome.PASSED
    assert runner.calls == 3


def test_scripted_test_runner_empty() -> None:
    with pytest.raises(ValueError, match="needs at least one result"):
        ScriptedTestRunner([])


def test_testinfra_runner_missing_root(tmp_path: Path) -> None:
    nonexistent = tmp_path / "does_not_exist"
    runner = TestinfraRunner(root=nonexistent)
    assert runner.name == "testinfra"
    assert runner.root == nonexistent.resolve()

    res = runner.run(tmp_path / "proj")
    assert res.outcome == TestOutcome.UNVERIFIED
    assert "not found" in (res.detail or "")


def test_testinfra_runner_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "test_infra_root"
    root.mkdir()
    project = tmp_path / "my_project"
    project.mkdir()

    calls: list[dict[str, Any]] = []

    def fake_run_command(
        argv: list[str],
        cwd: Path | None = None,
        timeout_s: float = 600.0,
        env: dict[str, str] | None = None,
    ) -> CommandResult:
        del cwd, env
        calls.append({"argv": argv, "timeout_s": timeout_s})
        return CommandResult(
            argv=tuple(argv),
            exit_code=0,
            stdout="3 tests passed",
            timed_out=False,
        )

    monkeypatch.setattr("dr_agent.testrunner.run_command", fake_run_command)

    runner = TestinfraRunner(root=root, timeout_s=120.0)
    res = runner.run(project)

    assert res.outcome == TestOutcome.PASSED
    assert res.detail == "3 tests passed"
    assert len(calls) == 1
    assert calls[0]["timeout_s"] == 120.0
    assert calls[0]["argv"] == [
        "uv",
        "run",
        "--directory",
        str(root.resolve()),
        "testinfra",
        "run",
        "--project-dir",
        str(project.resolve()),
    ]


def test_testinfra_runner_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "test_infra_root"
    root.mkdir()
    project = tmp_path / "my_project"
    project.mkdir()

    def fake_run_command(
        argv: list[str],
        cwd: Path | None = None,
        timeout_s: float = 600.0,
        env: dict[str, str] | None = None,
    ) -> CommandResult:
        del cwd, env, timeout_s
        return CommandResult(
            argv=tuple(argv),
            exit_code=1,
            stdout="1 test failed",
            timed_out=False,
        )

    monkeypatch.setattr("dr_agent.testrunner.run_command", fake_run_command)

    runner = TestinfraRunner(root=root)
    res = runner.run(project)

    assert res.outcome == TestOutcome.FAILED
    assert res.detail == "1 test failed"


def test_testinfra_runner_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "test_infra_root"
    root.mkdir()
    project = tmp_path / "my_project"
    project.mkdir()

    def fake_run_command(
        argv: list[str],
        cwd: Path | None = None,
        timeout_s: float = 600.0,
        env: dict[str, str] | None = None,
    ) -> CommandResult:
        del cwd, env, timeout_s
        return CommandResult(
            argv=tuple(argv),
            exit_code=-1,
            stdout="timed out",
            timed_out=True,
        )

    monkeypatch.setattr("dr_agent.testrunner.run_command", fake_run_command)

    runner = TestinfraRunner(root=root, timeout_s=30.0)
    res = runner.run(project)

    assert res.outcome == TestOutcome.FAILED
    assert "timed out after 30.0s" in (res.detail or "")


def test_testinfra_runner_with_vectors_and_coverage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "test_infra_root"
    root.mkdir()
    project = tmp_path / "my_project"
    project.mkdir()
    vectors = tmp_path / "custom_vectors"
    vectors.mkdir()

    calls: list[dict[str, Any]] = []

    def fake_run_command(
        argv: list[str],
        cwd: Path | None = None,
        timeout_s: float = 600.0,
        env: dict[str, str] | None = None,
    ) -> CommandResult:
        del cwd, env, timeout_s
        calls.append({"argv": argv})
        return CommandResult(
            argv=tuple(argv),
            exit_code=0,
            stdout="ok",
            timed_out=False,
        )

    monkeypatch.setattr("dr_agent.testrunner.run_command", fake_run_command)

    runner = TestinfraRunner(
        root=root,
        test_package=vectors,
        coverage=True,
    )
    res = runner.run(project)

    assert res.outcome == TestOutcome.PASSED
    assert len(calls) == 1
    assert calls[0]["argv"] == [
        "uv",
        "run",
        "--directory",
        str(root.resolve()),
        "testinfra",
        "run",
        "--project-dir",
        str(project.resolve()),
        "--vectors",
        str(vectors.resolve()),
        "--coverage",
    ]


def test_default_testinfra_root() -> None:
    root = default_testinfra_root()
    assert isinstance(root, Path)
    assert root.name == "test_infrastructure"
