from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from dr_agent.command import CommandResult
from dr_agent.models import TestOutcome, TestResult
from dr_agent.testrunner import (
    NullTestRunner,
    ScriptedTestRunner,
    TestinfraRunner,
    TestRunner,
    default_testinfra_root,
)


def test_testrunner_subclasses() -> None:
    assert issubclass(NullTestRunner, TestRunner)
    assert issubclass(ScriptedTestRunner, TestRunner)
    assert issubclass(TestinfraRunner, TestRunner)
    assert isinstance(NullTestRunner(), TestRunner)
    assert isinstance(
        ScriptedTestRunner([TestResult(outcome=TestOutcome.PASSED)]), TestRunner
    )
    assert isinstance(TestinfraRunner(), TestRunner)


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
        payload = {
            "status": "ok",
            "passed": True,
            "tests_count": 4,
            "successes_count": 4,
            "coverage_percent": 95.0,
        }
        return CommandResult(
            argv=tuple(argv),
            exit_code=0,
            stdout=json.dumps(payload),
            stderr="[INFO] test_infrastructure: running\n",
            timed_out=False,
        )

    monkeypatch.setattr("dr_agent.testrunner.run_command", fake_run_command)

    runner = TestinfraRunner(root=root, timeout_s=120.0, vector_timeout_s=45.0)
    res = runner.run(project)

    assert res.outcome == TestOutcome.PASSED
    assert res.status == "ok"
    assert res.passed is True
    assert res.tests_count == 4
    assert res.successes_count == 4
    assert res.failures_count is None
    assert res.coverage_percent == 95.0
    assert "4/4 tests passed" in (res.detail or "")
    assert "95.0% coverage" in (res.detail or "")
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
        "--json",
        "--vector-timeout",
        "45.0",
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
        payload = {
            "status": "failed",
            "passed": False,
            "tests_count": 3,
            "successes_count": 2,
            "failures_count": 1,
            "execution_error": "",
            "failing_testcases": [
                {"name": "path_3_test", "message": "assertion failed: a == b"}
            ],
        }
        return CommandResult(
            argv=tuple(argv),
            exit_code=1,
            stdout=json.dumps(payload),
            timed_out=False,
        )

    monkeypatch.setattr("dr_agent.testrunner.run_command", fake_run_command)

    runner = TestinfraRunner(root=root)
    res = runner.run(project)

    assert res.outcome == TestOutcome.FAILED
    assert res.status == "failed"
    assert res.passed is False
    assert res.tests_count == 3
    assert res.successes_count == 2
    assert res.failures_count == 1
    assert res.execution_error == ""
    assert len(res.failing_testcases) == 1
    assert res.failing_testcases[0]["name"] == "path_3_test"
    assert "2/3 tests passed" in (res.detail or "")
    assert "path_3_test: assertion failed: a == b" in (res.detail or "")


def test_testinfra_runner_compiler_error(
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
        json_output = (
            '{"status": "build_failed", "passed": false, '
            '"tests_count": 0, "successes_count": 0, '
            '"compiler_errors": ["error[E0308]: mismatched types in lib.rs:10"]}'
        )
        return CommandResult(
            argv=tuple(argv),
            exit_code=1,
            stdout=json_output,
            timed_out=False,
        )

    monkeypatch.setattr("dr_agent.testrunner.run_command", fake_run_command)

    runner = TestinfraRunner(root=root)
    res = runner.run(project)

    assert res.outcome == TestOutcome.FAILED
    assert res.status == "build_failed"
    assert "error[E0308]" in (res.detail or "")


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
            stdout='{"status": "ok", "passed": true}',
            timed_out=False,
        )

    monkeypatch.setattr("dr_agent.testrunner.run_command", fake_run_command)

    runner = TestinfraRunner(
        root=root,
        test_vectors=vectors,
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
        "--json",
        "--vector-timeout",
        "30.0",
        "--test-vectors",
        str(vectors.resolve()),
        "--coverage",
    ]


def test_default_testinfra_root_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PROCTOR_TESTINFRA_ROOT", raising=False)
    root = default_testinfra_root()
    assert isinstance(root, Path)
    assert root.name == "test_infrastructure"
    assert "resources" in root.parts


def test_default_testinfra_root_empty_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROCTOR_TESTINFRA_ROOT", "   ")
    root = default_testinfra_root()
    assert isinstance(root, Path)
    assert root.name == "test_infrastructure"
    assert "resources" in root.parts


def test_default_testinfra_root_from_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    custom_root = tmp_path / "custom_testinfra"
    monkeypatch.setenv("PROCTOR_TESTINFRA_ROOT", str(custom_root))
    root = default_testinfra_root()
    assert root == custom_root


def test_testinfra_runner_uses_env_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    custom_root = tmp_path / "custom_testinfra"
    monkeypatch.setenv("PROCTOR_TESTINFRA_ROOT", str(custom_root))
    runner = TestinfraRunner()
    assert runner.root == custom_root.resolve()


def test_testinfra_runner_explicit_root_overrides_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    custom_env = tmp_path / "env_testinfra"
    explicit_root = tmp_path / "explicit_testinfra"
    monkeypatch.setenv("PROCTOR_TESTINFRA_ROOT", str(custom_env))
    runner = TestinfraRunner(root=explicit_root)
    assert runner.root == explicit_root.resolve()


def test_testinfra_runner_noisy_stderr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "test_infra_root"
    root.mkdir()
    project = tmp_path / "my_project"
    project.mkdir()

    payload = {
        "status": "ok",
        "passed": True,
        "tests_count": 5,
        "successes_count": 5,
        "coverage_percent": 88.0,
    }

    # Stderr has curly braces and logs, but stdout contains clean single-line JSON
    fake_stdout = json.dumps(payload)
    fake_stderr = (
        "warning: unused macro { foo: bar }\n"
        "[INFO] test_infrastructure: config={'debug': True, 'mode': 'fast'}\n"
    )

    def fake_run_command(
        argv: list[str],
        cwd: Path | None = None,
        timeout_s: float = 600.0,
        env: dict[str, str] | None = None,
    ) -> CommandResult:
        del cwd, env, timeout_s
        return CommandResult(
            argv=tuple(argv),
            exit_code=0,
            stdout=fake_stdout,
            stderr=fake_stderr,
            timed_out=False,
        )

    monkeypatch.setattr("dr_agent.testrunner.run_command", fake_run_command)

    runner = TestinfraRunner(root=root)
    res = runner.run(project)

    assert res.outcome == TestOutcome.PASSED
    assert res.passed is True
    assert res.tests_count == 5
    assert res.successes_count == 5
    assert res.coverage_percent == 88.0


def test_testinfra_runner_non_json_fallback(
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
            stdout="fatal error occurred before emitting json",
            stderr="",
            timed_out=False,
        )

    monkeypatch.setattr("dr_agent.testrunner.run_command", fake_run_command)

    runner = TestinfraRunner(root=root)
    res = runner.run(project)

    assert res.outcome == TestOutcome.FAILED
    assert res.passed is None
    assert "fatal error occurred" in (res.detail or "")


def test_parse_evaluation_ok() -> None:
    from dr_agent.testrunner import parse_evaluation

    res = parse_evaluation(
        {
            "status": "ok",
            "passed": True,
            "tests_count": 4,
            "successes_count": 4,
            "failures_count": 0,
            "errors_count": 0,
        }
    )
    assert res.outcome == TestOutcome.PASSED
    assert res.passed is True
    assert res.status == "ok"
    assert res.tests_count == 4
    assert res.successes_count == 4
    assert res.failures_count == 0
    assert res.errors_count == 0


def test_parse_evaluation_failed() -> None:
    from dr_agent.testrunner import parse_evaluation

    res = parse_evaluation(
        {
            "status": "failed",
            "passed": False,
            "tests_count": 3,
            "successes_count": 2,
            "failures_count": 1,
            "failing_testcases": [{"name": "test_1", "message": "assertion error"}],
        }
    )
    assert res.outcome == TestOutcome.FAILED
    assert res.passed is False
    assert res.status == "failed"
    assert res.tests_count == 3
    assert res.successes_count == 2
    assert res.failures_count == 1
    assert len(res.failing_testcases) == 1
    assert res.failing_testcases[0]["name"] == "test_1"


def test_parse_evaluation_build_failed_is_one_error() -> None:
    from dr_agent.testrunner import parse_evaluation

    res = parse_evaluation(
        {
            "status": "build_failed",
            "passed": False,
            "tests_count": 0,
            "successes_count": 0,
            "compiler_errors": ["E0432 unresolved import", "E0425 unknown name"],
            "execution_error": "cargo build failed",
        }
    )
    assert res.outcome == TestOutcome.FAILED
    assert res.status == "build_failed"
    assert res.passed is False
    assert res.errors_count == 1
    assert res.failing_testcases == (
        {
            "name": "build",
            "message": "E0432 unresolved import\nE0425 unknown name",
            "failure": "E0432 unresolved import\nE0425 unknown name",
        },
    )


def test_parse_evaluation_harness_error_is_one_error() -> None:
    from dr_agent.testrunner import parse_evaluation

    res = parse_evaluation(
        {
            "status": "harness_error",
            "passed": False,
            "tests_count": 0,
            "successes_count": 0,
            "execution_error": "test_vectors/ is missing",
        }
    )
    assert res.outcome == TestOutcome.FAILED
    assert res.status == "harness_error"
    assert res.passed is False
    assert res.errors_count == 1
    assert res.failing_testcases == (
        {
            "name": "harness",
            "message": "test_vectors/ is missing",
            "failure": "test_vectors/ is missing",
        },
    )


def test_parse_evaluation_no_tests_is_an_error() -> None:
    from dr_agent.testrunner import parse_evaluation

    res = parse_evaluation(
        {
            "status": "no_tests",
            "passed": False,
            "tests_count": 0,
            "successes_count": 0,
        }
    )
    assert res.outcome == TestOutcome.FAILED
    assert res.status == "no_tests"
    assert res.passed is False
    assert res.errors_count == 1
    assert res.blocks_acceptance is True
    assert res.failing_testcases == (
        {
            "name": "no_tests",
            "message": "the project has no test vectors",
            "failure": "the project has no test vectors",
        },
    )


def test_parse_evaluation_missing_status() -> None:
    from dr_agent.testrunner import parse_evaluation

    res = parse_evaluation({"passed": True, "tests_count": 5})
    assert res.outcome == TestOutcome.FAILED
    assert "testinfra result has no 'status'" in res.detail


def test_parse_evaluation_unknown_status() -> None:
    from dr_agent.testrunner import parse_evaluation

    with pytest.raises(ValueError, match="unknown testinfra status: 'invalid'"):
        parse_evaluation({"status": "invalid"})


def test_parse_evaluation_preserves_warnings() -> None:
    from dr_agent.testrunner import parse_evaluation

    res = parse_evaluation(
        {
            "status": "ok",
            "passed": True,
            "warnings": ["test_vector_quality_gate: 1 vector is weak"],
        }
    )
    assert res.warnings == ("test_vector_quality_gate: 1 vector is weak",)


class TestTestinfraOracle:
    def test_protects_the_runner_and_each_existing_vector(self, tmp_path: Path) -> None:
        (tmp_path / "test_vectors" / "nested").mkdir(parents=True)
        (tmp_path / "test_vectors" / "1.json").write_text("{}")
        (tmp_path / "test_vectors" / "nested" / "2.json").write_text("{}")

        protected = TestinfraRunner().protected_paths(tmp_path)

        assert "runner/" in protected
        assert ".scripts/run_tests.sh" in protected
        assert "testinfra.toml" in protected
        assert "test_vectors/1.json" in protected
        assert "test_vectors/nested/2.json" in protected
        assert "test_vectors/" not in protected

    def test_new_vectors_go_in_the_vector_directory(self) -> None:
        assert TestinfraRunner.vector_dirs == ("test_vectors/",)

    def test_prepare_runs_the_suite_once(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        runs: list[Path] = []
        passed = TestResult(outcome=TestOutcome.PASSED)

        def run(_self: TestinfraRunner, project: Path) -> TestResult:
            runs.append(project)
            return passed

        monkeypatch.setattr(TestinfraRunner, "run", run)
        assert TestinfraRunner().prepare(tmp_path) is passed
        assert runs == [tmp_path]

    def test_other_oracles_prepare_nothing(self, tmp_path: Path) -> None:
        assert NullTestRunner().prepare(tmp_path) is None
        assert NullTestRunner().protected_paths(tmp_path) == ()
