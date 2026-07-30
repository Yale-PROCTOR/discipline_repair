"""The CLI's contract with its caller: an exit code, and nothing else."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dr_agent import cargo
from dr_agent.artifacts import ARTIFACT_DIR, LOG_NAME
from dr_agent.main import main
from dr_agent.models import BuildResult

CLEAN: dict[str, list[dict[str, object]]] = {"occurrences": []}
ONE_SITE: dict[str, list[dict[str, object]]] = {
    "occurrences": [
        {"file": "src/lib.rs", "span": 81, "value": -558, "function": "dequantize"}
    ]
}


@pytest.fixture
def source(tmp_path: Path) -> Path:
    project = tmp_path / "input"
    (project / "src").mkdir(parents=True)
    (project / "Cargo.toml").write_text("[package]\nname = 'bench'\n")
    (project / "src" / "lib.rs").write_text("// original\n")
    return project


@pytest.fixture
def passing_build(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        cargo, "build", lambda project, **_: BuildResult(ok=True, exit_code=0)
    )


def replay(tmp_path: Path, *payloads: dict[str, list[dict[str, object]]]) -> list[str]:
    paths: list[str] = []
    for index, payload in enumerate(payloads):
        path = tmp_path / f"report-{index}.json"
        path.write_text(json.dumps(payload))
        paths.append(str(path))
    return paths


def argv(source: Path, output: Path, reports: list[str]) -> list[str]:
    return [
        "--rust-project",
        str(source),
        "--output",
        str(output),
        "--agent",
        "fake",
        "--replay",
        *reports,
    ]


def log_of(output: Path) -> Path:
    return output / ARTIFACT_DIR / LOG_NAME


class TestExitCode:
    def test_a_clean_baseline_exits_zero(self, source: Path, tmp_path: Path) -> None:
        output = tmp_path / "out"
        assert main(argv(source, output, replay(tmp_path, CLEAN))) == 0

    @pytest.mark.usefixtures("passing_build")
    def test_an_unresolved_occurrence_exits_one(
        self, source: Path, tmp_path: Path
    ) -> None:
        """The fake agent changes nothing, so the site is still there at the end."""
        output = tmp_path / "out"
        assert main(argv(source, output, replay(tmp_path, ONE_SITE))) == 1

    def test_a_run_that_cannot_start_exits_one(
        self, source: Path, tmp_path: Path
    ) -> None:
        """A non-empty destination is refused, and that is a failure like any other."""
        output = tmp_path / "out"
        output.mkdir()
        (output / "leftover.txt").write_text("from an earlier run\n")
        assert main(argv(source, output, replay(tmp_path, CLEAN))) == 1


class TestSilence:
    def test_a_successful_run_says_nothing(
        self, source: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        main(argv(source, tmp_path / "out", replay(tmp_path, CLEAN)))
        captured = capsys.readouterr()
        assert captured.out == ""
        assert captured.err == ""

    def test_a_failure_says_nothing_either(
        self, source: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """An escaping traceback would print to the stderr the redirect restored."""
        output = tmp_path / "out"
        output.mkdir()
        (output / "leftover.txt").write_text("from an earlier run\n")
        main(argv(source, output, replay(tmp_path, CLEAN)))
        captured = capsys.readouterr()
        assert captured.out == ""
        assert captured.err == ""


class TestEvidence:
    def test_the_outcome_is_recorded_in_the_log(
        self, source: Path, tmp_path: Path
    ) -> None:
        output = tmp_path / "out"
        main(argv(source, output, replay(tmp_path, CLEAN)))
        assert "0 occurrence(s) remain" in log_of(output).read_text()

    def test_a_failure_is_recorded_in_the_log(
        self, source: Path, tmp_path: Path
    ) -> None:
        output = tmp_path / "out"
        output.mkdir()
        (output / "leftover.txt").write_text("from an earlier run\n")
        main(argv(source, output, replay(tmp_path, CLEAN)))
        assert "the run failed" in log_of(output).read_text()

    def test_the_configuration_is_written_beside_the_log(
        self, source: Path, tmp_path: Path
    ) -> None:
        output = tmp_path / "out"
        main(argv(source, output, replay(tmp_path, CLEAN)))
        config = json.loads((output / ARTIFACT_DIR / "config.json").read_text())
        assert config["agent_binary"] == "fake"
