from __future__ import annotations

import sys
from pathlib import Path
from typing import override

import pytest

from dr_agent.agents.base import (
    PROMPT_PLACEHOLDER,
    AgentBinary,
    BaseAgentBinary,
    CliAgentBinary,
)
from dr_agent.command import CommandResult
from dr_agent.models import AgentMetrics


def test_agent_binary_subclasses() -> None:
    assert issubclass(BaseAgentBinary, AgentBinary)
    assert issubclass(CliAgentBinary, AgentBinary)


def test_base_agent_run_lifecycle(tmp_path: Path) -> None:
    class DummyAgent(BaseAgentBinary):
        name: str = "dummy"

        @override
        def build_command(self, workspace_dir: Path, prompt_file: Path) -> list[str]:
            del workspace_dir
            code = (
                "import sys, pathlib; "
                "p = pathlib.Path(sys.argv[1]); "
                "print('Read:', p.read_text());"
            )
            return [sys.executable, "-c", code, str(prompt_file)]

        @override
        def parse_trajectory(self, stdout: str) -> tuple[str, AgentMetrics]:
            return stdout, AgentMetrics()

        @override
        def summarise_events(self, stdout: str) -> str:
            del stdout
            return ""

    agent = DummyAgent()
    run = agent.run("TestPromptLifecycle", tmp_path, timeout_s=5.0)
    assert run.ok
    assert run.exit_code == 0
    assert "Read: TestPromptLifecycle" in run.stdout
    # Verify .prompts/prompt.md was unlinked after run
    assert not (tmp_path / ".prompts/prompt.md").exists()

    transcript = tmp_path.parent / f"{tmp_path.name}-agent.jsonl"
    streamed = agent.run(
        "TestPromptLifecycle", tmp_path, timeout_s=5.0, transcript=transcript
    )
    assert "Read: TestPromptLifecycle" in transcript.read_text()
    assert streamed.stdout == transcript.read_text()


class TestCliAgentBinary:
    def test_template_must_declare_where_the_prompt_goes(self) -> None:
        with pytest.raises(ValueError, match="must contain"):
            CliAgentBinary("broken", ["some-agent", "--run"])

    def test_prompt_is_substituted_as_a_whole_argument(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Braces in a prompt must survive: Rust bodies are full of them."""
        seen: list[tuple[str, ...]] = []

        def fake_run(argv, **_):  # noqa: ANN001, ANN003 - test double
            seen.append(tuple(argv))
            return CommandResult(argv=tuple(argv), exit_code=0, stdout="done")

        monkeypatch.setattr("dr_agent.command.run_command", fake_run)

        binary = CliAgentBinary("demo", ["demo", "--go", PROMPT_PLACEHOLDER])
        prompt = "fn f() { let x = a[{0}]; }"
        run = binary.run(prompt, tmp_path, timeout_s=1.0)

        assert seen == [("demo", "--go", prompt)]
        assert run.ok
        assert run.binary == "demo"

    def test_non_zero_exit_is_reported_not_raised(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(
            "dr_agent.command.run_command",
            lambda argv, **_: CommandResult(
                argv=tuple(argv), exit_code=1, stderr="nope"
            ),
        )
        run = CliAgentBinary("demo", [PROMPT_PLACEHOLDER]).run("x", tmp_path, 1.0)
        assert not run.ok
        assert "nope" in run.output
