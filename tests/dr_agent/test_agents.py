from __future__ import annotations

from pathlib import Path

import pytest

from dr_agent import agents
from dr_agent.agents import (
    PROMPT_PLACEHOLDER,
    CliAgentBinary,
    FakeAgentBinary,
    claude_code,
    opencode,
)
from dr_agent.command import CommandResult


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

        monkeypatch.setattr(agents, "run_command", fake_run)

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
            agents,
            "run_command",
            lambda argv, **_: CommandResult(
                argv=tuple(argv), exit_code=1, stderr="nope"
            ),
        )
        run = CliAgentBinary("demo", [PROMPT_PLACEHOLDER]).run("x", tmp_path, 1.0)
        assert not run.ok
        assert "nope" in run.output


class TestFactories:
    def test_claude_code_and_opencode_differ(self) -> None:
        assert claude_code().name == "claude-code"
        assert opencode().name == "opencode"

    def test_model_override_is_passed_through(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        seen: list[tuple[str, ...]] = []
        monkeypatch.setattr(
            agents,
            "run_command",
            lambda argv, **_: (
                seen.append(tuple(argv)) or CommandResult(argv=tuple(argv), exit_code=0)
            ),
        )
        claude_code(model="claude-opus-4-8").run("hi", tmp_path, 1.0)
        assert "--model" in seen[0]
        assert "claude-opus-4-8" in seen[0]


class TestRegistry:
    def test_known_binaries_are_listed(self) -> None:
        assert set(agents.available()) == {"claude-code", "opencode", "fake"}

    def test_lookup_returns_a_usable_binary(self) -> None:
        assert agents.get_agent("fake").name == "fake"

    def test_unknown_name_names_the_alternatives(self) -> None:
        with pytest.raises(ValueError, match="opencode"):
            agents.get_agent("nope")


class TestFakeAgentBinary:
    def test_records_prompts_and_applies_its_effect(self, tmp_path: Path) -> None:
        marker = tmp_path / "touched"
        agent = FakeAgentBinary(lambda workspace: (workspace / "touched").touch())
        run = agent.run("do it", tmp_path, 1.0)
        assert agent.prompts == ["do it"]
        assert marker.exists()
        assert run.ok

    def test_default_effect_changes_nothing(self, tmp_path: Path) -> None:
        """A no-op agent should look exactly like a repair that achieved nothing."""
        FakeAgentBinary().run("do it", tmp_path, 1.0)
        assert list(tmp_path.iterdir()) == []
