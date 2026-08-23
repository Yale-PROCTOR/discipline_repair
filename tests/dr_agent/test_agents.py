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
    summarise_events,
)
from dr_agent.command import CommandResult


@pytest.fixture
def argv(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Collects the argv of each invocation instead of running anything."""
    seen: list[list[str]] = []

    def fake_run(argv, **_):  # noqa: ANN001, ANN003 - test double
        seen.append(list(argv))
        return CommandResult(argv=tuple(argv), exit_code=0)

    monkeypatch.setattr(agents, "run_command", fake_run)
    return seen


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


class TestSummariseEvents:
    """Shapes taken from a real opencode run, diagnostics included."""

    EVENTS = "\n".join(
        [
            '{"type":"step_start","part":{"type":"step-start"}}',
            '{"type":"tool_use","part":{"type":"tool","tool":"read"}}',
            '{"type":"tool_use","part":{"type":"tool","tool":"edit"}}',
            '{"type":"tool_use","part":{"type":"tool","tool":"read"}}',
            '{"type":"step_finish","part":{"type":"step-finish"}}',
        ]
    )

    def test_tool_calls_are_counted_and_named_once(self) -> None:
        assert summarise_events(self.EVENTS) == "3 tool call(s): read, edit"

    def test_a_diagnostic_beside_the_stream_is_surfaced(self) -> None:
        """This line is how a refused edit announced itself, and it is not JSON."""
        noisy = (
            f"{self.EVENTS}\n\x1b[93m\x1b[1m! \x1b[0mpermission requested: "
            "external_directory (/tmp/w/src/*); auto-rejecting"
        )
        summary = summarise_events(noisy)
        assert "auto-rejecting" in summary
        assert "\x1b" not in summary

    def test_output_without_events_is_left_alone(self) -> None:
        """Not every binary emits a stream; its output belongs in the artifact."""
        assert summarise_events("I had a look and everything seems fine.\n") == ""

    def test_a_truncated_stream_still_summarises(self) -> None:
        assert summarise_events(f'{self.EVENTS}\n{{"type":"tool_use","par') != ""


class TestFactories:
    def test_claude_code_and_opencode_differ(self) -> None:
        assert claude_code().name == "claude-code"
        assert opencode().name == "opencode"

    def test_opencode_is_not_given_blanket_approval(
        self, argv: list[list[str]], tmp_path: Path
    ) -> None:
        """`--auto` approves edits outside the workspace, which one agent then made."""
        opencode().run("hi", tmp_path, 1.0)
        assert "--auto" not in argv[0]

    def test_opencode_reports_as_json(
        self, argv: list[list[str]], tmp_path: Path
    ) -> None:
        opencode().run("hi", tmp_path, 1.0)
        assert "--format" in argv[0]
        assert argv[0][argv[0].index("--format") + 1] == "json"

    def test_opencode_is_told_which_directory_is_its_project(
        self, argv: list[list[str]], tmp_path: Path
    ) -> None:
        """It does not take the project from the process cwd.

        Without `--dir` it reported the workspace as an external directory and
        auto-rejected its own edits.
        """
        opencode().run("hi", tmp_path, 1.0)
        assert argv[0][argv[0].index("--dir") + 1] == str(tmp_path)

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


class TestRenderAndExtractTrajectory:
    def test_render_and_extract_from_jsonl(self) -> None:
        sample_jsonl = (
            '{"type": "step_start", "part": {"type": "step-start"}}\n'
            '{"type": "text", "part": {"type": "text", '
            '"text": "I will run .scripts/check_offsets.sh."}}\n'
            '{"type": "tool_use", "part": {"type": "tool", "tool": "bash", '
            '"state": {"status": "completed", "input": {"command": "cargo check"}, '
            '"output": "Finished dev profile"}}}\n'
            '{"type": "step_finish", "part": {"type": "step-finish", '
            '"tokens": {"total": 500, "input": 450, "output": 50}, "cost": 0.005}}\n'
        )

        rendered, metrics = agents.render_and_extract_trajectory(sample_jsonl)
        assert "[Tool Call: bash]" in rendered
        assert "command: cargo check" in rendered
        assert "Finished dev profile" in rendered
        assert "[Assistant]:" in rendered
        assert "I will run .scripts/check_offsets.sh." in rendered
        assert "Agent Trajectory Summary:" in rendered

        assert metrics.total_tokens == 500
        assert metrics.input_tokens == 450
        assert metrics.output_tokens == 50
        assert metrics.cost_usd == 0.005
        assert metrics.tool_calls_count == 1
        assert metrics.tool_calls_breakdown == {"bash": 1}

    def test_render_plain_text_fallback(self) -> None:
        text = "I modified the code directly without structured tools."
        rendered, metrics = agents.render_and_extract_trajectory(text)
        assert rendered == text
        assert metrics.total_tokens == 0
        assert metrics.tool_calls_count == 0
