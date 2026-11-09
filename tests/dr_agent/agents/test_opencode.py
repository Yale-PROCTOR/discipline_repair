from __future__ import annotations

import json
from pathlib import Path

import pytest

from dr_agent.agents.opencode import OpenCodeAgent
from dr_agent.command import CommandResult


@pytest.fixture
def argv(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    seen: list[list[str]] = []

    def fake_run(argv, **_):  # noqa: ANN001, ANN003 - test double
        seen.append(list(argv))
        return CommandResult(argv=tuple(argv), exit_code=0)

    monkeypatch.setattr("dr_agent.command.run_command", fake_run)
    return seen


def test_opencode_agent_build_command(tmp_path: Path) -> None:
    agent = OpenCodeAgent(
        binary="opencode",
        model="model",
    )
    prompt_file = tmp_path / ".prompts/prompt.md"
    cmd = agent.build_command(tmp_path, prompt_file)
    assert cmd == [
        "opencode",
        "run",
        "Please follow all instructions in the attached prompt file.",
        "-f",
        str(prompt_file.resolve()),
        "--format",
        "json",
        "--thinking",
        "--dir",
        str(tmp_path.resolve()),
        "--model",
        "model",
    ]


def test_ensure_opencode_config(tmp_path: Path) -> None:
    OpenCodeAgent.ensure_config(tmp_path)
    config_file = tmp_path / "opencode.json"
    assert config_file.exists()
    content = config_file.read_text(encoding="utf-8")
    parsed = json.loads(content)
    assert parsed["permission"]["*"] == "allow"
    assert parsed["permission"]["external_directory"]["*"] == "deny"
    assert parsed["permission"]["external_directory"]["/tmp/**"] == "allow"


def test_opencode_teardown_workspace(tmp_path: Path) -> None:
    agent = OpenCodeAgent()
    config_file = tmp_path / "opencode.json"
    dot_config = tmp_path / ".opencode.json"
    config_file.write_text("{}", encoding="utf-8")
    dot_config.write_text("{}", encoding="utf-8")

    agent.teardown_workspace(tmp_path)
    assert not config_file.exists()
    assert not dot_config.exists()


def test_opencode_is_not_given_blanket_approval(
    argv: list[list[str]], tmp_path: Path
) -> None:
    """`--auto` approves edits outside the workspace, which one agent then made."""
    OpenCodeAgent().run("hi", tmp_path, 1.0)
    assert "--auto" not in argv[0]


def test_opencode_reports_as_json(argv: list[list[str]], tmp_path: Path) -> None:
    OpenCodeAgent().run("hi", tmp_path, 1.0)
    assert "--format" in argv[0]
    assert argv[0][argv[0].index("--format") + 1] == "json"


def test_opencode_streams_its_reasoning(argv: list[list[str]], tmp_path: Path) -> None:
    """Without `--thinking` the JSON stream omits the reasoning parts."""
    OpenCodeAgent().run("hi", tmp_path, 1.0)
    assert "--thinking" in argv[0]


def test_opencode_reasoning_is_rendered_in_order() -> None:
    stream = (
        '{"type": "step_start", "part": {"type": "step-start"}}\n'
        '{"type": "reasoning", "part": {"type": "reasoning", '
        '"text": "The writes alias the reads."}}\n'
        '{"type": "tool_use", "part": {"type": "tool", "tool": "bash", '
        '"state": {"status": "completed", "input": {"command": "cargo test"}}}}\n'
        '{"type": "reasoning", "part": {"type": "reasoning", "text": "  "}}\n'
        '{"type": "text", "part": {"type": "text", "text": "Done."}}\n'
    )

    rendered, _ = OpenCodeAgent.parse_opencode_trajectory(stream)

    reasoning = rendered.index("[Reasoning]:\nThe writes alias the reads.")
    assert reasoning < rendered.index("[Tool Call: bash]")
    assert rendered.index("[Tool Call: bash]") < rendered.index("[Assistant]:\nDone.")
    assert rendered.count("[Reasoning]:") == 1


def test_opencode_is_told_which_directory_is_its_project(
    argv: list[list[str]], tmp_path: Path
) -> None:
    OpenCodeAgent().run("hi", tmp_path, 1.0)
    assert argv[0][argv[0].index("--dir") + 1] == str(tmp_path.resolve())


def test_opencode_trajectory_parser() -> None:
    sample_jsonl = (
        '{"type": "step_start", "part": {"type": "step-start"}}\n'
        '{"type": "text", "part": {"type": "text", '
        '"text": "I will run cargo test."}}\n'
        '{"type": "tool_use", "part": {"type": "tool", "tool": "bash", '
        '"state": {"status": "completed", "input": {"command": "cargo test"}, '
        '"output": "test result: ok"}}}\n'
        '{"type": "step_finish", "part": {"type": "step-finish", '
        '"tokens": {"total": 500, "input": 450, "output": 50, "reasoning": 10, '
        '"cache": {"read": 200, "write": 0}}, "cost": 0.005}}\n'
    )

    rendered, metrics = OpenCodeAgent.parse_opencode_trajectory(sample_jsonl)
    assert "[Tool Call: bash]" in rendered
    assert "command: cargo test" in rendered
    assert "test result: ok" in rendered
    assert "[Assistant]:" in rendered
    assert "I will run cargo test." in rendered
    assert "Agent Trajectory Summary:" in rendered

    assert metrics.total_tokens == 500
    assert metrics.input_tokens == 450
    assert metrics.output_tokens == 50
    assert metrics.peak_context_tokens == 500
    assert metrics.cached_read_tokens == 200
    assert metrics.reasoning_tokens == 10
    assert metrics.agent_steps_count == 1
    assert metrics.compaction_invoked is False
    assert metrics.cost_usd == 0.005
    assert metrics.tool_calls_count == 1
    assert metrics.tool_calls_breakdown == {"bash": 1}

    summary = OpenCodeAgent.summarise_opencode_events(sample_jsonl)
    assert "1 tool call(s): bash" in summary


def test_summarise_events() -> None:
    events = "\n".join(
        [
            '{"type":"step_start","part":{"type":"step-start"}}',
            '{"type":"tool_use","part":{"type":"tool","tool":"read"}}',
            '{"type":"tool_use","part":{"type":"tool","tool":"edit"}}',
            '{"type":"tool_use","part":{"type":"tool","tool":"read"}}',
            '{"type":"step_finish","part":{"type":"step-finish"}}',
        ]
    )
    assert (
        OpenCodeAgent.summarise_opencode_events(events) == "3 tool call(s): read, edit"
    )

    noisy = (
        f"{events}\n\x1b[93m\x1b[1m! \x1b[0mpermission requested: "
        "external_directory (/tmp/w/src/*); auto-rejecting"
    )
    summary = OpenCodeAgent.summarise_opencode_events(noisy)
    assert "auto-rejecting" in summary
    assert "\x1b" not in summary

    assert OpenCodeAgent.summarise_opencode_events("Plain text with no events\n") == ""
    truncated = f'{events}\n{{"type":"tool_use","par'
    assert OpenCodeAgent.summarise_opencode_events(truncated) != ""
