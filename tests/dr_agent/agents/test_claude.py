from __future__ import annotations

from pathlib import Path

import pytest

from dr_agent.agents.claude import (
    _CLAUDE_ALLOWED_TOOLS,
    _CLAUDE_TOOLS,
    DEFAULT_MODEL,
    ClaudeCodeAgent,
)
from dr_agent.command import CommandResult


@pytest.fixture
def argv(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    seen: list[list[str]] = []

    def fake_run(argv, **_):  # noqa: ANN001, ANN003 - test double
        seen.append(list(argv))
        return CommandResult(argv=tuple(argv), exit_code=0)

    monkeypatch.setattr("dr_agent.command.run_command", fake_run)
    return seen


def test_claude_code_agent_build_command_default_model(tmp_path: Path) -> None:
    agent = ClaudeCodeAgent(binary="claude")
    prompt_file = tmp_path / ".prompts/prompt.md"
    cmd = agent.build_command(tmp_path, prompt_file)
    assert cmd == [
        "claude",
        "-p",
        "@.prompts/prompt.md",
        "--verbose",
        "--output-format",
        "stream-json",
        "--permission-mode",
        "dontAsk",
        "--tools",
        _CLAUDE_TOOLS,
        "--allowed-tools",
        _CLAUDE_ALLOWED_TOOLS,
        "--strict-mcp-config",
        "--disable-slash-commands",
        "--add-dir",
        "/tmp",
        "--model",
        DEFAULT_MODEL,
    ]


def test_claude_code_agent_build_command_custom_model(tmp_path: Path) -> None:
    agent = ClaudeCodeAgent(
        binary="claude",
        model="claude-3-7-sonnet",
        extra_args=["--debug"],
    )
    prompt_file = tmp_path / ".prompts/prompt.md"
    cmd = agent.build_command(tmp_path, prompt_file)
    assert cmd == [
        "claude",
        "-p",
        "@.prompts/prompt.md",
        "--verbose",
        "--output-format",
        "stream-json",
        "--permission-mode",
        "dontAsk",
        "--tools",
        _CLAUDE_TOOLS,
        "--allowed-tools",
        _CLAUDE_ALLOWED_TOOLS,
        "--strict-mcp-config",
        "--disable-slash-commands",
        "--add-dir",
        "/tmp",
        "--model",
        "claude-3-7-sonnet",
        "--debug",
    ]


def test_the_mention_attaches_the_written_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Claude Code resolves an @-mention from its working directory; a mention
    that resolves to nothing reaches the model as bare text."""
    attached: list[str] = []

    def fake_run(argv, *, cwd, **_):  # noqa: ANN001, ANN003 - test double
        mention = argv[argv.index("-p") + 1]
        attached.append((cwd / mention.removeprefix("@")).read_text())
        return CommandResult(argv=tuple(argv), exit_code=0)

    monkeypatch.setattr("dr_agent.command.run_command", fake_run)
    ClaudeCodeAgent().run("repair this", tmp_path, timeout_s=1.0)
    assert attached == ["repair this"]


def test_claude_code_model_override_passed_through(
    argv: list[list[str]], tmp_path: Path
) -> None:
    ClaudeCodeAgent(model="claude-opus-4-8").run("hi", tmp_path, 1.0)
    assert "--model" in argv[0]
    assert "claude-opus-4-8" in argv[0]


def test_claude_trajectory_parser() -> None:
    sample_claude = (
        '{"type":"system","subtype":"init","cwd":"/tmp"}\n'
        '{"type":"assistant","message":{"usage":{"input_tokens":300,'
        '"cache_read_input_tokens":800,"cache_creation_input_tokens":200},'
        '"content":['
        '{"type":"text","text":"Creating runner harness..."},'
        '{"type":"tool_use","name":"Write","input":{'
        '"file_path":"runner/src/main.rs","content":"fn main() {}"}}'
        "]}}\n"
        '{"type":"user","message":{"content":['
        '{"type":"tool_result","content":"File written","is_error":false}'
        "]}}\n"
        '{"type":"assistant","message":{"usage":{"input_tokens":200,'
        '"cache_read_input_tokens":1200,"cache_creation_input_tokens":100},'
        '"content":['
        '{"type":"tool_use","name":"Bash","input":{"command":"cargo test"}}'
        "]}}\n"
        '{"type":"user","message":{"content":['
        '{"type":"tool_result","content":"error: test failed","is_error":true}'
        "]}}\n"
        '{"type":"result","subtype":"success","total_cost_usd":0.045,"usage":{'
        '"input_tokens":500,"output_tokens":120,"cache_read_input_tokens":2000,'
        '"cache_creation_input_tokens":300,'
        '"output_tokens_details":{"thinking_tokens":25}}}\n'
    )

    rendered, metrics = ClaudeCodeAgent.parse_claude_trajectory(sample_claude)
    assert "[Tool Call: Write]" in rendered
    assert "runner/src/main.rs" in rendered
    assert "[Tool Call: Bash]" in rendered
    assert "Output:\nerror: test failed" in rendered
    assert "Claude Trajectory Summary:" in rendered

    assert metrics.agent_steps_count == 2
    assert metrics.tool_calls_count == 2
    assert metrics.tool_calls_breakdown == {"Write": 1, "Bash": 1}
    assert metrics.tool_errors_count == 1
    assert metrics.files_modified == ["runner/src/main.rs"]
    assert metrics.cost_usd == 0.045
    assert metrics.input_tokens == 500
    assert metrics.output_tokens == 120
    assert metrics.cached_read_tokens == 2000
    assert metrics.cached_write_tokens == 300
    assert metrics.reasoning_tokens == 25
    assert metrics.total_tokens == 500 + 120 + 2000 + 300
    assert metrics.peak_context_tokens == 200 + 1200 + 100  # the larger call

    summary = ClaudeCodeAgent.summarise_claude_events(sample_claude)
    assert "2 tool call(s): Write, Bash" in summary
    assert "$0.0450" in summary


def test_claude_tokens_include_the_subagents() -> None:
    """`usage` is the main agent's alone; `modelUsage` adds its subagents'."""
    sample = (
        '{"type":"assistant","message":{"usage":{"input_tokens":4,'
        '"cache_read_input_tokens":20000,"cache_creation_input_tokens":692},'
        '"content":[]}}\n'
        '{"type":"assistant","parent_tool_use_id":"toolu_1","message":{"usage":{'
        '"input_tokens":6,"cache_read_input_tokens":30000,'
        '"cache_creation_input_tokens":5000},"content":[]}}\n'
        '{"type":"result","subtype":"success","total_cost_usd":0.12,"usage":{'
        '"input_tokens":4,"output_tokens":166,"cache_read_input_tokens":20692,'
        '"cache_creation_input_tokens":21130},"modelUsage":{'
        '"claude-sonnet-5-5":{"inputTokens":8,"outputTokens":400,'
        '"cacheReadInputTokens":40000,"cacheCreationInputTokens":30000,'
        '"thinkingTokens":100},'
        '"claude-haiku-5-5":{"inputTokens":2,"outputTokens":39,'
        '"cacheReadInputTokens":2513,"cacheCreationInputTokens":2717,'
        '"thinkingTokens":27}}}\n'
    )
    _, metrics = ClaudeCodeAgent.parse_claude_trajectory(sample)
    assert metrics.input_tokens == 10
    assert metrics.output_tokens == 439
    assert metrics.cached_read_tokens == 42513
    assert metrics.cached_write_tokens == 32717
    assert metrics.reasoning_tokens == 127
    assert metrics.total_tokens == 10 + 439 + 42513 + 32717
    assert metrics.peak_context_tokens == 4 + 20000 + 692  # the main agent's
