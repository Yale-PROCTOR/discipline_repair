from __future__ import annotations

from pathlib import Path

import pytest

from dr_agent.agents.antigravity import AntigravityAgent
from dr_agent.command import CommandResult


@pytest.fixture
def argv(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    seen: list[list[str]] = []

    def fake_run(argv, **_):  # noqa: ANN001, ANN003 - test double
        seen.append(list(argv))
        return CommandResult(argv=tuple(argv), exit_code=0)

    monkeypatch.setattr("dr_agent.command.run_command", fake_run)
    return seen


def test_antigravity_setup_workspace(tmp_path: Path) -> None:
    cache_home = tmp_path / "custom_cache"
    agent = AntigravityAgent(cache_home=cache_home)
    session_home = agent.ensure_config(cache_home)
    session_settings = session_home / ".gemini" / "antigravity-cli" / "settings.json"
    assert session_settings.exists()
    content = session_settings.read_text(encoding="utf-8")
    assert "command(*)" in content
    assert "read_file(*)" in content
    assert "write_file(*)" in content
    assert '"allowNonWorkspaceAccess": false' in content

    env = agent.get_environment(tmp_path)
    assert env["HOME"] == str(session_home)


def test_antigravity_agent_build_command_without_a_model(tmp_path: Path) -> None:
    agent = AntigravityAgent(binary="agy")
    prompt_file = tmp_path / ".prompts/prompt.md"
    cmd = agent.build_command(tmp_path, prompt_file)
    expected_instruction = (
        "Read and execute all instructions in the prompt file located at "
        f"{prompt_file.resolve()}"
    )
    assert cmd == [
        "agy",
        "-p",
        expected_instruction,
        "--output-format",
        "stream-json",
        "--project",
        str(tmp_path.resolve()),
        "--add-dir",
        "/tmp",
    ]


def test_antigravity_agent_build_command_custom_model(tmp_path: Path) -> None:
    agent = AntigravityAgent(
        binary="agy",
        model="gemini-3.1-pro-high",
        extra_args=["--effort", "high"],
    )
    prompt_file = tmp_path / ".prompts/prompt.md"
    cmd = agent.build_command(tmp_path, prompt_file)
    expected_instruction = (
        "Read and execute all instructions in the prompt file located at "
        f"{prompt_file.resolve()}"
    )
    assert cmd == [
        "agy",
        "-p",
        expected_instruction,
        "--output-format",
        "stream-json",
        "--project",
        str(tmp_path.resolve()),
        "--add-dir",
        "/tmp",
        "--model",
        "gemini-3.1-pro-high",
        "--effort",
        "high",
    ]


def test_antigravity_trajectory_parser() -> None:
    sample_agy = (
        '{"event":"init","init":{"model":"gemini-3.7-flash-low","cwd":"/tmp"}}\n'
        '{"event":"step_update","step_update":{"step_type":"user_input","state":"DONE"}}\n'
        '{"event":"step_update","step_update":{"step_type":"agent_response","state":"DONE",'
        '"text_delta":"I will inspect the codebase."}}\n'
        '{"event":"step_update","step_update":{"step_type":"tool","state":"ACTIVE","tool_name":"view_file",'
        '"tool_info":{"name":"view_file","parameters":{"AbsolutePath":"/tmp/src/lib.rs"}}}}\n'
        '{"event":"step_update","step_update":{"step_type":"tool","state":"DONE","tool_name":"view_file"}}\n'
        '{"event":"step_update","step_update":{"step_type":"tool","state":"ACTIVE","tool_name":"write_to_file",'
        '"tool_info":{"name":"write_to_file","parameters":{"TargetFile":"/tmp/test_vectors/1.json"}}}}\n'
        '{"event":"step_update","step_update":{"step_type":"tool","state":"DONE","tool_name":"write_to_file"}}\n'
        '{"event":"step_update","step_update":{"step_type":"tool","state":"ACTIVE",'
        '"tool_name":"run_command","tool_info":{"name":"run_command",'
        '"parameters":{"CommandLine":"cargo test"}}}}\n'
        '{"event":"step_update","step_update":{"step_type":"tool","state":"ERROR",'
        '"tool_name":"run_command"}}\n'
        '{"event":"step_update","step_update":{"step_type":"agent_response",'
        '"state":"DONE","usage":{"input_tokens":700,"output_tokens":200,'
        '"cache_read_tokens":0,"total_tokens":900}}}\n'
        '{"event":"step_update","step_update":{"step_type":"agent_response",'
        '"state":"DONE","usage":{"input_tokens":500,"output_tokens":150,'
        '"cache_read_tokens":400,"total_tokens":650}}}\n'
        '{"event":"result","result":{"status":"SUCCESS",'
        '"response":"Generated test vector and ran tests.",'
        '"total_cost_usd":0.0035,"usage":{"input_tokens":1200,"output_tokens":350,'
        '"thinking_tokens":50,"cache_read_tokens":400,"total_tokens":1550}}}\n'
    )

    rendered, metrics = AntigravityAgent.parse_antigravity_trajectory(sample_agy)
    assert "[Session Init] Model: gemini-3.7-flash-low" in rendered
    assert "[Assistant]: I will inspect the codebase." in rendered
    assert "[Tool Call: view_file]" in rendered
    assert "[Tool Call: write_to_file]" in rendered
    assert "[Tool Error: run_command]" in rendered
    assert "[Final Result: SUCCESS]: Generated test vector and ran tests." in rendered
    assert "Antigravity Trajectory Summary:" in rendered

    assert metrics.agent_steps_count == 3
    assert metrics.tool_calls_count == 3
    assert metrics.tool_calls_breakdown == {
        "view_file": 1,
        "write_to_file": 1,
        "run_command": 1,
    }
    assert metrics.tool_errors_count == 1
    assert metrics.files_modified == ["/tmp/test_vectors/1.json"]
    assert metrics.cost_usd == 0.0035
    assert metrics.input_tokens == 1200
    assert metrics.output_tokens == 350
    assert metrics.reasoning_tokens == 50
    assert metrics.cached_read_tokens == 400
    assert metrics.total_tokens == 1550 + 400  # agy's total leaves cache reads out
    assert metrics.peak_context_tokens == 500 + 400  # the largest call's input

    summary = AntigravityAgent.summarise_antigravity_events(sample_agy)
    assert "3 tool call(s): view_file, write_to_file, run_command" in summary
    assert "1950 tokens" in summary
