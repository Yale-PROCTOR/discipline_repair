from __future__ import annotations

from pathlib import Path

from dr_agent.agents.fake import FakeAgentBinary


def test_fake_agent(tmp_path: Path) -> None:
    def write_file(ws: Path, prompt: str) -> None:
        (ws / "agent_output.txt").write_text(f"Prompt: {prompt}", encoding="utf-8")

    agent = FakeAgentBinary(action=write_file)
    run = agent.run("Generate tests", tmp_path, timeout_s=10.0)

    assert run.ok
    assert run.exit_code == 0
    content = (tmp_path / "agent_output.txt").read_text(encoding="utf-8")
    assert content == "Prompt: Generate tests"
    assert len(agent.invocations) == 1
    assert agent.name == "fake"
    assert agent.build_command(tmp_path, tmp_path / "prompt.md") == [
        "fake-agent",
        str(tmp_path / "prompt.md"),
    ]


def test_fake_agent_single_arg_effect(tmp_path: Path) -> None:
    marker = tmp_path / "touched"
    agent = FakeAgentBinary(lambda workspace: (workspace / "touched").touch())
    run = agent.run("do it", tmp_path, 1.0)
    assert agent.prompts == ["do it"]
    assert marker.exists()
    assert run.ok


def test_fake_agent_default_effect_changes_nothing(tmp_path: Path) -> None:
    FakeAgentBinary().run("do it", tmp_path, 1.0)
    assert list(tmp_path.iterdir()) == []


def test_fake_agent_writes_its_output_to_the_transcript(tmp_path: Path) -> None:
    transcript = tmp_path / "agent.jsonl"
    run = FakeAgentBinary(stdout='{"type": "text"}\n').run(
        "do it", tmp_path / "ws", 1.0, transcript=transcript
    )
    assert transcript.read_text() == '{"type": "text"}\n'
    assert run.stdout == transcript.read_text()
