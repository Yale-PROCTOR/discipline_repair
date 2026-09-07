from __future__ import annotations

import pytest

from dr_agent.agents.antigravity import AntigravityAgent
from dr_agent.agents.claude import ClaudeCodeAgent
from dr_agent.agents.fake import FakeAgentBinary
from dr_agent.agents.opencode import OpenCodeAgent
from dr_agent.agents.registry import available, get_agent, list_agents


def test_list_agents() -> None:
    expected = ["antigravity", "claude-code", "fake", "opencode"]
    assert list_agents() == expected
    assert list(available()) == expected


def test_get_agent_factory() -> None:
    opencode = get_agent("opencode")
    assert isinstance(opencode, OpenCodeAgent)
    assert opencode.name == "opencode"

    claude = get_agent("claude-code")
    assert isinstance(claude, ClaudeCodeAgent)
    assert claude.name == "claude-code"

    agy = get_agent("antigravity")
    assert isinstance(agy, AntigravityAgent)
    assert agy.name == "antigravity"
    assert agy.model == "gemini-3.7-flash-low"

    fake = get_agent("fake")
    assert isinstance(fake, FakeAgentBinary)
    assert fake.name == "fake"


def test_get_agent_aliases() -> None:
    claude = get_agent("claude")
    assert isinstance(claude, ClaudeCodeAgent)
    assert claude.name == "claude-code"

    agy = get_agent("agy")
    assert isinstance(agy, AntigravityAgent)
    assert agy.name == "antigravity"


def test_get_agent_unknown_raises() -> None:
    with pytest.raises(ValueError, match="unknown agent binary 'unknown'"):
        get_agent("unknown")
