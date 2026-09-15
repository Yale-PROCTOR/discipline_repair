from __future__ import annotations

from collections.abc import Callable
from typing import Any

from dr_agent.agents.antigravity import AntigravityAgent
from dr_agent.agents.base import AgentBinary
from dr_agent.agents.claude import ClaudeCodeAgent
from dr_agent.agents.fake import FakeAgentBinary
from dr_agent.agents.opencode import OpenCodeAgent


def claude_code(model: str | None = None, **kwargs: Any) -> ClaudeCodeAgent:
    return ClaudeCodeAgent(model=model, **kwargs)


def opencode(model: str | None = None, **kwargs: Any) -> OpenCodeAgent:
    return OpenCodeAgent(model=model, **kwargs)


def antigravity(model: str | None = None, **kwargs: Any) -> AntigravityAgent:
    return AntigravityAgent(model=model, **kwargs)


def _fake(model: str | None = None, **kwargs: Any) -> FakeAgentBinary:
    del model
    return FakeAgentBinary(**kwargs)


AGENT_REGISTRY: dict[str, Callable[..., AgentBinary]] = {
    "opencode": opencode,
    "claude-code": claude_code,
    "claude": claude_code,
    "antigravity": antigravity,
    "agy": antigravity,
    "fake": _fake,
}

_CANONICAL_AGENTS = ("antigravity", "claude-code", "fake", "opencode")


def available() -> tuple[str, ...]:
    return _CANONICAL_AGENTS


def list_agents() -> list[str]:
    return list(_CANONICAL_AGENTS)


def get_agent(name: str, model: str | None = None, **kwargs: Any) -> AgentBinary:
    """Look up an agent binary by name, optionally pinning the model it uses."""
    key = name.lower()
    factory = AGENT_REGISTRY.get(key)
    if factory is None:
        raise ValueError(
            f"unknown agent binary {name!r}; available: {', '.join(available())}"
        )
    return factory(model=model, **kwargs)
