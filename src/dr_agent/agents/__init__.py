from __future__ import annotations

from dr_agent.agents.antigravity import AntigravityAgent
from dr_agent.agents.base import (
    PROMPT_PLACEHOLDER,
    WORKSPACE_PLACEHOLDER,
    AgentBinary,
    AgentExecutionResult,
    BaseAgentBinary,
    CliAgentBinary,
)
from dr_agent.agents.claude import ClaudeCodeAgent
from dr_agent.agents.fake import FakeAgentBinary
from dr_agent.agents.opencode import OpenCodeAgent
from dr_agent.agents.registry import (
    AGENT_REGISTRY,
    antigravity,
    available,
    claude_code,
    get_agent,
    list_agents,
    opencode,
)
from dr_agent.command import run_command

render_and_extract_trajectory = OpenCodeAgent.parse_opencode_trajectory
summarise_events = OpenCodeAgent.summarise_opencode_events

__all__ = [
    "AGENT_REGISTRY",
    "PROMPT_PLACEHOLDER",
    "WORKSPACE_PLACEHOLDER",
    "AgentBinary",
    "AgentExecutionResult",
    "AntigravityAgent",
    "BaseAgentBinary",
    "ClaudeCodeAgent",
    "CliAgentBinary",
    "FakeAgentBinary",
    "OpenCodeAgent",
    "antigravity",
    "available",
    "claude_code",
    "get_agent",
    "list_agents",
    "opencode",
    "render_and_extract_trajectory",
    "run_command",
    "summarise_events",
]
