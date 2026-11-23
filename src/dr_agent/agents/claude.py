from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import override

from dr_agent.agents.base import BaseAgentBinary
from dr_agent.models import AgentMetrics

logger = logging.getLogger(__name__)

_ANSI = re.compile(r"\x1b\[[0-9;]*m")

_CLAUDE_SUBAGENT_TOOLS = "Task,TaskStop,ListAgents,SendMessage"
"""Start subagents, and stop, list or follow up with them."""

_CLAUDE_TOOLS = f"Bash,Edit,Glob,Grep,Read,Write,{_CLAUDE_SUBAGENT_TOOLS}"
"""The only tools the agent sees: those a repair uses.  The rest (web, scheduling,
worktrees, workflows, ...) would cost a turn to be refused."""

_CLAUDE_ALLOWED_TOOLS = (
    "Read(./**),Read(/tmp/**),"
    "Write(./**),Write(/tmp/**),"
    "Edit(./**),Edit(/tmp/**),"
    f"Bash,Glob,Grep,{_CLAUDE_SUBAGENT_TOOLS}"
)

DEFAULT_MODEL = "claude-sonnet-5-5"
"""Used when no model is given.  Claude Code's model names hold steady across its
releases, so a fixed fallback stays valid."""


class ClaudeCodeAgent(BaseAgentBinary):
    """Coding agent driver for Claude Code CLI."""

    name: str = "claude-code"

    def __init__(
        self,
        binary: str = "claude",
        model: str | None = None,
        extra_args: list[str] | None = None,
    ) -> None:
        self.binary = binary
        self.model = model or DEFAULT_MODEL
        self.extra_args = extra_args or []

    @override
    def build_command(
        self,
        workspace_dir: Path,
        prompt_file: Path,
    ) -> list[str]:
        # An @-mention attaches the file only by its path from the working
        # directory; a name that resolves to nothing is passed on as bare text.
        mention = prompt_file.relative_to(workspace_dir).as_posix()
        cmd = [
            self.binary,
            "-p",
            f"@{mention}",
            "--verbose",  # print mode streams JSON only with it
            "--output-format",
            "stream-json",
            "--permission-mode",
            "dontAsk",
            "--tools",
            _CLAUDE_TOOLS,
            "--allowed-tools",
            _CLAUDE_ALLOWED_TOOLS,
            "--strict-mcp-config",  # no MCP servers: none from the account either
            "--disable-slash-commands",
            "--add-dir",
            "/tmp",
        ]
        if self.model:
            cmd.extend(["--model", self.model])
        cmd.extend(self.extra_args)
        return cmd

    @override
    def parse_trajectory(self, stdout: str) -> tuple[str, AgentMetrics]:
        return self.parse_claude_trajectory(stdout)

    @classmethod
    def parse_claude_trajectory(cls, output: str) -> tuple[str, AgentMetrics]:
        """Parse Claude Code stream-json events into log and telemetry."""
        rendered_parts: list[str] = []
        total_input_tokens = 0
        total_output_tokens = 0
        total_tokens = 0
        peak_context_tokens = 0
        cached_read_tokens = 0
        cached_write_tokens = 0
        reasoning_tokens = 0
        agent_steps_count = 0
        total_cost = 0.0
        tool_counts: dict[str, int] = {}
        tool_errors_count = 0
        files_modified: set[str] = set()
        is_jsonl = False

        for line in output.splitlines():
            stripped = _ANSI.sub("", line).strip()
            if not stripped:
                continue
            if not stripped.startswith("{"):
                rendered_parts.append(stripped)
                continue
            try:
                event = json.loads(stripped)
            except json.JSONDecodeError:
                rendered_parts.append(stripped)
                continue

            is_jsonl = True
            event_type = event.get("type")

            if event_type == "assistant":
                agent_steps_count += 1
                msg = event.get("message", {})
                # The usage of one model call: all it read is the context then.
                # A subagent's calls have their own context.
                call = msg.get("usage") if isinstance(msg, dict) else None
                if isinstance(call, dict) and not event.get("parent_tool_use_id"):
                    peak_context_tokens = max(
                        peak_context_tokens,
                        sum(
                            int(call.get(key, 0) or 0)
                            for key in (
                                "input_tokens",
                                "cache_read_input_tokens",
                                "cache_creation_input_tokens",
                            )
                        ),
                    )
                content = msg.get("content", []) if isinstance(msg, dict) else []
                for item in content:
                    if not isinstance(item, dict):
                        continue
                    item_type = item.get("type")
                    if item_type == "tool_use":
                        tool_name = str(item.get("name") or "tool")
                        tool_counts[tool_name] = tool_counts.get(tool_name, 0) + 1
                        tool_input = item.get("input", {})
                        if isinstance(tool_input, dict):
                            fpath = (
                                tool_input.get("file_path")
                                or tool_input.get("path")
                                or tool_input.get("file")
                                or tool_input.get("filePath")
                            )
                            if fpath:
                                files_modified.add(str(fpath))

                        rendered_parts.append(f"\n[Tool Call: {tool_name}]")
                        if isinstance(tool_input, dict) and tool_input:
                            for k, v in tool_input.items():
                                val_str = str(v)
                                if len(val_str) > 1000:
                                    val_str = val_str[:1000] + "... [truncated]"
                                rendered_parts.append(f"  {k}: {val_str}")

                    elif item_type == "text":
                        text = str(item.get("text") or "").strip()
                        if text:
                            rendered_parts.append(f"\n[Assistant]:\n{text}")

            elif event_type == "user":
                msg = event.get("message", {})
                content = msg.get("content", []) if isinstance(msg, dict) else []
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "tool_result":
                        if item.get("is_error"):
                            tool_errors_count += 1
                        out_content = str(item.get("content") or "").strip()
                        if out_content:
                            if len(out_content) > 2000:
                                out_content = out_content[:2000] + "... [truncated]"
                            rendered_parts.append(f"Output:\n{out_content}")

            elif event_type == "result":
                total_cost = float(event.get("total_cost_usd", 0.0) or 0.0)
                usage = event.get("usage", {})
                if isinstance(usage, dict):
                    total_input_tokens = int(usage.get("input_tokens", 0) or 0)
                    total_output_tokens = int(usage.get("output_tokens", 0) or 0)
                    cached_read_tokens = int(
                        usage.get("cache_read_input_tokens", 0) or 0
                    )
                    cached_write_tokens = int(
                        usage.get("cache_creation_input_tokens", 0) or 0
                    )
                    details = usage.get("output_tokens_details", {})
                    if isinstance(details, dict):
                        reasoning_tokens = int(details.get("thinking_tokens", 0) or 0)

                    total_tokens = (
                        total_input_tokens
                        + total_output_tokens
                        + cached_read_tokens
                        + cached_write_tokens
                    )

                # `usage` counts the main agent only; `modelUsage` adds its
                # subagents', per model.
                per_model = event.get("modelUsage")
                if isinstance(per_model, dict) and per_model:
                    summed: dict[str, int] = {}
                    for model in per_model.values():
                        if isinstance(model, dict):
                            for key, value in model.items():
                                if isinstance(value, int):
                                    summed[key] = summed.get(key, 0) + value
                    total_input_tokens = summed.get("inputTokens", 0)
                    total_output_tokens = summed.get("outputTokens", 0)
                    cached_read_tokens = summed.get("cacheReadInputTokens", 0)
                    cached_write_tokens = summed.get("cacheCreationInputTokens", 0)
                    reasoning_tokens = summed.get("thinkingTokens", 0)
                    total_tokens = (
                        total_input_tokens
                        + total_output_tokens
                        + cached_read_tokens
                        + cached_write_tokens
                    )

        if is_jsonl:
            tools_summary = ", ".join(
                f"{k}: {v}" for k, v in sorted(tool_counts.items())
            )
            header = [
                "=" * 80,
                "Claude Trajectory Summary:",
                (
                    f"  - Total Tool Calls: {sum(tool_counts.values())} "
                    f"({tools_summary or 'none'})"
                ),
                f"  - Agent Steps: {agent_steps_count}",
                (
                    f"  - Tokens: total={total_tokens}, input={total_input_tokens}, "
                    f"output={total_output_tokens}, peak_context={peak_context_tokens}"
                ),
                (
                    f"  - Cache: read={cached_read_tokens}, "
                    f"write={cached_write_tokens}, reasoning={reasoning_tokens}"
                ),
                f"  - Cost USD: ${total_cost:.4f}",
                "=" * 80,
                "",
            ]
            rendered_text = "\n".join(header) + "\n".join(rendered_parts)
        else:
            rendered_text = output

        metrics = AgentMetrics(
            total_tokens=total_tokens,
            input_tokens=total_input_tokens,
            output_tokens=total_output_tokens,
            peak_context_tokens=peak_context_tokens,
            cached_read_tokens=cached_read_tokens,
            cached_write_tokens=cached_write_tokens,
            reasoning_tokens=reasoning_tokens,
            agent_steps_count=agent_steps_count,
            compaction_invoked=False,
            cost_usd=total_cost,
            tool_calls_count=sum(tool_counts.values()),
            tool_calls_breakdown=tool_counts,
            tool_errors_count=tool_errors_count,
            tool_time_s=0.0,
            files_modified=sorted(files_modified),
        )
        return rendered_text, metrics

    @override
    def summarise_events(self, stdout: str) -> str:
        return self.summarise_claude_events(stdout)

    @classmethod
    def summarise_claude_events(cls, output: str) -> str:
        """Condense a Claude stream-json event stream into one line for the log."""
        tools: list[str] = []
        cost_usd = 0.0
        events = 0

        for line in output.splitlines():
            stripped = _ANSI.sub("", line).strip()
            if not stripped or not stripped.startswith("{"):
                continue
            try:
                event = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            events += 1
            event_type = event.get("type")
            if event_type == "assistant":
                msg = event.get("message", {})
                content = msg.get("content", []) if isinstance(msg, dict) else []
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "tool_use":
                        tools.append(str(item.get("name") or "tool"))
            elif event_type == "result":
                cost_usd = float(event.get("total_cost_usd", 0.0) or 0.0)

        if not events:
            return ""

        named = ", ".join(dict.fromkeys(tools))
        tool_part = f"{len(tools)} tool call(s){f': {named}' if named else ''}"
        cost_part = f"${cost_usd:.4f}" if cost_usd > 0 else ""
        return f"{tool_part} ({cost_part})" if cost_part else tool_part
