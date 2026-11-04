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
_MAX_NOTES = 3
_NOTE_LENGTH = 200

_OPENCODE_SANDBOX_CONFIG = """{
  "$schema": "https://opencode.ai/config.json",
  "permission": {
    "*": "allow",
    "external_directory": {
      "*": "deny",
      "/tmp/**": "allow"
    }
  }
}
"""


class OpenCodeAgent(BaseAgentBinary):
    """Coding agent driver for OpenCode CLI."""

    name: str = "opencode"
    workspace_files = ("opencode.json", ".opencode.json")

    def __init__(
        self,
        binary: str = "opencode",
        model: str | None = None,
        extra_args: list[str] | None = None,
    ) -> None:
        self.binary = binary
        self.model = model
        self.extra_args = extra_args or []

    @override
    def setup_workspace(self, workspace_dir: Path) -> None:
        self.ensure_config(workspace_dir)

    @override
    def teardown_workspace(self, workspace_dir: Path) -> None:
        for relative in self.workspace_files:
            (workspace_dir / relative).unlink(missing_ok=True)

    @classmethod
    def ensure_config(cls, workspace_dir: Path) -> None:
        """Ensure sandbox permissions config exists in workspace."""
        config_file = workspace_dir / "opencode.json"
        dot_config = workspace_dir / ".opencode.json"
        if not config_file.exists() and not dot_config.exists():
            config_file.write_text(_OPENCODE_SANDBOX_CONFIG, encoding="utf-8")

    @override
    def build_command(
        self,
        workspace_dir: Path,
        prompt_file: Path,
    ) -> list[str]:
        cmd = [
            self.binary,
            "run",
            "Please follow all instructions in the attached prompt file.",
            "-f",
            str(prompt_file.resolve()),
            "--format",
            "json",
            # Without it the JSON stream carries no reasoning parts, although the
            # session holds them and the steps report reasoning tokens.
            "--thinking",
            "--dir",
            str(workspace_dir.resolve()),
        ]
        if self.model:
            cmd.extend(["--model", self.model])
        cmd.extend(self.extra_args)
        return cmd

    @override
    def parse_trajectory(self, stdout: str) -> tuple[str, AgentMetrics]:
        return self.parse_opencode_trajectory(stdout)

    @classmethod
    def parse_opencode_trajectory(cls, output: str) -> tuple[str, AgentMetrics]:
        """Parse OpenCode JSON event stream into a rendered log and telemetry."""
        rendered_parts: list[str] = []
        total_input_tokens = 0
        total_output_tokens = 0
        total_tokens = 0
        peak_context_tokens = 0
        cached_read_tokens = 0
        cached_write_tokens = 0
        reasoning_tokens = 0
        agent_steps_count = 0
        compaction_invoked = False
        total_cost = 0.0
        tool_counts: dict[str, int] = {}
        tool_errors_count = 0
        tool_time_s = 0.0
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
            part = event.get("part", {})
            if not isinstance(part, dict):
                part = {}

            if event_type in ("compact", "compaction") or part.get("type") in (
                "compact",
                "compaction",
            ):
                compaction_invoked = True

            if event_type == "tool_use" or part.get("type") == "tool":
                tool_name = str(part.get("tool") or "tool")
                tool_counts[tool_name] = tool_counts.get(tool_name, 0) + 1
                state = part.get("state", {})
                tool_input = state.get("input", {}) if isinstance(state, dict) else {}
                tool_output = state.get("output", "") if isinstance(state, dict) else ""

                if isinstance(state, dict):
                    if state.get("status") == "error" or state.get("error"):
                        tool_errors_count += 1
                    time_info = state.get("time", {})
                    if isinstance(time_info, dict):
                        t_start = time_info.get("start")
                        t_end = time_info.get("end")
                        if isinstance(t_start, (int, float)) and isinstance(
                            t_end, (int, float)
                        ):
                            tool_time_s += max(0.0, (t_end - t_start) / 1000.0)

                if tool_name in ("write", "edit", "create", "replace") and isinstance(
                    tool_input, dict
                ):
                    fpath = (
                        tool_input.get("filePath")
                        or tool_input.get("path")
                        or tool_input.get("file")
                        or tool_input.get("TargetFile")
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
                if tool_output:
                    out_str = str(tool_output).strip()
                    if len(out_str) > 2000:
                        out_str = out_str[:2000] + "... [truncated]"
                    rendered_parts.append(f"Output:\n{out_str}")

            elif event_type == "reasoning" or part.get("type") == "reasoning":
                text = str(part.get("text", "")).strip()
                if text:
                    rendered_parts.append(f"\n[Reasoning]:\n{text}")

            elif event_type == "text" or part.get("type") == "text":
                text = part.get("text", "").strip()
                if text:
                    rendered_parts.append(f"\n[Assistant]:\n{text}")

            elif event_type == "step_finish" or part.get("type") == "step-finish":
                agent_steps_count += 1
                tokens = part.get("tokens", {})
                if isinstance(tokens, dict):
                    total_input_tokens += tokens.get("input", 0)
                    total_output_tokens += tokens.get("output", 0)
                    step_total = tokens.get("total", 0)
                    total_tokens += step_total
                    peak_context_tokens = max(peak_context_tokens, step_total)
                    reasoning_tokens += tokens.get("reasoning", 0)
                    cache = tokens.get("cache", {})
                    if isinstance(cache, dict):
                        cached_read_tokens += cache.get("read", 0)
                        cached_write_tokens += cache.get("write", 0)
                total_cost += float(part.get("cost", 0.0) or 0.0)

        if is_jsonl:
            tools_summary = ", ".join(
                f"{k}: {v}" for k, v in sorted(tool_counts.items())
            )
            header = [
                "=" * 80,
                "Agent Trajectory Summary:",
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
                f"  - Compaction: {'yes' if compaction_invoked else 'no'}",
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
            compaction_invoked=compaction_invoked,
            cost_usd=total_cost,
            tool_calls_count=sum(tool_counts.values()),
            tool_calls_breakdown=tool_counts,
            tool_errors_count=tool_errors_count,
            tool_time_s=round(tool_time_s, 3),
            files_modified=sorted(files_modified),
        )
        return rendered_text, metrics

    @override
    def summarise_events(self, stdout: str) -> str:
        return self.summarise_opencode_events(stdout)

    @classmethod
    def summarise_opencode_events(cls, output: str) -> str:
        """Condense an OpenCode JSON event stream into one line for the log."""
        tools: list[str] = []
        notes: list[str] = []
        events = 0

        for line in output.splitlines():
            stripped = _ANSI.sub("", line).strip()
            if not stripped:
                continue
            if not stripped.startswith("{"):
                notes.append(stripped[:_NOTE_LENGTH])
                continue
            try:
                event = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            events += 1
            part = event.get("part")
            if isinstance(part, dict) and part.get("tool"):
                tools.append(str(part["tool"]))

        if not events:
            return ""

        named = ", ".join(dict.fromkeys(tools))
        return "; ".join(
            [
                f"{len(tools)} tool call(s){f': {named}' if named else ''}",
                *notes[:_MAX_NOTES],
            ]
        )
