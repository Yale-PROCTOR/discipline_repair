from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import override

from dr_agent.agents.base import BaseAgentBinary
from dr_agent.models import AgentMetrics

logger = logging.getLogger(__name__)

_ANSI = re.compile(r"\x1b\[[0-9;]*m")

_ANTIGRAVITY_SETTINGS_CONFIG = """{
  "allowNonWorkspaceAccess": false,
  "permissions": {
    "allow": [
      "command(*)",
      "read_file(*)",
      "write_file(*)"
    ]
  }
}
"""

_DEFAULT_CACHE_HOME = Path.home() / ".cache" / "dr_agent" / "antigravity"


class AntigravityAgent(BaseAgentBinary):
    """Coding agent driver for the Google Antigravity CLI (agy)."""

    name: str = "antigravity"

    def __init__(
        self,
        binary: str = "agy",
        model: str | None = None,
        extra_args: list[str] | None = None,
        cache_home: Path | None = None,
    ) -> None:
        self.binary = binary
        self.model = model
        self.extra_args = extra_args or []
        self.cache_home = cache_home or _DEFAULT_CACHE_HOME

    @classmethod
    def ensure_config(cls, cache_home: Path | None = None) -> Path:
        """Ensure isolated session HOME with permissions config exists."""
        session_home = (cache_home or _DEFAULT_CACHE_HOME).resolve()
        cli_dir = session_home / ".gemini" / "antigravity-cli"
        cli_dir.mkdir(parents=True, exist_ok=True)

        # Link host CLI credentials/auth into session HOME
        host_cli_dir = Path.home() / ".gemini" / "antigravity-cli"
        if host_cli_dir.exists():
            for item in host_cli_dir.iterdir():
                target_link = cli_dir / item.name
                if item.name != "settings.json" and not target_link.exists():
                    try:
                        target_link.symlink_to(item)
                    except Exception as e:
                        logger.debug("Could not link %s: %s", item, e)

        # Link developer toolchains and configs from real HOME to prevent side-effects
        for shared_item in [
            ".cargo",
            ".rustup",
            ".gitconfig",
            ".ssh",
            ".config",
            ".local",
        ]:
            host_item = Path.home() / shared_item
            link_item = session_home / shared_item
            if host_item.exists() and not link_item.exists():
                try:
                    link_item.symlink_to(host_item)
                except Exception as e:
                    logger.debug("Could not link %s: %s", host_item, e)

        # Always write/overwrite isolated settings.json with latest configuration
        settings_file = cli_dir / "settings.json"
        settings_file.write_text(_ANTIGRAVITY_SETTINGS_CONFIG, encoding="utf-8")

        return session_home

    @override
    def get_environment(self, workspace_dir: Path) -> dict[str, str]:
        del workspace_dir
        session_home = self.ensure_config(self.cache_home)
        env = os.environ.copy()
        env["HOME"] = str(session_home)
        # Preserve CARGO_HOME and RUSTUP_HOME if host has them
        if "CARGO_HOME" not in env and (Path.home() / ".cargo").exists():
            env["CARGO_HOME"] = str(Path.home() / ".cargo")
        if "RUSTUP_HOME" not in env and (Path.home() / ".rustup").exists():
            env["RUSTUP_HOME"] = str(Path.home() / ".rustup")
        return env

    @override
    def build_command(
        self,
        workspace_dir: Path,
        prompt_file: Path,
    ) -> list[str]:
        instruction = (
            "Read and execute all instructions in the prompt file located at "
            f"{prompt_file.resolve()}"
        )
        cmd = [
            self.binary,
            "-p",
            instruction,
            "--output-format",
            "stream-json",
            "--project",
            str(workspace_dir.resolve()),
            "--add-dir",
            "/tmp",
        ]
        if self.model:
            cmd.extend(["--model", self.model])
        cmd.extend(self.extra_args)
        return cmd

    @classmethod
    def parse_antigravity_trajectory(cls, stdout: str) -> tuple[str, AgentMetrics]:
        """Parses agy NDJSON stream into human-readable text and AgentMetrics."""
        rendered_lines: list[str] = []

        tool_breakdown: dict[str, int] = {}
        files_modified: set[str] = set()
        agent_steps = 0
        tool_errors = 0
        tool_calls = 0

        input_tokens = 0
        output_tokens = 0
        reasoning_tokens = 0
        cached_read_tokens = 0
        total_tokens = 0
        peak_context_tokens = 0
        cost_usd = 0.0

        for line in stdout.splitlines():
            line_str = line.strip()
            if not line_str or not line_str.startswith("{"):
                continue

            try:
                data = json.loads(line_str)
            except Exception:
                continue

            event_type = data.get("event")

            if event_type == "init":
                init_info = data.get("init", {})
                model = init_info.get("model", "")
                cwd = init_info.get("cwd", "")
                rendered_lines.append(f"[Session Init] Model: {model}, CWD: {cwd}")

            elif event_type == "step_update":
                step_data = data.get("step_update", {})
                step_type = step_data.get("step_type")
                # A step's usage is that of its one model call: what it read
                # is the context at that point.
                step_usage = step_data.get("usage")
                if isinstance(step_usage, dict):
                    peak_context_tokens = max(
                        peak_context_tokens,
                        int(step_usage.get("input_tokens", 0) or 0)
                        + int(step_usage.get("cache_read_tokens", 0) or 0),
                    )

                if step_type == "user_input":
                    pass

                elif step_type == "agent_response":
                    state = step_data.get("state")
                    if state == "DONE":
                        agent_steps += 1
                        raw_text = (
                            step_data.get("text_delta")
                            or step_data.get("response")
                            or ""
                        )
                        if raw_text.strip():
                            clean_text = _ANSI.sub("", raw_text).strip()
                            rendered_lines.append(f"[Assistant]: {clean_text}")

                elif step_type == "tool":
                    tool_name = (
                        step_data.get("tool_name")
                        or step_data.get("tool_info", {}).get("name")
                        or "unknown"
                    )
                    state = step_data.get("state")
                    tool_info = step_data.get("tool_info", {})
                    params = tool_info.get("parameters", {})

                    if state == "ACTIVE":
                        tool_calls += 1
                        tool_breakdown[tool_name] = tool_breakdown.get(tool_name, 0) + 1
                        param_items = list(params.items())[:3]
                        param_summary = ", ".join(f"{k}={v}" for k, v in param_items)
                        rendered_lines.append(
                            f"[Tool Call: {tool_name}] {param_summary}"
                        )

                        # Extract modified file paths
                        if tool_name in {"write_to_file", "replace_file_content"}:
                            target_file = params.get("TargetFile")
                            if target_file:
                                files_modified.add(str(target_file))

                    elif state == "ERROR":
                        tool_errors += 1
                        rendered_lines.append(
                            f"[Tool Error: {tool_name}] Execution failed"
                        )

            elif event_type == "result":
                res_data = data.get("result", {})
                status = res_data.get("status")
                response_text = res_data.get("response", "")
                usage = res_data.get("usage", {})

                if response_text.strip():
                    clean_res = _ANSI.sub("", response_text).strip()
                    rendered_lines.append(f"[Final Result: {status}]: {clean_res}")

                input_tokens = int(usage.get("input_tokens", 0))
                output_tokens = int(usage.get("output_tokens", 0))
                reasoning_tokens = int(usage.get("thinking_tokens", 0))
                cached_read_tokens = int(usage.get("cache_read_tokens", 0))
                # agy's own total leaves out the cache reads, which other
                # harnesses count: add them, so totals compare across harnesses.
                total_tokens = (
                    int(usage.get("total_tokens", 0)) or (input_tokens + output_tokens)
                ) + cached_read_tokens
                cost_usd = float(res_data.get("total_cost_usd", 0.0) or 0.0)

        metrics = AgentMetrics(
            total_tokens=total_tokens,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            peak_context_tokens=peak_context_tokens,
            cached_read_tokens=cached_read_tokens,
            cached_write_tokens=0,
            reasoning_tokens=reasoning_tokens,
            agent_steps_count=agent_steps,
            compaction_invoked=False,
            cost_usd=cost_usd,
            tool_calls_count=tool_calls,
            tool_calls_breakdown=tool_breakdown,
            tool_errors_count=tool_errors,
            tool_time_s=0.0,
            llm_time_s=0.0,
            files_modified=sorted(files_modified),
        )

        breakdown_str = (
            ", ".join(f"{k}: {v}" for k, v in sorted(tool_breakdown.items()))
            if tool_breakdown
            else "none"
        )
        token_str = (
            f"total={total_tokens}, input={input_tokens}, "
            f"output={output_tokens}, reasoning={reasoning_tokens}, "
            f"cache_read={cached_read_tokens}"
        )

        summary_header = [
            "=" * 80,
            "Antigravity Trajectory Summary:",
            f"  - Total Tool Calls: {tool_calls} ({breakdown_str})",
            f"  - Agent Steps: {agent_steps}",
            f"  - Tool Errors: {tool_errors}",
            f"  - Tokens: {token_str}",
            f"  - Cost USD: ${cost_usd:.4f}",
            "=" * 80,
        ]

        full_rendered = "\n".join(summary_header + rendered_lines)
        return full_rendered, metrics

    @classmethod
    def summarise_antigravity_events(cls, stdout: str) -> str:
        """Returns single-line summary of agy tool calls and tokens."""
        tool_counts: dict[str, int] = {}
        total_tokens = 0

        for line in stdout.splitlines():
            line_str = line.strip()
            if not line_str or not line_str.startswith("{"):
                continue

            try:
                data = json.loads(line_str)
            except Exception:
                continue

            event_type = data.get("event")
            if event_type == "step_update":
                step_data = data.get("step_update", {})
                if (
                    step_data.get("step_type") == "tool"
                    and step_data.get("state") == "ACTIVE"
                ):
                    name = (
                        step_data.get("tool_name")
                        or step_data.get("tool_info", {}).get("name")
                        or "unknown"
                    )
                    tool_counts[name] = tool_counts.get(name, 0) + 1
            elif event_type == "result":
                usage = data.get("result", {}).get("usage", {})
                total_tokens = int(usage.get("total_tokens", 0)) + int(
                    usage.get("cache_read_tokens", 0)
                )

        summary_parts: list[str] = []
        if tool_counts:
            total_calls = sum(tool_counts.values())
            tools_str = ", ".join(tool_counts.keys())
            summary_parts.append(f"{total_calls} tool call(s): {tools_str}")
        if total_tokens > 0:
            summary_parts.append(f"{total_tokens} tokens")

        return " | ".join(summary_parts) if summary_parts else "completed"

    @override
    def parse_trajectory(self, stdout: str) -> tuple[str, AgentMetrics]:
        return self.parse_antigravity_trajectory(stdout)

    @override
    def summarise_events(self, stdout: str) -> str:
        return self.summarise_antigravity_events(stdout)
