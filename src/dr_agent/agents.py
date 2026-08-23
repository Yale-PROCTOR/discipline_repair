from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from dr_agent.command import run_command
from dr_agent.models import AgentMetrics, AgentRun
from dr_agent.ports import AgentBinary

logger = logging.getLogger(__name__)

PROMPT_PLACEHOLDER = "{prompt}"
WORKSPACE_PLACEHOLDER = "{workspace}"

_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_MAX_NOTES = 3
_NOTE_LENGTH = 200


def render_and_extract_trajectory(output: str) -> tuple[str, AgentMetrics]:
    """Parse raw agent output (JSONL or plain text) into a rendered log and metrics."""
    rendered_parts: list[str] = []
    total_input_tokens = 0
    total_output_tokens = 0
    total_tokens = 0
    total_cost = 0.0
    tool_counts: dict[str, int] = {}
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

        if event_type == "tool_use" or part.get("type") == "tool":
            tool_name = str(part.get("tool") or "tool")
            tool_counts[tool_name] = tool_counts.get(tool_name, 0) + 1
            state = part.get("state", {})
            tool_input = state.get("input", {}) if isinstance(state, dict) else {}
            tool_output = state.get("output", "") if isinstance(state, dict) else ""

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

        elif event_type == "text" or part.get("type") == "text":
            text = part.get("text", "").strip()
            if text:
                rendered_parts.append(f"\n[Assistant]:\n{text}")

        elif event_type == "step_finish" or part.get("type") == "step-finish":
            tokens = part.get("tokens", {})
            if isinstance(tokens, dict):
                total_input_tokens += tokens.get("input", 0)
                total_output_tokens += tokens.get("output", 0)
                total_tokens += tokens.get("total", 0)
            total_cost += float(part.get("cost", 0.0) or 0.0)

    if is_jsonl:
        tools_summary = ", ".join(f"{k}: {v}" for k, v in sorted(tool_counts.items()))
        header = [
            "=" * 80,
            "Agent Trajectory Summary:",
            (
                f"  - Total Tool Calls: {sum(tool_counts.values())} "
                f"({tools_summary or 'none'})"
            ),
            (
                f"  - Tokens: total={total_tokens}, input={total_input_tokens}, "
                f"output={total_output_tokens}"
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
        cost_usd=total_cost,
        tool_calls_count=sum(tool_counts.values()),
        tool_calls_breakdown=tool_counts,
    )
    return rendered_text, metrics


def summarise_events(output: str) -> str:
    """Condense an agent's JSON event stream into one line for the log.

    Lines that are not JSON objects are the binary's own diagnostics -- opencode
    reports permission decisions there -- and are kept beside the tool calls.
    Output carrying no events is left to the artifact.
    """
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


class CliAgentBinary:
    """A coding agent invoked as a subprocess.

    The prompt is substituted for a dedicated placeholder element rather than
    formatted into a string, so prompt content containing braces stays intact.
    The workspace is substituted the same way, for binaries that do not take the
    working directory from the process they run in.
    """

    def __init__(self, name: str, argv_template: Sequence[str]) -> None:
        if PROMPT_PLACEHOLDER not in argv_template:
            raise ValueError(
                f"argv template for {name!r} must contain {PROMPT_PLACEHOLDER!r}"
            )
        self.name = name
        self._argv_template = tuple(argv_template)

    def run(self, prompt: str, workspace: Path, timeout_s: float) -> AgentRun:
        substitutions = {
            PROMPT_PLACEHOLDER: prompt,
            WORKSPACE_PLACEHOLDER: str(workspace),
        }
        argv = [substitutions.get(part, part) for part in self._argv_template]
        logger.info("invoking %s in %s", self.name, workspace)
        result = run_command(argv, cwd=workspace, timeout_s=timeout_s)
        summary = summarise_events(result.output)
        if summary:
            logger.info("%s: %s", self.name, summary)
        rendered_log, metrics = render_and_extract_trajectory(result.stdout)
        return AgentRun(
            binary=self.name,
            exit_code=result.exit_code,
            stdout=result.stdout,
            stderr=result.stderr,
            duration_s=result.duration_s,
            rendered_log=rendered_log,
            metrics=metrics,
        )


class FakeAgentBinary:
    """An agent stand-in for tests and for exercising the wiring.

    `effect` receives the workspace and may mutate it, standing in for whatever
    edits a real agent would make.  The default does nothing, which the gate should
    reject for resolving no occurrences -- a useful smoke test in itself.
    """

    name = "fake"

    def __init__(
        self,
        effect: Callable[[Path], None] | None = None,
        *,
        exit_code: int = 0,
        stdout: str = "",
    ) -> None:
        self._effect = effect
        self._exit_code = exit_code
        self._stdout = stdout
        self.prompts: list[str] = []

    def run(self, prompt: str, workspace: Path, timeout_s: float) -> AgentRun:
        del timeout_s
        self.prompts.append(prompt)
        started = time.monotonic()
        if self._effect is not None:
            self._effect(workspace)
        rendered_log, metrics = render_and_extract_trajectory(self._stdout)
        return AgentRun(
            binary=self.name,
            exit_code=self._exit_code,
            stdout=self._stdout,
            duration_s=time.monotonic() - started,
            rendered_log=rendered_log,
            metrics=metrics,
        )


def claude_code(model: str | None = None) -> CliAgentBinary:
    """Claude Code in non-interactive mode."""
    argv = ["claude", "-p", PROMPT_PLACEHOLDER]
    if model is not None:
        argv.extend(["--model", model])
    return CliAgentBinary("claude-code", argv)


def opencode(model: str | None = None) -> CliAgentBinary:
    """OpenCode in non-interactive mode, reporting as JSON events."""
    argv = [
        "opencode",
        "run",
        PROMPT_PLACEHOLDER,
        "--format",
        "json",
        "--dir",
        WORKSPACE_PLACEHOLDER,
    ]
    if model is not None:
        argv.extend(["--model", model])
    return CliAgentBinary("opencode", argv)


def _fake(model: str | None = None) -> FakeAgentBinary:
    del model  # the stand-in drives nothing, so there is no model to select
    return FakeAgentBinary()


_FACTORIES: dict[str, Callable[[str | None], AgentBinary]] = {
    "claude-code": claude_code,
    "opencode": opencode,
    "fake": _fake,
}


def available() -> tuple[str, ...]:
    return tuple(sorted(_FACTORIES))


def get_agent(name: str, model: str | None = None) -> AgentBinary:
    """Look up an agent binary by name, optionally pinning the model it uses."""
    try:
        factory = _FACTORIES[name]
    except KeyError:
        raise ValueError(
            f"unknown agent binary {name!r}; available: {', '.join(available())}"
        ) from None
    return factory(model)
