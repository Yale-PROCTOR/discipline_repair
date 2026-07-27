from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from dr_agent.command import run_command
from dr_agent.models import AgentRun
from dr_agent.ports import AgentBinary

logger = logging.getLogger(__name__)

PROMPT_PLACEHOLDER = "{prompt}"


class CliAgentBinary:
    """A coding agent invoked as a subprocess.

    The prompt is substituted for a dedicated placeholder element rather than
    formatted into a string, so prompt content containing braces stays intact.
    """

    def __init__(self, name: str, argv_template: Sequence[str]) -> None:
        if PROMPT_PLACEHOLDER not in argv_template:
            raise ValueError(
                f"argv template for {name!r} must contain {PROMPT_PLACEHOLDER!r}"
            )
        self.name = name
        self._argv_template = tuple(argv_template)

    def run(self, prompt: str, workspace: Path, timeout_s: float) -> AgentRun:
        argv = [
            prompt if part == PROMPT_PLACEHOLDER else part
            for part in self._argv_template
        ]
        logger.info("invoking %s in %s", self.name, workspace)
        result = run_command(argv, cwd=workspace, timeout_s=timeout_s)
        return AgentRun(
            binary=self.name,
            exit_code=result.exit_code,
            output=result.output,
            duration_s=result.duration_s,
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
        output: str = "",
    ) -> None:
        self._effect = effect
        self._exit_code = exit_code
        self._output = output
        self.prompts: list[str] = []

    def run(self, prompt: str, workspace: Path, timeout_s: float) -> AgentRun:
        del timeout_s
        self.prompts.append(prompt)
        started = time.monotonic()
        if self._effect is not None:
            self._effect(workspace)
        return AgentRun(
            binary=self.name,
            exit_code=self._exit_code,
            output=self._output,
            duration_s=time.monotonic() - started,
        )


def claude_code(model: str | None = None) -> CliAgentBinary:
    """Claude Code in non-interactive mode."""
    argv = ["claude", "-p", PROMPT_PLACEHOLDER]
    if model is not None:
        argv.extend(["--model", model])
    return CliAgentBinary("claude-code", argv)


def opencode(model: str | None = None) -> CliAgentBinary:
    """OpenCode in non-interactive mode."""
    argv = ["opencode", "run", PROMPT_PLACEHOLDER, "--auto"]
    if model is not None:
        argv.extend(["--model", model])
    return CliAgentBinary("opencode", argv)


_FACTORIES: dict[str, Callable[[], AgentBinary]] = {
    "claude-code": claude_code,
    "opencode": opencode,
    "fake": FakeAgentBinary,
}


def available() -> tuple[str, ...]:
    return tuple(sorted(_FACTORIES))


def get_agent(name: str) -> AgentBinary:
    """Look up an agent binary by name."""
    try:
        factory = _FACTORIES[name]
    except KeyError:
        raise ValueError(
            f"unknown agent binary {name!r}; available: {', '.join(available())}"
        ) from None
    return factory()
