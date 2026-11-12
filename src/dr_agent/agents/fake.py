from __future__ import annotations

import inspect
import time
from collections.abc import Callable
from pathlib import Path
from typing import override

from dr_agent.agents.base import BaseAgentBinary
from dr_agent.agents.opencode import OpenCodeAgent
from dr_agent.models import AgentMetrics, AgentRun


class FakeAgentBinary(BaseAgentBinary):
    """An agent stand-in for tests and for exercising the wiring.

    `effect` (or `action`) receives the workspace (and optionally the prompt)
    and may mutate it, standing in for whatever edits a real agent would make.
    The default does nothing, which the gate rejects for resolving no occurrences.
    """

    def __init__(
        self,
        effect: Callable[..., None] | None = None,
        *,
        action: Callable[..., None] | None = None,
        exit_code: int = 0,
        timed_out: bool = False,
        stdout: str = "",
        metrics: AgentMetrics | None = None,
    ) -> None:
        self._effect = effect if effect is not None else action
        self._exit_code = exit_code
        self._timed_out = timed_out
        self._stdout = stdout
        self._metrics = metrics
        self.prompts: list[str] = []
        self.invocations: list[tuple[Path, str]] = []

    name: str = "fake"

    @override
    def build_command(
        self,
        workspace_dir: Path,
        prompt_file: Path,
    ) -> list[str]:
        del workspace_dir
        return ["fake-agent", str(prompt_file)]

    @override
    def parse_trajectory(self, stdout: str) -> tuple[str, AgentMetrics]:
        if self._metrics is not None:
            return stdout, self._metrics
        return OpenCodeAgent.parse_opencode_trajectory(stdout)

    @override
    def summarise_events(self, stdout: str) -> str:
        del stdout
        return ""

    @override
    def run(
        self,
        prompt: str,
        workspace: Path,
        timeout_s: float,
        *,
        transcript: Path | None = None,
    ) -> AgentRun:
        del timeout_s
        if transcript is not None:
            transcript.write_text(self._stdout, encoding="utf-8")
        self.prompts.append(prompt)
        self.invocations.append((workspace, prompt))
        started = time.monotonic()
        if self._effect is not None:
            sig = inspect.signature(self._effect)
            if len(sig.parameters) >= 2:
                self._effect(workspace, prompt)
            else:
                self._effect(workspace)
        rendered_log, metrics = self.parse_trajectory(self._stdout)
        duration_s = time.monotonic() - started
        if not metrics.duration_s:
            metrics = metrics.model_copy(update={"duration_s": duration_s})
        return AgentRun(
            binary=self.name,
            exit_code=self._exit_code,
            timed_out=self._timed_out,
            stdout=self._stdout,
            duration_s=duration_s,
            rendered_log=rendered_log,
            metrics=metrics,
        )
