from __future__ import annotations

import abc
import logging
import re
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any, override

from dr_agent import command
from dr_agent.models import AgentMetrics, AgentRun
from dr_agent.prompts import PROMPT_FILE

logger = logging.getLogger(__name__)

_ANSI = re.compile(r"\x1b\[[0-9;]*m")

PROMPT_PLACEHOLDER = "{prompt}"
WORKSPACE_PLACEHOLDER = "{workspace}"


def _describe_command(cmd: Sequence[str], max_len: int = 80) -> str:
    """Render argv eliding long prompt arguments for concise logging."""
    parts: list[str] = []
    for arg in cmd:
        if "\n" in arg or len(arg) > max_len:
            parts.append(f"<{len(arg)} chars>")
        else:
            parts.append(arg)
    return " ".join(parts)


class AgentBinary(abc.ABC):
    """A coding agent binary driven non-interactively."""

    name: str

    workspace_files: tuple[str, ...] = ()
    """Paths, relative to the workspace, that `setup_workspace` writes there.  The
    agent may not change them; `teardown_workspace` removes them."""

    @abc.abstractmethod
    def run(
        self,
        prompt: str,
        workspace: Path,
        timeout_s: float,
        *,
        transcript: Path | None = None,
    ) -> AgentRun:
        """Invoke the agent against `workspace` and return the completed run.

        With `transcript`, the agent's stdout is written there as it arrives.
        """

    def setup_workspace(self, workspace_dir: Path) -> None:
        """Hook for agent-specific workspace configuration (e.g. sandbox configs)."""
        del workspace_dir

    def teardown_workspace(self, workspace_dir: Path) -> None:
        """Hook for agent-specific workspace teardown upon run finalization."""
        del workspace_dir


class BaseAgentBinary(AgentBinary):
    """Abstract base class for coding agents managing prompt lifecycle."""

    name: str

    def get_environment(self, workspace_dir: Path) -> dict[str, str] | None:
        """Hook for agent-specific process environment variables."""
        del workspace_dir
        return None

    @abc.abstractmethod
    def build_command(
        self,
        workspace_dir: Path,
        prompt_file: Path,
    ) -> list[str]:
        """Construct the CLI argument list for invocation."""

    @abc.abstractmethod
    def parse_trajectory(self, stdout: str) -> tuple[str, AgentMetrics]:
        """Parse raw agent output into a human-readable log and telemetry."""

    @abc.abstractmethod
    def summarise_events(self, stdout: str) -> str:
        """Condense event stream into a one-line summary."""

    @override
    def run(
        self,
        prompt: str,
        workspace: Path,
        timeout_s: float,
        *,
        transcript: Path | None = None,
    ) -> AgentRun:
        """Write prompt to workspace file, configure environment, and run agent."""
        self.setup_workspace(workspace)
        env = self.get_environment(workspace)
        prompt_file = workspace / PROMPT_FILE
        prompt_file.parent.mkdir(exist_ok=True)
        try:
            prompt_file.write_text(prompt, encoding="utf-8")
            cmd = self.build_command(workspace, prompt_file)
            logger.info(
                "Executing %s agent in %s: %s",
                self.name,
                workspace,
                _describe_command(cmd),
            )
            result = command.run_command(
                cmd,
                cwd=workspace,
                env=env,
                timeout_s=timeout_s,
                stdout_path=transcript,
            )
            summary = self.summarise_events(result.output)
            if summary:
                logger.info("%s: %s", self.name, summary)
            rendered_log, metrics = self.parse_trajectory(result.stdout)
            updates: dict[str, Any] = {}
            if not metrics.duration_s:
                updates["duration_s"] = result.duration_s
            if not result.ok:
                err_msg = (
                    f"Timeout after {timeout_s}s"
                    if result.timed_out
                    else f"Exit code {result.exit_code}"
                )
                updates["agent_process_success"] = False
                if not metrics.error_message:
                    updates["error_message"] = err_msg
            if updates:
                metrics = metrics.model_copy(update=updates)

            return AgentRun(
                binary=self.name,
                exit_code=result.exit_code,
                timed_out=result.timed_out,
                stdout=result.stdout,
                stderr=result.stderr,
                duration_s=result.duration_s,
                rendered_log=rendered_log,
                metrics=metrics,
            )
        finally:
            prompt_file.unlink(missing_ok=True)
            with suppress(OSError):
                prompt_file.parent.rmdir()  # unless the loop's files are in it


class CliAgentBinary(BaseAgentBinary):
    """A coding agent invoked as a subprocess with direct argv substitution.

    Kept for backwards compatibility and testing arbitrary command lines.
    """

    def __init__(self, name: str, argv_template: Sequence[str]) -> None:
        if PROMPT_PLACEHOLDER not in argv_template:
            raise ValueError(
                f"argv template for {name!r} must contain {PROMPT_PLACEHOLDER!r}"
            )
        self.name = name
        self._argv_template = tuple(argv_template)

    @override
    def build_command(
        self,
        workspace_dir: Path,
        prompt_file: Path,
    ) -> list[str]:
        del prompt_file
        substitutions = {
            WORKSPACE_PLACEHOLDER: str(workspace_dir),
        }
        return [substitutions.get(part, part) for part in self._argv_template]

    @override
    def parse_trajectory(self, stdout: str) -> tuple[str, AgentMetrics]:
        return stdout, AgentMetrics()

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
        substitutions = {
            PROMPT_PLACEHOLDER: prompt,
            WORKSPACE_PLACEHOLDER: str(workspace),
        }
        argv = [substitutions.get(part, part) for part in self._argv_template]
        logger.info("invoking %s in %s", self.name, workspace)
        result = command.run_command(
            argv, cwd=workspace, timeout_s=timeout_s, stdout_path=transcript
        )
        summary = self.summarise_events(result.output)
        if summary:
            logger.info("%s: %s", self.name, summary)
        rendered_log, metrics = self.parse_trajectory(result.stdout)
        if not metrics.duration_s:
            metrics = metrics.model_copy(update={"duration_s": result.duration_s})
        return AgentRun(
            binary=self.name,
            exit_code=result.exit_code,
            timed_out=result.timed_out,
            stdout=result.stdout,
            stderr=result.stderr,
            duration_s=result.duration_s,
            rendered_log=rendered_log,
            metrics=metrics,
        )
