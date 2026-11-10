from __future__ import annotations

import logging
import os
import shlex
import signal
import subprocess
import tempfile
import time
from collections.abc import Mapping, Sequence
from contextlib import ExitStack, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import IO

logger = logging.getLogger(__name__)

_MISSING_EXECUTABLE_EXIT_CODE = 127
_TIMEOUT_EXIT_CODE = 124
_OUTPUT_TAIL = 2000
"""Characters of a failed command's output kept in its warning."""

_ARGV_ELISION = 120
# How long a timed-out command's group has, after SIGTERM, before it is killed.
_GRACE_S = 2.0


@dataclass(frozen=True)
class CommandResult:
    argv: tuple[str, ...]
    exit_code: int
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    duration_s: float = 0.0

    @property
    def ok(self) -> bool:
        return self.exit_code == 0

    @property
    def output(self) -> str:
        """stdout and stderr combined, in the order a terminal would show them."""
        return "\n".join(part for part in (self.stdout, self.stderr) if part)


def run_command(
    argv: Sequence[str],
    *,
    cwd: Path | None = None,
    timeout_s: float | None = None,
    env: Mapping[str, str] | None = None,
    stdout_path: Path | None = None,
) -> CommandResult:
    """Run a command to completion, never raising for an unhappy outcome.

    A missing executable and a timeout are ordinary results here rather than
    exceptions, because callers uniformly want to record them and carry on.

    The command runs in a process group of its own, and nothing it started
    outlives the call: on a timeout the whole group is asked to stop (`SIGTERM`),
    then killed after a short grace; once the command has ended, for whatever
    reason, including an exception here, what is left of the group is killed. A
    process that starts a session of its own escapes the group; only a cgroup
    (e.g. the systemd scope of the evaluation scripts) contains that.

    Its output goes to files rather than pipes, so a leftover still holding them
    open cannot keep us waiting. With `stdout_path`, stdout is written straight
    into that file as it goes, so it can be followed live and survives if we are
    killed; the result still carries it, read back once the process has ended.
    stdin is `/dev/null`: in a session of its own, the command has no terminal.
    """
    args = tuple(argv)
    started = time.monotonic()
    with ExitStack() as stack:
        stdout = stack.enter_context(
            stdout_path.open("w+", encoding="utf-8", errors="replace")
            if stdout_path is not None
            else _scratch()
        )
        stderr = stack.enter_context(_scratch())
        try:
            process = subprocess.Popen(  # noqa: S603 - argv is constructed, never shell
                args,
                cwd=cwd,
                stdin=subprocess.DEVNULL,
                stdout=stdout,
                stderr=stderr,
                env=dict(env) if env is not None else None,
                start_new_session=True,
            )
        except FileNotFoundError:
            logger.warning("executable not found: %s", args[0] if args else "<empty>")
            return CommandResult(
                argv=args,
                exit_code=_MISSING_EXECUTABLE_EXIT_CODE,
                stderr=f"executable not found: {args[0] if args else '<empty>'}",
                duration_s=time.monotonic() - started,
            )

        timed_out = False
        try:
            exit_code = process.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            logger.warning(
                "command timed out after %ss: %s", timeout_s, _describe(args)
            )
            timed_out = True
            exit_code = _TIMEOUT_EXIT_CODE
            _signal_group(process, signal.SIGTERM)
            with suppress(subprocess.TimeoutExpired):
                process.wait(timeout=_GRACE_S)
        finally:
            _signal_group(process, signal.SIGKILL)
            process.wait()

        result = CommandResult(
            argv=args,
            exit_code=exit_code,
            stdout=_read_back(stdout),
            stderr=_read_back(stderr),
            timed_out=timed_out,
            duration_s=time.monotonic() - started,
        )

    if not result.ok and not result.timed_out:
        logger.warning(
            "command exited %d after %.1fs: %s (cwd %s)%s",
            result.exit_code,
            result.duration_s,
            _describe(args),
            cwd or Path.cwd(),
            _tail(result.output),
        )
    return result


def _tail(output: str) -> str:
    """The end of a failed command's output, for its warning."""
    output = output.strip()
    if not output:
        return ""
    if len(output) > _OUTPUT_TAIL:
        output = "..." + output[-_OUTPUT_TAIL:]
    return "\n" + output


def _scratch() -> IO[str]:
    """An anonymous file for output we only read back."""
    return tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace")


def _read_back(stream: IO[str]) -> str:
    stream.seek(0)
    return stream.read()


def _signal_group(process: subprocess.Popen[bytes], signum: signal.Signals) -> None:
    """Signal every process of the command's group, the command included.

    The group keeps the command's pid as its id for as long as any member is
    alive, even once the command itself has ended and been reaped.
    """
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signum)


def _describe(argv: Sequence[str]) -> str:
    """Render argv so it can be pasted back into a shell.

    Long elements are elided: an agent invocation carries the whole prompt, which
    is kept as an artifact of its own.
    """
    return shlex.join(
        part if len(part) <= _ARGV_ELISION else f"{part[:_ARGV_ELISION]}..."
        for part in argv
    )
