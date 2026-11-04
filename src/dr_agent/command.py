from __future__ import annotations

import logging
import shlex
import subprocess
import time
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

_MISSING_EXECUTABLE_EXIT_CODE = 127
_TIMEOUT_EXIT_CODE = 124
_ARGV_ELISION = 120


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

    With `stdout_path`, the process writes its stdout straight into that file as
    it goes, so it can be followed live and survives if we are killed; the result
    still carries it, read back once the process has ended.
    """
    args = tuple(argv)
    started = time.monotonic()
    logger.debug("running %s (cwd %s)", _describe(args), cwd or Path.cwd())

    with ExitStack() as stack:
        sink = (
            stack.enter_context(stdout_path.open("w", encoding="utf-8"))
            if stdout_path is not None
            else subprocess.PIPE
        )
        try:
            completed = subprocess.run(  # noqa: S603 - argv is constructed, never shell
                args,
                cwd=cwd,
                stdout=sink,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout_s,
                env=dict(env) if env is not None else None,
                check=False,
            )
        except FileNotFoundError:
            logger.warning("executable not found: %s", args[0] if args else "<empty>")
            return CommandResult(
                argv=args,
                exit_code=_MISSING_EXECUTABLE_EXIT_CODE,
                stderr=f"executable not found: {args[0] if args else '<empty>'}",
                duration_s=time.monotonic() - started,
            )
        except subprocess.TimeoutExpired as expired:
            logger.warning("command timed out after %ss: %s", timeout_s, args)
            stack.close()
            return CommandResult(
                argv=args,
                exit_code=_TIMEOUT_EXIT_CODE,
                stdout=_streamed(stdout_path, expired.stdout),
                stderr=_decode(expired.stderr),
                timed_out=True,
                duration_s=time.monotonic() - started,
            )

    result = CommandResult(
        argv=args,
        exit_code=completed.returncode,
        stdout=_streamed(stdout_path, completed.stdout),
        stderr=completed.stderr or "",
        duration_s=time.monotonic() - started,
    )
    logger.debug("%s exited %d in %.1fs", args[0], result.exit_code, result.duration_s)
    if not result.ok and result.output:
        logger.debug("%s said:\n%s", args[0], result.output)
    return result


def _describe(argv: Sequence[str]) -> str:
    """Render argv so it can be pasted back into a shell.

    Long elements are elided: an agent invocation carries the whole prompt, which
    is kept as an artifact of its own.
    """
    return shlex.join(
        part if len(part) <= _ARGV_ELISION else f"{part[:_ARGV_ELISION]}..."
        for part in argv
    )


def _streamed(stdout_path: Path | None, captured: str | bytes | None) -> str:
    """The process's stdout, from its file when it was streamed to one."""
    if stdout_path is None:
        return _decode(captured)
    return stdout_path.read_text(encoding="utf-8", errors="replace")


def _decode(stream: str | bytes | None) -> str:
    if stream is None:
        return ""
    if isinstance(stream, bytes):
        return stream.decode(errors="replace")
    return stream
