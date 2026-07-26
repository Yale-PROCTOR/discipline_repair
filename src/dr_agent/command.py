from __future__ import annotations

import logging
import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

_MISSING_EXECUTABLE_EXIT_CODE = 127
_TIMEOUT_EXIT_CODE = 124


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
) -> CommandResult:
    """Run a command to completion, never raising for an unhappy outcome.

    A missing executable and a timeout are ordinary results here rather than
    exceptions, because callers uniformly want to record them and carry on.
    """
    args = tuple(argv)
    started = time.monotonic()

    try:
        completed = subprocess.run(  # noqa: S603 - argv is constructed, never shell
            args,
            cwd=cwd,
            capture_output=True,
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
        return CommandResult(
            argv=args,
            exit_code=_TIMEOUT_EXIT_CODE,
            stdout=_decode(expired.stdout),
            stderr=_decode(expired.stderr),
            timed_out=True,
            duration_s=time.monotonic() - started,
        )

    return CommandResult(
        argv=args,
        exit_code=completed.returncode,
        stdout=completed.stdout or "",
        stderr=completed.stderr or "",
        duration_s=time.monotonic() - started,
    )


def _decode(stream: str | bytes | None) -> str:
    if stream is None:
        return ""
    if isinstance(stream, bytes):
        return stream.decode(errors="replace")
    return stream
