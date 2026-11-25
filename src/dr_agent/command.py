from __future__ import annotations

import ctypes
import functools
import logging
import os
import shlex
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager, suppress
from contextvars import ContextVar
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
_PR_SET_CHILD_SUBREAPER = 36
# Rounds of killing what a command left behind: each round reaps one more level
# of a stray's descendants, which are re-parented here as their parents die.
_STRAY_ROUNDS = 16

_work_deadline: ContextVar[float | None] = ContextVar("work_deadline", default=None)


class TimeBudgetExceeded(Exception):
    """The stage must stop repair work and finalize its accepted output."""


@contextmanager
def limit_commands(deadline: float | None) -> Iterator[None]:
    token = _work_deadline.set(deadline)
    try:
        yield
    finally:
        _work_deadline.reset(token)


def remaining_work_time() -> float | None:
    deadline = _work_deadline.get()
    if deadline is None:
        return None
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeBudgetExceeded
    return remaining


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
    """Run a command to completion, or unwind when the stage budget runs out.

    A missing executable and a timeout are ordinary results here rather than
    exceptions, because callers uniformly want to record them and carry on.

    The command runs in a process group of its own, and nothing it started
    outlives the call: on a timeout the whole group is asked to stop (`SIGTERM`),
    then killed after a short grace; once the command has ended, for whatever
    reason, including an exception here, what is left of the group is killed. A
    process that starts a session of its own escapes the group (a coding agent's
    shell tool does): on Linux this process adopts such orphans, so they are
    found and killed too, with whatever they started; elsewhere only a cgroup
    contains them.

    Its output goes to files rather than pipes, so a leftover still holding them
    open cannot keep us waiting. With `stdout_path`, stdout is written straight
    into that file as it goes, so it can be followed live and survives if we are
    killed; the result still carries it, read back once the process has ended.
    stdin is `/dev/null`: in a session of its own, the command has no terminal.
    """
    args = tuple(argv)
    remaining_work_time()
    started = time.monotonic()
    with ExitStack() as stack:
        stdout = stack.enter_context(
            stdout_path.open("w+", encoding="utf-8", errors="replace")
            if stdout_path is not None
            else _scratch()
        )
        stderr = stack.enter_context(_scratch())
        adopting = _adopts_orphans()
        before = _children() if adopting else frozenset()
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
        budget_limited = False
        wait_timeout = timeout_s
        try:
            remaining = remaining_work_time()
            budget_limited = remaining is not None and (
                timeout_s is None or remaining <= timeout_s
            )
            wait_timeout = remaining if budget_limited else timeout_s
            exit_code = process.wait(timeout=wait_timeout)
        except subprocess.TimeoutExpired as error:
            logger.warning(
                "command timed out after %ss: %s", wait_timeout, _describe(args)
            )
            if budget_limited:
                raise TimeBudgetExceeded from error
            timed_out = True
            exit_code = _TIMEOUT_EXIT_CODE
            _signal_group(process, signal.SIGTERM)
            remaining = remaining_work_time()
            grace = _GRACE_S if remaining is None else min(_GRACE_S, remaining)
            with suppress(subprocess.TimeoutExpired):
                process.wait(timeout=grace)
        finally:
            _signal_group(process, signal.SIGKILL)
            process.wait()
            if adopting:
                _kill_strays(before, args)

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


@functools.cache
def _adopts_orphans() -> bool:
    """Make this process the reaper of its orphaned descendants, on Linux.

    A descendant that left the command's group and outlives its parent is then
    re-parented here rather than to init, where `_kill_strays` finds it.
    """
    if not sys.platform.startswith("linux"):
        return False
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        return libc.prctl(_PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) == 0
    except (OSError, AttributeError):
        return False


def _parents() -> dict[int, int]:
    """Every live process's parent, from `/proc`."""
    parents: dict[int, int] = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text()
        except OSError:  # ended while we looked
            continue
        # The command name may hold spaces and parentheses; the fields after it do not.
        parents[int(entry.name)] = int(stat.rsplit(")", 1)[1].split()[1])
    return parents


def _children() -> frozenset[int]:
    """This process's children."""
    me = os.getpid()
    return frozenset(pid for pid, parent in _parents().items() if parent == me)


def _kill_strays(before: frozenset[int], argv: Sequence[str]) -> None:
    """Kill the orphans a command left behind, and everything they started.

    Orphans are re-parented here, so they are the children this process has now
    and did not have before the command; whatever they started is found below
    them, and, as each dies, re-parented here to be reaped in the next round.
    """
    killed: set[int] = set()
    for _ in range(_STRAY_ROUNDS):
        parents = _parents()
        strays = {
            pid
            for pid, parent in parents.items()
            if parent == os.getpid() and pid not in before
        }
        if not strays:
            break
        doomed, frontier = set(strays), set(strays)
        while frontier:
            frontier = {pid for pid, parent in parents.items() if parent in frontier}
            frontier -= doomed
            doomed |= frontier
        for pid in doomed:
            with suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        for pid in strays:
            with suppress(ChildProcessError):
                os.waitpid(pid, 0)
        killed |= doomed
    if killed:
        logger.warning(
            "killed %d process(es) left behind by: %s", len(killed), _describe(argv)
        )


def _describe(argv: Sequence[str]) -> str:
    """Render argv so it can be pasted back into a shell.

    Long elements are elided: an agent invocation carries the whole prompt, which
    is kept as an artifact of its own.
    """
    return shlex.join(
        part if len(part) <= _ARGV_ELISION else f"{part[:_ARGV_ELISION]}..."
        for part in argv
    )
