"""Tests for `run_command`, with real child processes of this interpreter."""

from __future__ import annotations

import logging
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from dr_agent.command import TimeBudgetExceeded, limit_commands, run_command


def python(code: str) -> list[str]:
    return [sys.executable, "-c", code]


class TestStreamingStdout:
    def test_stdout_lands_in_the_file_and_the_result(self, tmp_path: Path) -> None:
        transcript = tmp_path / "out.jsonl"
        result = run_command(
            python("print('{\"a\": 1}'); print('{\"b\": 2}')"), stdout_path=transcript
        )
        assert result.ok
        assert transcript.read_text() == '{"a": 1}\n{"b": 2}\n'
        assert result.stdout == transcript.read_text()

    def test_the_file_grows_while_the_process_runs(self, tmp_path: Path) -> None:
        """What makes `tail -f` work: nothing waits for the process to end."""
        transcript, go = tmp_path / "out.jsonl", tmp_path / "go"
        code = (
            "import pathlib, sys, time\n"
            "print('first', flush=True)\n"
            f"while not pathlib.Path({str(go)!r}).exists(): time.sleep(0.01)\n"
            "print('second')\n"
        )
        worker = threading.Thread(
            target=run_command,
            args=(python(code),),
            kwargs={"stdout_path": transcript, "timeout_s": 10},
        )
        worker.start()
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and (
            not transcript.exists() or "first" not in transcript.read_text()
        ):
            time.sleep(0.01)
        assert transcript.read_text() == "first\n"
        go.touch()
        worker.join()
        assert transcript.read_text() == "first\nsecond\n"

    def test_a_timeout_keeps_what_was_written(self, tmp_path: Path) -> None:
        transcript = tmp_path / "out.jsonl"
        result = run_command(
            python("import time; print('partial', flush=True); time.sleep(30)"),
            stdout_path=transcript,
            timeout_s=1,
        )
        assert result.timed_out
        assert result.stdout == "partial\n"
        assert transcript.read_text() == "partial\n"

    def test_stderr_stays_out_of_the_file(self, tmp_path: Path) -> None:
        transcript = tmp_path / "out.jsonl"
        result = run_command(
            python("import sys; print('out'); print('err', file=sys.stderr)"),
            stdout_path=transcript,
        )
        assert transcript.read_text() == "out\n"
        assert result.stderr == "err\n"

    def test_a_missing_executable_leaves_an_empty_file(self, tmp_path: Path) -> None:
        transcript = tmp_path / "out.jsonl"
        result = run_command(["dr-agent-no-such-binary"], stdout_path=transcript)
        assert result.exit_code == 127
        assert result.stdout == ""
        assert transcript.read_text() == ""


def test_without_a_file_stdout_is_captured() -> None:
    code = "import sys; print('out'); print('err', file=sys.stderr)"
    result = run_command(python(code))
    assert result.stdout == "out\n"
    assert result.stderr == "err\n"


def test_stdin_is_empty() -> None:
    result = run_command(python("import sys; print(repr(sys.stdin.read()))"))
    assert result.stdout == "''\n"


SLEEPER = "[sys.executable, '-c', 'import time; time.sleep(60)']"


def spawning(pid_file: Path, then: str, *, session: bool = False) -> list[str]:
    """A command that starts a long-lived grandchild, records its pid, then `then`.

    With `session`, the grandchild starts a session of its own, as a coding agent's
    shell tool does, which takes it out of the command's process group.
    """
    return python(
        "import pathlib, subprocess, sys\n"
        f"grandchild = subprocess.Popen({SLEEPER}, start_new_session={session})\n"
        f"pathlib.Path({str(pid_file)!r}).write_text(str(grandchild.pid))\n"
        f"{then}\n"
    )


def gone(pid: int, within_s: float = 5.0) -> bool:
    """Whether `pid` ends (or is left a zombie) within `within_s`."""
    deadline = time.monotonic() + within_s
    while time.monotonic() < deadline:
        try:
            state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        except (FileNotFoundError, ProcessLookupError):  # gone, even mid-read
            return True
        if state in ("Z", "X"):
            return True
        time.sleep(0.05)
    return False


class TestTheProcessGroup:
    """Nothing a command starts outlives `run_command`."""

    def test_a_timeout_takes_the_grandchildren_too(self, tmp_path: Path) -> None:
        pid_file = tmp_path / "grandchild.pid"
        result = run_command(
            spawning(pid_file, then="import time; time.sleep(60)"), timeout_s=1
        )
        assert result.timed_out
        assert gone(int(pid_file.read_text()))

    def test_the_stage_budget_interrupts_the_command_and_its_children(
        self, tmp_path: Path
    ) -> None:
        pid_file = tmp_path / "grandchild.pid"
        with limit_commands(time.monotonic() + 1), pytest.raises(TimeBudgetExceeded):
            run_command(
                spawning(pid_file, then="import time; time.sleep(60)"), timeout_s=30
            )
        assert gone(int(pid_file.read_text()))
        assert run_command(python("print('done')")).ok

    def test_a_leftover_neither_delays_the_result_nor_survives(
        self, tmp_path: Path
    ) -> None:
        """The grandchild still holds stdout and stderr when the command exits."""
        pid_file = tmp_path / "grandchild.pid"
        started = time.monotonic()
        result = run_command(spawning(pid_file, then="print('done')"), timeout_s=30)
        assert time.monotonic() - started < 10
        assert result.ok
        assert not result.timed_out
        assert result.stdout == "done\n"
        assert gone(int(pid_file.read_text()))

    def test_a_timed_out_command_gets_to_finish_its_output(self) -> None:
        """SIGTERM comes first, with a grace before SIGKILL."""
        code = (
            "import signal, sys, time\n"
            "def stop(*_):\n"
            "    print('flushed on SIGTERM', flush=True)\n"
            "    sys.exit(0)\n"
            "signal.signal(signal.SIGTERM, stop)\n"
            "print('ready', flush=True)\n"
            "time.sleep(60)\n"
        )
        result = run_command(python(code), timeout_s=1)
        assert result.timed_out
        assert result.stdout == "ready\nflushed on SIGTERM\n"

    def test_a_grandchild_in_a_session_of_its_own_does_not_survive(
        self, tmp_path: Path
    ) -> None:
        pid_file = tmp_path / "grandchild.pid"
        result = run_command(
            spawning(pid_file, then="print('done')", session=True), timeout_s=30
        )
        assert result.ok
        assert gone(int(pid_file.read_text()))

    def test_nor_does_what_it_started(self, tmp_path: Path) -> None:
        """A shell in a session of its own, still running a check of its own."""
        pid_file = tmp_path / "great-grandchild.pid"
        shell = (
            "import pathlib, subprocess, sys, time\n"
            f"check = subprocess.Popen({SLEEPER})\n"
            f"pathlib.Path({str(pid_file)!r}).write_text(str(check.pid))\n"
            "time.sleep(60)\n"
        )
        code = (
            "import pathlib, subprocess, sys, time\n"
            f"subprocess.Popen([sys.executable, '-c', {shell!r}], "
            "start_new_session=True)\n"
            f"while not pathlib.Path({str(pid_file)!r}).exists(): time.sleep(0.01)\n"
            "time.sleep(60)\n"
        )
        result = run_command(python(code), timeout_s=3)
        assert result.timed_out
        assert gone(int(pid_file.read_text()))

    def test_the_callers_own_children_are_left_alone(self, tmp_path: Path) -> None:
        own = subprocess.Popen(python("import time; time.sleep(60)"))
        try:
            pid_file = tmp_path / "grandchild.pid"
            run_command(spawning(pid_file, then="pass", session=True), timeout_s=30)
            assert gone(int(pid_file.read_text()))
            assert own.poll() is None
        finally:
            own.kill()
            own.wait()

    def test_a_command_ignoring_sigterm_is_killed(self) -> None:
        code = (
            "import signal, time\n"
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            "time.sleep(60)\n"
        )
        started = time.monotonic()
        result = run_command(python(code), timeout_s=1)
        assert result.timed_out
        assert time.monotonic() - started < 10


class TestLogging:
    """Quiet when a command succeeds; a warning when it does not."""

    def test_a_success_logs_nothing(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.DEBUG, logger="dr_agent.command"):
            assert run_command(python("print('fine')")).ok
        assert caplog.records == []

    def test_a_failure_warns_with_the_command_and_its_output(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        code = "import sys; print('x' * 5000); sys.exit('boom')"
        with caplog.at_level(logging.DEBUG, logger="dr_agent.command"):
            assert not run_command(python(code)).ok
        [record] = caplog.records
        assert record.levelno == logging.WARNING
        message = record.getMessage()
        assert message.startswith("command exited 1 after ")
        assert message.endswith("boom")
        assert "..." in message
        assert len(message) < 3000

    def test_what_is_left_behind_is_reported(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        pid_file = tmp_path / "grandchild.pid"
        with caplog.at_level(logging.DEBUG, logger="dr_agent.command"):
            assert run_command(spawning(pid_file, then="pass", session=True)).ok
        [record] = caplog.records
        assert record.getMessage().startswith("killed 1 process(es) left behind by: ")

    def test_a_timeout_warns_once(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.DEBUG, logger="dr_agent.command"):
            run_command(python("import time; time.sleep(10)"), timeout_s=0.2)
        assert [r.levelno for r in caplog.records] == [logging.WARNING]
        assert "timed out" in caplog.records[0].getMessage()
