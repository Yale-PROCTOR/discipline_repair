"""Tests for `run_command`, with real child processes of this interpreter."""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

from dr_agent.command import run_command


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
