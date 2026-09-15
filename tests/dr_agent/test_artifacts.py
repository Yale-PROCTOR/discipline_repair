from __future__ import annotations

import json
import logging
import os
import sys
import traceback
from pathlib import Path

from dr_agent.artifacts import (
    LOG_NAME,
    RunArtifacts,
    iteration_slug,
    redirect_streams,
    setup_logging,
)
from dr_agent.config import RunConfig


class TestRedirect:
    """One sink for the whole process, taken at the descriptor level.

    Rebinding `sys.stdout` would leave anything that writes to a descriptor
    directly -- a traceback, a warning -- going somewhere else.
    """

    def test_every_kind_of_write_lands_in_the_file(self, tmp_path: Path) -> None:
        log = tmp_path / LOG_NAME
        with redirect_streams(log):
            print("through stdout")
            print("through stderr", file=sys.stderr)
            os.write(2, b"straight to the descriptor\n")

        text = log.read_text()
        assert "through stdout" in text
        assert "through stderr" in text
        assert "straight to the descriptor" in text

    def test_logging_needs_no_handler_of_its_own(self, tmp_path: Path) -> None:
        """The default handler writes to stderr, so it must be built inside.

        A handler constructed beforehand holds the stream stdout had then, which
        the redirect cannot reach if it is not descriptor-backed.
        """
        log = tmp_path / LOG_NAME
        probe = logging.getLogger("dr_agent.probe")
        probe.setLevel(logging.DEBUG)
        with redirect_streams(log):
            handler = logging.StreamHandler()
            probe.addHandler(handler)
            try:
                probe.debug("a detail worth keeping")
            finally:
                probe.removeHandler(handler)

        assert "a detail worth keeping" in log.read_text()

    def test_setup_logging_configures_formatter_and_level(self, tmp_path: Path) -> None:
        log = tmp_path / LOG_NAME
        probe = logging.getLogger("dr_agent.test_setup")
        with redirect_streams(log):
            setup_logging(level=logging.DEBUG)
            probe.debug("setup logging probe message")

        text = log.read_text()
        assert "setup logging probe message" in text
        assert "DEBUG" in text

    def test_a_traceback_is_kept(self, tmp_path: Path) -> None:
        """Tracebacks go to stderr without passing through logging."""
        log = tmp_path / LOG_NAME
        with redirect_streams(log):
            try:
                raise RuntimeError("the failure worth keeping")
            except RuntimeError:
                traceback.print_exc()

        assert "the failure worth keeping" in log.read_text()

    def test_the_streams_come_back(self, tmp_path: Path) -> None:
        log = tmp_path / LOG_NAME
        with redirect_streams(log):
            print("during the run")
        print("after the run")
        sys.stdout.flush()

        text = log.read_text()
        assert "during the run" in text
        assert "after the run" not in text

    def test_a_second_run_does_not_lose_the_first(self, tmp_path: Path) -> None:
        log = tmp_path / LOG_NAME
        with redirect_streams(log):
            print("first run")
        with redirect_streams(log):
            print("second run")

        assert "first run" in log.read_text()


class TestPaths:
    def test_nested_parents_are_created(self, tmp_path: Path) -> None:
        artifacts = RunArtifacts(tmp_path / "run")
        assert artifacts.write("iterations/01-a/prompt.md", "hello").read_text() == (
            "hello"
        )

    def test_log_path(self, tmp_path: Path) -> None:
        artifacts = RunArtifacts(tmp_path / "run")
        assert artifacts.log == tmp_path / "run" / "dr-agent.log"

    def test_a_model_is_written_as_readable_json(self, tmp_path: Path) -> None:
        config = RunConfig(rust_project=Path("in"), output=Path("out"))
        artifacts = RunArtifacts(tmp_path / "run")
        target = artifacts.write_model("config.json", config)
        assert json.loads(target.read_text())["max_attempts_per_target"] == 2


class TestIterationSlug:
    def test_slugs_sort_in_iteration_order(self) -> None:
        labels = [iteration_slug(i, "src/lib.rs::f") for i in (2, 10, 1)]
        assert sorted(labels)[0].startswith("01-")

    def test_path_separators_do_not_become_directories(self) -> None:
        assert "/" not in iteration_slug(1, "src/lib.rs::cp_inflate")
