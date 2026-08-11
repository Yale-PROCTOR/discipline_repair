"""Evidence written for one run, under `<workspace>/.dr_agent`."""

from __future__ import annotations

import logging
import os
import re
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TextIO

from pydantic import BaseModel

logger = logging.getLogger(__name__)

ARTIFACT_DIR = ".dr_agent"
LOG_NAME = "log.err"
DEFAULT_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s:%(lineno)d | %(message)s"

_UNSAFE = re.compile(r"[^A-Za-z0-9]+")


def setup_logging(
    level: int | str = logging.INFO,
    stream: TextIO | None = None,
    fmt: str = DEFAULT_LOG_FORMAT,
    *,
    force: bool = True,
) -> None:
    """Configure Python logging with a standard format and destination."""
    logging.basicConfig(
        level=level,
        format=fmt,
        stream=stream,
        force=force,
    )


def iteration_slug(index: int, label: str) -> str:
    """A directory name for one iteration, ordered and filesystem-safe."""
    return f"{index:02d}-{_UNSAFE.sub('_', label).strip('_')}"


@contextmanager
def redirect_streams(path: Path) -> Iterator[None]:
    """Point this process's stdout and stderr at `path` until the block ends.

    Both levels are redirected because neither covers the other: duplicating the
    descriptors catches writes that bypass Python's stream objects, and rebinding
    `sys.stdout` catches writers holding a stream that is not backed by descriptor
    1 or 2.  Logging then needs no handler of its own, since its default one
    writes to stderr.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    sys.stdout.flush()
    sys.stderr.flush()
    saved_fds = os.dup(1), os.dup(2)
    saved_streams = sys.stdout, sys.stderr

    with path.open("a", encoding="utf-8", buffering=1) as sink:
        try:
            os.dup2(sink.fileno(), 1)
            os.dup2(sink.fileno(), 2)
            sys.stdout = sys.stderr = sink
            yield
        finally:
            sys.stdout, sys.stderr = saved_streams
            sink.flush()
            os.dup2(saved_fds[0], 1)
            os.dup2(saved_fds[1], 2)
            os.close(saved_fds[0])
            os.close(saved_fds[1])


class RunArtifacts:
    """The directory a run writes its evidence to."""

    def __init__(self, root: Path) -> None:
        self.root = root
        root.mkdir(parents=True, exist_ok=True)

    @property
    def log(self) -> Path:
        return self.root / LOG_NAME

    def path(self, relative: str) -> Path:
        """A path inside the directory, with its parents created."""
        target = self.root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        return target

    def write(self, relative: str, text: str) -> Path:
        target = self.path(relative)
        target.write_text(text, encoding="utf-8")
        return target

    def write_model(self, relative: str, model: BaseModel) -> Path:
        return self.write(relative, model.model_dump_json(indent=2))
