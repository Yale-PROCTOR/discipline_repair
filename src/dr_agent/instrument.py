from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from dr_agent.command import run_command
from dr_agent.models import InstrumentationReport, Occurrence

logger = logging.getLogger(__name__)


class InstrumentationError(RuntimeError):
    """The instrumentation tool could not be run or its output made no sense."""


def parse_report(payload: Any) -> InstrumentationReport:
    """Build a report from decoded JSON.

    Accepts either a bare list of occurrences or an object containing one.  When
    the containing key is not the expected `occurrences`, the first list-valued
    entry is used, so a rename upstream does not break us outright.
    """
    raw: dict[str, Any] | None = None
    entries: Any

    if isinstance(payload, list):
        entries = payload
    elif isinstance(payload, dict):
        raw = payload
        if isinstance(payload.get("occurrences"), list):
            entries = payload["occurrences"]
        else:
            entries = next(
                (value for value in payload.values() if isinstance(value, list)), None
            )
            if entries is None:
                raise InstrumentationError(
                    f"no occurrence list in report keys: {sorted(payload)}"
                )
            logger.warning("report has no 'occurrences' key; using a list-valued field")
    else:
        raise InstrumentationError(f"unsupported report payload: {type(payload)!r}")

    return InstrumentationReport(
        occurrences=tuple(Occurrence.model_validate(entry) for entry in entries),
        raw=raw,
    )


def load_report(path: Path) -> InstrumentationReport:
    """Read a report from a JSON file."""
    return parse_report(json.loads(path.read_text()))


class ReplayInstrumentation:
    """Replays a scripted sequence of reports.

    Each call advances through `reports`; the final entry is returned for every
    subsequent call.  A single-element sequence therefore models "nothing changed",
    which is exactly what an ineffective repair should look like.
    """

    name = "replay"

    def __init__(self, reports: Sequence[InstrumentationReport]) -> None:
        if not reports:
            raise ValueError("ReplayInstrumentation needs at least one report")
        self._reports = tuple(reports)
        self._calls = 0

    @classmethod
    def from_files(cls, paths: Sequence[Path]) -> ReplayInstrumentation:
        return cls([load_report(path) for path in paths])

    @property
    def calls(self) -> int:
        return self._calls

    def report(self, project: Path) -> InstrumentationReport:
        index = min(self._calls, len(self._reports) - 1)
        self._calls += 1
        logger.debug("replaying report %d for %s", index, project)
        return self._reports[index]


class CliInstrumentation:
    """Invokes the external instrumentation CLI.

    Unimplemented in the sense that the tool does not exist yet: the invocation
    shape below is a placeholder, and `argv_template` exists so it can be corrected
    from configuration once the real contract is known, without touching callers.
    """

    name = "cli"

    def __init__(
        self,
        argv_template: Sequence[str] = ("dr-instrument", "--json", "{project}"),
        *,
        timeout_s: float = 900.0,
    ) -> None:
        self._argv_template = tuple(argv_template)
        self._timeout_s = timeout_s

    def report(self, project: Path) -> InstrumentationReport:
        argv = [
            str(project) if part == "{project}" else part
            for part in self._argv_template
        ]
        result = run_command(argv, cwd=project, timeout_s=self._timeout_s)
        if not result.ok:
            raise InstrumentationError(
                f"instrumentation failed (exit {result.exit_code}): {result.output}"
            )
        try:
            payload = json.loads(result.stdout)
        except json.JSONDecodeError as error:
            raise InstrumentationError(
                f"instrumentation emitted invalid JSON: {error}"
            ) from error
        return parse_report(payload)
