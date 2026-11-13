from __future__ import annotations

import json
import logging
import lzma
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TextIO, override

from pydantic import ValidationError

from dr_agent.models import ConcealedSite, InstrumentationReport
from dr_agent.tools.base import Instrumentation, Occurrence

logger = logging.getLogger(__name__)

KEPT_LOG_SUFFIX = ".xz"
# Preset 1 is enough: the logs repeat whole lines (backtraces included), which lzma's
# window finds at any preset; 200 MB of a PQCgenKAT log shrank 5000x in 1.7 s.
_KEPT_LOG_PRESET = 1


class InstrumentationError(RuntimeError):
    """The instrumentation tool could not be run or its output made no sense."""


def parse_report(
    payload: Any, occurrence: type[Occurrence] = Occurrence
) -> InstrumentationReport:
    """Build a report from decoded JSON.

    Accepts either a bare list of occurrences or an object containing one.  When
    the containing key is not the expected `occurrences`, the first list-valued
    entry is used, so a rename upstream does not break us outright.  Each entry is
    read as `occurrence`, the tool's own class, so what only it knows (an AXM
    site's causes) survives a replay; an entry it rejects is kept as a plain
    `Occurrence`.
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

    concealed = raw.get("concealed") if raw is not None else None
    return InstrumentationReport(
        occurrences=tuple(_occurrence(entry, occurrence) for entry in entries),
        concealed=tuple(
            ConcealedSite.model_validate(site)
            for site in (concealed if isinstance(concealed, list) else ())
        ),
        raw=raw,
    )


def keep_log(log: Path, into: Path) -> Path:
    """Store a finished analyzer log in `into`, lzma-compressed, and remove `log`.

    Lossless.  The runtimes log a line per dynamic hit, with its backtrace, and the
    lines repeat: 2.97 GB of a PQCgenKAT log are 977,183 lines but 12 distinct
    ones.  Compressed under a temporary name, so that an interrupted run never
    leaves a truncated file that looks complete.
    """
    kept = into / (log.name + KEPT_LOG_SUFFIX)
    partial = kept.with_name(kept.name + ".partial")
    with (
        log.open("rb") as source,
        lzma.open(partial, "wb", preset=_KEPT_LOG_PRESET) as target,
    ):
        shutil.copyfileobj(source, target, 1 << 20)
    partial.replace(kept)
    log.unlink()
    return kept


def calls_kept(artifacts: Path | None) -> int:
    """How many calls an analyzer already kept in `artifacts`, one numbered
    directory each: a resumed run numbers its own after them."""
    if artifacts is None or not artifacts.is_dir():
        return 0
    return max(
        (int(path.name) for path in artifacts.iterdir() if path.name.isdigit()),
        default=0,
    )


def open_log(path: Path) -> TextIO:
    """Open an analyzer log to read line by line, kept (`.xz`) or as written."""
    if path.suffix == KEPT_LOG_SUFFIX:
        return lzma.open(path, "rt", encoding="utf-8", errors="replace")
    return path.open(encoding="utf-8", errors="replace")


def _occurrence(entry: Any, kind: type[Occurrence]) -> Occurrence:
    if kind is Occurrence:
        return Occurrence.model_validate(entry)
    try:
        return kind.model_validate(entry)
    except ValidationError as exc:
        logger.warning("not a %s, kept as a plain site: %s", kind.__name__, exc)
        return Occurrence.model_validate(entry)


def load_report(
    path: Path, occurrence: type[Occurrence] = Occurrence
) -> InstrumentationReport:
    """Read a report from a JSON file."""
    return parse_report(json.loads(path.read_text()), occurrence)


class ReplayInstrumentation(Instrumentation):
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
    def from_files(
        cls, paths: Sequence[Path], occurrence: type[Occurrence] = Occurrence
    ) -> ReplayInstrumentation:
        """`occurrence` is the class of the tool the reports are from."""
        return cls([load_report(path, occurrence) for path in paths])

    @property
    def calls(self) -> int:
        return self._calls

    @override
    def report(self, project: Path) -> InstrumentationReport:
        index = min(self._calls, len(self._reports) - 1)
        self._calls += 1
        logger.debug("replaying report %d for %s", index, project)
        return self._reports[index]
