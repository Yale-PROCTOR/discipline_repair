"""The sites of a report as the agent sees them: one JSON document, whatever shows it.

The prompt's site list, the check's output and a retry's view of the rejected
attempt are all this document, for the whole project: the gate counts every site,
so every view the agent gets does too.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dr_agent.models import ConcealedSite, InstrumentationReport, RepairTarget
from dr_agent.tools.base import Occurrence, normalise_path


def site_document(
    report: InstrumentationReport,
    *,
    observed: str,
    target: RepairTarget | None = None,
) -> dict[str, Any]:
    """`observed` says when the sites were seen; `target` names the attempt's
    target and its sites among them, without filtering the others out.

    The short parts come first and `sites` last, so a reader that takes only the
    top of the file still gets the target, the count and the cause index."""
    sites = sorted(report.occurrences, key=position)
    document: dict[str, Any] = {"observed": observed}
    if target is not None:
        document["target"] = _target(target)
    document["count"] = len(sites)
    causes = cause_index(sites)
    if causes:
        document["causes"] = causes
    if report.concealed:
        document["hidden"] = [site.record() for site in report.concealed]
    document["sites"] = [site.record() for site in sites]
    return document


def render(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=2) + "\n"


def _target(target: RepairTarget) -> dict[str, Any]:
    named: dict[str, Any] = {}
    if target.causes:
        named["causes"] = list(target.names or target.causes)
    named["file"] = normalise_path(target.file)
    if target.function is not None:
        named["function"] = target.function
    named["sites"] = [
        site.location() for site in sorted(target.occurrences, key=position)
    ]
    return named


def position(occurrence: Occurrence) -> tuple[str, int, int, str]:
    """Sort key: file, then line and column."""
    span = occurrence.span
    return (
        normalise_path(occurrence.file),
        span.line if span.line is not None else -1,
        span.column if span.column is not None else -1,
        span.identity(),
    )


def cause_index(occurrences: Iterable[Occurrence]) -> list[dict[str, Any]]:
    """The sites by cause, the cause that is the only one of the most sites first.

    `cause` is the cause as the agent reads it (`Occurrence.cause_name`), and `id`
    what tells it apart, when that differs.  `only_cause_of` counts the sites
    fixing that cause alone would remove, as far as the tool listed their causes:
    a site with unlisted causes is not counted.
    """
    occurrences = tuple(occurrences)
    names = cause_names(occurrences)
    sites: dict[str, list[str]] = {}
    only: Counter[str] = Counter()
    for occurrence in occurrences:
        keys = occurrence.causes_of()
        for key in keys:
            sites.setdefault(key, []).append(occurrence.location())
        if len(keys) == 1 and not occurrence.has_unlisted_causes():
            only[keys[0]] += 1
    ordered = sorted(sites, key=lambda key: (-only[key], -len(sites[key]), key))
    return [
        {
            "cause": names[key],
            **({"id": key} if names[key] != key else {}),
            "only_cause_of": only[key],
            "sites": sites[key],
        }
        for key in ordered
    ]


def cause_id(entry: Mapping[str, Any]) -> str:
    """What tells the cause of a `cause_index` entry apart."""
    return str(entry.get("id") or entry["cause"])


def cause_names(occurrences: Iterable[Occurrence]) -> dict[str, str]:
    """Each cause of `occurrences` as the agent reads it, at every location it
    has among them."""
    locations: dict[str, dict[str, None]] = {}
    namer: dict[str, type[Occurrence]] = {}
    for occurrence in occurrences:
        keys = occurrence.causes_of()
        for key, where in zip(keys, occurrence.cause_locations(), strict=True):
            locations.setdefault(key, {}).update(dict.fromkeys(where))
            namer.setdefault(key, type(occurrence))
    return {
        key: namer[key].cause_name(key, sorted(where, key=_location_order))
        for key, where in locations.items()
    }


def _location_order(location: str) -> tuple[str, int, int]:
    file, line, column = split_location(location)
    return file, line if line is not None else -1, column if column is not None else -1


# Comparing two views ------------------------------------------------------------------


@dataclass(frozen=True)
class Snapshot:
    """What a comparison needs of a report, or of a document rendered from one."""

    count: int
    causes: Mapping[str, tuple[int, int]]
    """Per cause: the sites it is the only cause of, and all its sites."""
    hidden: tuple[ConcealedSite, ...] = ()
    names: Mapping[str, str] = field(default_factory=dict)
    """Per cause, how the agent reads it, when that differs from the cause."""

    @classmethod
    def of(cls, report: InstrumentationReport) -> Snapshot:
        index = cause_index(report.occurrences)
        return cls._from(len(report.occurrences), index, report.concealed)

    @classmethod
    def of_document(cls, document: Mapping[str, Any]) -> Snapshot:
        """Forgiving: what the document lacks counts as empty."""
        hidden = tuple(
            site
            for entry in document.get("hidden") or ()
            if (site := _concealed(entry)) is not None
        )
        return cls._from(
            int(document.get("count") or 0), document.get("causes") or (), hidden
        )

    @classmethod
    def _from(
        cls,
        count: int,
        index: Iterable[Mapping[str, Any]],
        hidden: Iterable[ConcealedSite],
    ) -> Snapshot:
        entries = [entry for entry in index if "cause" in entry]
        causes = {
            cause_id(entry): (
                int(entry.get("only_cause_of") or 0),
                len(entry.get("sites") or ()),
            )
            for entry in entries
        }
        names = {
            cause_id(entry): str(entry["cause"])
            for entry in entries
            if cause_id(entry) != entry["cause"]
        }
        return cls(count=count, causes=causes, hidden=tuple(hidden), names=names)


def _concealed(entry: Any) -> ConcealedSite | None:
    if not isinstance(entry, Mapping):
        return None
    file, line, column = split_location(str(entry.get("site", "")))
    if line is None or column is None:
        return None
    return ConcealedSite(
        file=Path(file), line=line, column=column, what=str(entry.get("what", ""))
    )


def split_location(location: str) -> tuple[str, int | None, int | None]:
    """`file:line:column` into its parts."""
    file, numbers = location, []
    for _ in range(2):
        head, sep, tail = file.rpartition(":")
        if not sep or not tail.isdigit():
            return location, None, None
        file, numbers = head, [int(tail), *numbers]
    return file, numbers[0], numbers[1]


@dataclass(frozen=True)
class Progress:
    """How the sites changed from `before` to `after`: what the gate judges."""

    before: Snapshot
    after: Snapshot
    hidden_added: tuple[ConcealedSite, ...]

    @property
    def fewer(self) -> bool:
        return self.after.count < self.before.count

    @property
    def causes_gone(self) -> tuple[str, ...]:
        return tuple(key for key in self.before.causes if key not in self.after.causes)

    @property
    def causes_new(self) -> tuple[str, ...]:
        return tuple(key for key in self.after.causes if key not in self.before.causes)

    def reasons(self) -> list[str]:
        """Why the gate rejects the change, as far as the sites tell."""
        reasons: list[str] = []
        if not self.fewer:
            reasons.append(
                f"the number of sites did not drop: {self.before.count} before, "
                f"{self.after.count} after"
            )
        if self.hidden_added:
            reasons.append(
                f"{len(self.hidden_added)} site(s) now hidden from the analysis, "
                "which cannot check what is reached through them: "
                f"{'; '.join(site.describe() for site in self.hidden_added)}"
            )
        return reasons


def compare(before: Snapshot, after: Snapshot) -> Progress:
    return Progress(
        before=before,
        after=after,
        hidden_added=added_concealment(before.hidden, after.hidden),
    )


def added_concealment(
    before: Iterable[ConcealedSite], after: Iterable[ConcealedSite]
) -> tuple[ConcealedSite, ...]:
    """The concealed sites of the files that have more of them after the change.

    Counted per file, since lines move under a repair: a file with as many
    sites as before is unchanged, however they moved. Of a file with more, the
    sites not at a position seen before are listed, or all of its sites when
    every one moved.
    """
    before, after = tuple(before), tuple(after)

    def file_of(site: ConcealedSite) -> str:
        return normalise_path(site.file)

    def position(site: ConcealedSite) -> tuple[str, int, int]:
        return file_of(site), site.line, site.column

    counts_before = Counter(file_of(site) for site in before)
    counts_after = Counter(file_of(site) for site in after)
    grown = {file for file, n in counts_after.items() if n > counts_before[file]}
    seen = {position(site) for site in before}

    added: list[ConcealedSite] = []
    for file in sorted(grown):
        sites = sorted((site for site in after if file_of(site) == file), key=position)
        new = [site for site in sites if position(site) not in seen]
        added.extend(new or sites)
    return tuple(added)


# The summary the check prints ---------------------------------------------------------

LISTED = 5
"""Causes a summary names per list; the rest are counted."""


def summary(
    now: Snapshot, progress: Progress | None = None, *, since: str = "the start"
) -> str:
    """The sites in a few lines: the count, against `since` when `progress` is
    given, the causes gone and new, the causes now, and what is newly hidden."""
    lines: list[str] = []
    if progress is None:
        lines.append(f"{_count(now.count)}.")
    else:
        verdict = (
            "fewer, as the gate requires"
            if progress.fewer
            else f"the gate requires fewer than {progress.before.count}"
        )
        lines.append(
            f"{_count(now.count)}, {progress.before.count} at {since}: {verdict}."
        )
        lines.extend(_causes("Causes gone", progress.causes_gone, progress.before))
        lines.extend(_causes("New causes", progress.causes_new, now))
    if now.causes:
        lines.append("Causes now, the only cause of the most sites first:")
        ranked = list(now.causes)
        lines.extend(f"  {_cause(key, now)}" for key in ranked[:LISTED])
        if len(ranked) > LISTED:
            lines.append(f"  and {len(ranked) - LISTED} more in `causes`")
    if progress is not None:
        if progress.hidden_added:
            lines.append(
                "Newly hidden from the analysis, which the gate rejects: "
                + "; ".join(site.describe() for site in progress.hidden_added)
            )
    elif now.hidden:
        lines.append(f"{len(now.hidden)} place(s) hidden from the analysis (`hidden`).")
    return "\n".join(lines)


def _count(count: int) -> str:
    return f"{count} site{'s' if count != 1 else ''}"


def _cause(key: str, snapshot: Snapshot) -> str:
    only, sites = snapshot.causes[key]
    name = snapshot.names.get(key, key)
    return f"{name}: only cause of {only} of its {_count(sites)}"


def _causes(title: str, keys: tuple[str, ...], snapshot: Snapshot) -> list[str]:
    if not snapshot.causes and not keys:
        return []
    if not keys:
        return [f"{title}: none."]
    lines = [f"{title}:"]
    lines.extend(f"  {_cause(key, snapshot)}" for key in keys[:LISTED])
    if len(keys) > LISTED:
        lines.append(f"  and {len(keys) - LISTED} more")
    return lines
