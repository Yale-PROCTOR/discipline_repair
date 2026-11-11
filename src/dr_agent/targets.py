"""Grouping observed occurrences into repair targets."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable

from dr_agent.models import InstrumentationReport, RepairTarget, TargetScope
from dr_agent.tools.base import Occurrence, normalise_path


def _occurrence_order(occurrence: Occurrence) -> tuple[int, int, int, str]:
    """Sort occurrences positionally, so target contents do not depend on report order.

    The instrumentation tool is not required to emit a stable ordering, and an
    unstable one would make prompts and tests irreproducible.
    """
    span = occurrence.span
    return (
        span.line if span.line is not None else -1,
        span.column if span.column is not None else -1,
        span.start if span.start is not None else -1,
        span.identity(),
    )


def group_occurrences(
    occurrences: Iterable[Occurrence], *, scope: TargetScope = "function"
) -> tuple[RepairTarget, ...]:
    """Group occurrences into targets, one per file or per (file, function) pair.

    By function, occurrences whose function was not recovered share one
    file-level target per file.
    """
    buckets: OrderedDict[tuple[str, str | None], list[Occurrence]] = OrderedDict()
    for occurrence in occurrences:
        function = occurrence.function if scope == "function" else None
        buckets.setdefault((normalise_path(occurrence.file), function), []).append(
            occurrence
        )

    targets = [
        RepairTarget(
            file=members[0].file,
            function=function,
            occurrences=tuple(sorted(members, key=_occurrence_order)),
        )
        for (_, function), members in buckets.items()
    ]
    targets.sort(
        key=lambda target: (normalise_path(target.file), target.function or "")
    )
    return tuple(targets)


def build_targets(
    report: InstrumentationReport,
    *,
    scope: TargetScope = "function",
    own: Iterable[RepairTarget] = (),
) -> tuple[RepairTarget, ...]:
    """Derive the repair targets implied by an instrumentation report.

    `own` are the tool's targets for `scope` (`DisciplineTool.targets`), first;
    the sites they leave out are grouped by function, or by file for any other
    scope.
    """
    own = tuple(own)
    covered = {site.key() for target in own for site in target.occurrences}
    rest = [site for site in report.occurrences if site.key() not in covered]
    fallback: TargetScope = "function" if scope == "function" else "file"
    return (*own, *group_occurrences(rest, scope=fallback))


def select_target(
    targets: Iterable[RepairTarget], exclude: Iterable[str] = ()
) -> RepairTarget | None:
    """Pick the next target to attempt, skipping abandoned ones.

    Abandoned targets are excluded by label so that a target we have given up on
    does not consume the remaining iteration budget.
    """
    skip = frozenset(exclude)
    return next((target for target in targets if target.label not in skip), None)
