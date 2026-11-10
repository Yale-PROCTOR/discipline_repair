from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from dr_agent.models import (
    BuildResult,
    ConcealedSite,
    GateDecision,
    GateVerdict,
    InstrumentationReport,
    TestOutcome,
    TestResult,
)
from dr_agent.tools.base import normalise_path


def evaluate(
    *,
    before: InstrumentationReport,
    after: InstrumentationReport | None,
    build: BuildResult,
    tests: TestResult,
    warnings: Sequence[str] = (),
) -> GateVerdict:
    """Judge one repair attempt.

    `after` is None when the attempt failed before instrumentation could run, which
    is itself grounds for rejection -- an unverifiable attempt is not an accepted one.

    Progress is measured by the number of sites, which must strictly drop: every
    accepted attempt then brings the run closer to its end, and the delivered code
    never has more sites than its input.  Sites not in the report before do not
    reject an attempt that makes progress; they stay in the report and become the
    next attempt's target.  They are compared by key, which a repair can change
    without fixing the site (moving its code into a new function), so the count
    decides and the keys are only reported.
    """
    reasons: list[str] = []
    notes: list[str] = list(warnings)

    if not build.ok:
        reasons.append(f"build failed (exit {build.exit_code})")

    if tests.blocks_acceptance:
        reasons.append(f"tests failed: {tests.detail or 'no detail'}")
    elif tests.outcome is TestOutcome.UNVERIFIED:
        # Absence of an oracle is recorded, never silently treated as a pass.
        notes.append("tests unverified: no test oracle configured")

    resolved: tuple[str, ...] = ()
    introduced: tuple[str, ...] = ()
    concealed: tuple[ConcealedSite, ...] = ()

    if after is None:
        reasons.append("no post-repair instrumentation report")
    else:
        before_keys, after_keys = before.keys(), after.keys()
        resolved = tuple(sorted(before_keys - after_keys))
        introduced = tuple(sorted(after_keys - before_keys))
        concealed = added_concealment(before, after)

        count_before, count_after = len(before.occurrences), len(after.occurrences)
        if count_after >= count_before:
            reasons.append(
                f"the number of sites did not drop: {count_before} before, "
                f"{count_after} after"
            )
        if introduced:
            notes.append(
                f"{len(introduced)} site(s) not in the report before (new, or "
                f"moved by the repair): {', '.join(introduced)}"
            )
        if concealed:
            reasons.append(
                f"{len(concealed)} site(s) now hidden from the analysis, which "
                f"cannot check what is reached through them: "
                f"{'; '.join(site.describe() for site in concealed)}"
            )

    return GateVerdict(
        decision=GateDecision.REJECT if reasons else GateDecision.ACCEPT,
        build=build,
        tests=tests,
        resolved=resolved,
        introduced=introduced,
        concealed=tuple(site.describe() for site in concealed),
        reasons=tuple(reasons),
        warnings=tuple(notes),
    )


def added_concealment(
    before: InstrumentationReport, after: InstrumentationReport
) -> tuple[ConcealedSite, ...]:
    """The concealed sites of the files that have more of them after the attempt.

    Counted per file, since lines move under a repair: a file with as many
    sites as before is unchanged, however they moved. Of a file with more, the
    sites not at a position seen before are listed, or all of its sites when
    every one moved.
    """

    def file_of(site: ConcealedSite) -> str:
        return normalise_path(site.file)

    def position(site: ConcealedSite) -> tuple[str, int, int]:
        return file_of(site), site.line, site.column

    counts_before = Counter(file_of(site) for site in before.concealed)
    counts_after = Counter(file_of(site) for site in after.concealed)
    grown = {file for file, n in counts_after.items() if n > counts_before[file]}
    seen = {position(site) for site in before.concealed}

    added: list[ConcealedSite] = []
    for file in sorted(grown):
        sites = sorted(
            (site for site in after.concealed if file_of(site) == file), key=position
        )
        new = [site for site in sites if position(site) not in seen]
        added.extend(new or sites)
    return tuple(added)
