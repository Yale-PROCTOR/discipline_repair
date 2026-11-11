from __future__ import annotations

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
from dr_agent.tools.sites import Snapshot, compare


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
        # The same comparison as the check's summary, so the two cannot disagree.
        progress = compare(Snapshot.of(before), Snapshot.of(after))
        concealed = progress.hidden_added
        reasons.extend(progress.reasons())
        if introduced:
            notes.append(
                f"{len(introduced)} site(s) not in the report before (new, or "
                f"moved by the repair): {', '.join(introduced)}"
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
