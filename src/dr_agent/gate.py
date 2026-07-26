from __future__ import annotations

from collections.abc import Sequence

from dr_agent.models import (
    BuildResult,
    GateDecision,
    GateVerdict,
    InstrumentationReport,
    TestOutcome,
    TestResult,
)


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

    if after is None:
        reasons.append("no post-repair instrumentation report")
    else:
        before_keys, after_keys = before.keys(), after.keys()
        resolved = tuple(sorted(before_keys - after_keys))
        introduced = tuple(sorted(after_keys - before_keys))

        if introduced:
            reasons.append(
                f"{len(introduced)} new occurrence(s) introduced: "
                f"{', '.join(introduced)}"
            )
        if not resolved:
            reasons.append("no occurrences resolved")

    return GateVerdict(
        decision=GateDecision.REJECT if reasons else GateDecision.ACCEPT,
        build=build,
        tests=tests,
        resolved=resolved,
        introduced=introduced,
        reasons=tuple(reasons),
        warnings=tuple(notes),
    )
