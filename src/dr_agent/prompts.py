"""Prompt rendering for a repair attempt."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from dr_agent.models import AgentRun, GateVerdict, InstrumentationReport, RepairTarget
from dr_agent.tools.base import CHECK_SITES_FILE, PROMPTS_DIR, SITES_FILE
from dr_agent.tools.sites import (
    Progress,
    Snapshot,
    compare,
    render,
    site_document,
    summary,
)

PROMPT_FILE = f"{PROMPTS_DIR}/prompt.md"
PREVIOUS_DIFF_FILE = f"{PROMPTS_DIR}/previous/attempt.diff"
PREVIOUS_SITES_FILE = f"{PROMPTS_DIR}/previous/sites.json"


@dataclass(frozen=True)
class PreviousAttempt:
    """A rejected attempt on the same target, as its retry gets it."""

    verdict: GateVerdict
    patch: str
    """The attempt's change, as `git diff` against the checkpoint it started from."""

    remaining: InstrumentationReport | None
    """The sites the check reported after it; None when it could not run."""

    start: InstrumentationReport | None = None
    """The sites at its start, which the gate compared `remaining` with."""

    agent: AgentRun | None = None
    """How its agent's run ended, which tells what an empty `patch` means."""

    @property
    def progress(self) -> Progress | None:
        """The gate's comparison, when both sides are known."""
        if self.start is None or self.remaining is None:
            return None
        return compare(Snapshot.of(self.start), Snapshot.of(self.remaining))

    def files(self) -> dict[str, str]:
        """What the retry finds in the workspace, by path relative to it."""
        files: dict[str, str] = {}
        if self.patch:
            files[PREVIOUS_DIFF_FILE] = self.patch
        if self.remaining is not None:
            files[PREVIOUS_SITES_FILE] = render_previous_sites(self.remaining)
        return files


def render_repair_prompt(
    target: RepairTarget,
    *,
    report: InstrumentationReport,
    workspace: Path,
    attempt: int,
    instructions: str,
    verification_cmd: str | None = None,
    previous: PreviousAttempt | None = None,
    guidance: str = "",
) -> str:
    """Build the instruction for one repair attempt.

    `guidance` is what the tool says about working on this target
    (`DisciplineTool.target_guidance`), after the target.
    """
    sections = [
        instructions,
        _render_target(target, report, workspace, verification_cmd=verification_cmd),
    ]
    if guidance:
        sections.append(guidance.strip())

    if previous is not None and previous.verdict.reasons:
        sections.append(_render_feedback(attempt, previous))

    body = [
        (
            "Make the repair now: edit the file yourself rather than describing what "
            "you would change, and do not ask for confirmation. Build the crate and "
            "run whatever checks you can to convince yourself the change is correct "
            "before you finish."
        )
    ]

    tools_lines: list[str] = []
    if (workspace / ".scripts" / "run_tests.sh").exists():
        tools_lines.append(
            ".scripts/run_tests.sh       # Run the test suite with process isolation"
        )
    if verification_cmd:
        tools_lines.append(
            f"{verification_cmd:<28} # The sites now, against the start of this "
            f"attempt; every site in {CHECK_SITES_FILE}"
        )

    if tools_lines:
        body.append(
            "## Verification Tools:\n"
            "To test your changes and verify behavior at any time, run:\n"
            "```bash\n"
            + "\n".join(tools_lines)
            + "\n```\n"
            + "Paths are relative to the workspace. Iterate until the tests pass and "
            "the check reports fewer sites than at the start; then improve on it "
            "if you can."
        )

    sections.append("\n\n".join(body))
    return "\n\n".join(sections)


def _render_target(
    target: RepairTarget,
    report: InstrumentationReport,
    workspace: Path,
    *,
    verification_cmd: str | None,
) -> str:
    lines = ["# Target", "", f"Workspace: `{workspace}`"]
    if (workspace / ".git").exists():
        lines.append(
            "Its git history ends with the repairs accepted earlier in this run, a "
            "commit `repair <target>` each: they passed the gate, and this attempt "
            "starts from them."
        )
    if target.causes:
        # The sites are wherever the causes reach: no function to name.
        lines.extend(_render_causes(target, workspace))
    else:
        lines.append(f"File: `{workspace / target.file}`")
        if target.function is not None:
            lines.append(f"Function: `{target.function}`")
        else:
            involved = sorted({o.function for o in target.occurrences if o.function})
            if involved:
                names = ", ".join(f"`{name}`" for name in involved)
                lines.append(f"Functions: {names}")
    count, total = len(target.occurrences), len(report.occurrences)
    lines.extend(
        [
            "",
            (
                f"{_sites(count)} of this target, of {total} in the project, observed "
                "at runtime while the test suite ran. Every site of the project is in "
                f"`{SITES_FILE}`: `target` names this target and its sites, `count` "
                "counts all of them, and `sites`, last, holds each site with what the "
                "analysis recorded there; the tool's own fields, described above, "
                "come before it. Query the file with a script (Python's `json` "
                "module) rather than reading it whole: it can be long."
            ),
            "",
            (
                "The attempt is judged on the whole project: it is accepted when it "
                f"leaves fewer than {total} sites, builds and passes the tests. It "
                "can be stopped at any point and is then judged on the files as they "
                "are: reach a state that would be accepted first, then improve on it."
            ),
        ]
    )
    if verification_cmd:
        lines.append(
            f"`{SITES_FILE}` is as of the start of this attempt; "
            f"`{verification_cmd}` reports what remains."
        )
    return "\n".join(lines)


def _render_causes(target: RepairTarget, workspace: Path) -> list[str]:
    """`Cause:`, where it is, and the sites fixing it removes."""
    one = len(target.causes) == 1
    title, where, pronoun, of = (
        ("Cause", "the cause is reported", "it", "it is a cause of")
        if one
        else ("Causes", "the first cause is reported", "them", "they are causes of")
    )
    removed, count = target.removed_by_causes(), len(target.occurrences)
    if removed == count:
        effect = f"all {_sites(count)} {of}"
    else:
        effect = f"{removed} of the {_sites(count)} {of}; the others have more causes"
    return [
        f"{title}: "
        + ", ".join(_quoted(cause) for cause in target.names or target.causes),
        f"File: `{workspace / target.file}` (where {where})",
        f"As far as the analysis shows, fixing {pronoun} removes {effect}.",
    ]


def _quoted(cause: str) -> str:
    """`cause` in backticks, unless it quotes code of its own."""
    return cause if "`" in cause else f"`{cause}`"


def _sites(count: int) -> str:
    return f"{count} site{'s' if count != 1 else ''}"


def render_sites(report: InstrumentationReport, target: RepairTarget) -> str:
    """Every site at the start of an attempt on `target`, for `SITES_FILE`."""
    observed = "at runtime, while the test suite ran, before your changes"
    return render(site_document(report, observed=observed, target=target))


def render_previous_sites(report: InstrumentationReport) -> str:
    """Every site after a rejected attempt, for `PREVIOUS_SITES_FILE`."""
    observed = "by the check, after the previous attempt's change"
    return render(site_document(report, observed=observed))


def _render_feedback(attempt: int, previous: PreviousAttempt) -> str:
    verdict = previous.verdict
    lines = [
        f"# Previous attempt (#{attempt - 1}) was rejected",
        "",
        "It has been rolled back: you start from the code as it was before it.",
    ]
    progress = previous.progress
    # What the sites tell is in the check's summary below, in the check's words.
    told = set(progress.reasons()) if progress is not None else set()
    reasons = [reason for reason in verdict.reasons if reason not in told]
    if reasons:
        lines.append("")
        lines.extend(f"- {reason}" for reason in reasons)
    if not verdict.build.ok and verdict.build.output:
        lines.extend(
            ["", "Build output:", "", "```", verdict.build.output[-4000:], "```"]
        )
    if progress is not None:
        after = summary(progress.after, progress, since="the start of that attempt")
        lines.extend(["", "What the check reported after it:", "", "```", after, "```"])
    lines.append("")
    if previous.patch:
        lines.append(f"Its change is in `{PREVIOUS_DIFF_FILE}`.")
        if previous.remaining is not None:
            lines.append(f"Every site after it is in `{PREVIOUS_SITES_FILE}`.")
        lines.append(
            "Read them first. If the change is worth finishing, continue from it "
            f"(`git apply {PREVIOUS_DIFF_FILE}`); otherwise take another approach. "
            "Either way, do not end with the same result: it would be rejected again."
        )
    else:
        lines.append(_unchanged(previous.agent))
    return "\n".join(lines)


def _unchanged(agent: AgentRun | None) -> str:
    """What an attempt that changed nothing tells, by how its agent ended."""
    if agent is not None and agent.timed_out:
        return (
            "It ran out of time without leaving a change: take another approach, "
            "and make your first change sooner."
        )
    if agent is not None and not agent.ok:
        return (
            "It ended with an error without leaving a change, which tells nothing "
            "about its approach: start afresh."
        )
    return "It changed nothing: take another approach."
