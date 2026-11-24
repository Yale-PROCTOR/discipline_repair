from __future__ import annotations

import os
import re
from pathlib import Path
from typing import override

from dr_agent.models import InstrumentationReport, RepairTarget
from dr_agent.tools.axm_violation.discipline import (
    AxmCause,
    AxmViolationOccurrence,
    AxmViolationTool,
)
from dr_agent.tools.base import DisciplineTool, Instrumentation, Span


class DummyInstrumentation(Instrumentation):
    name = "dummy-axm"

    @override
    def report(
        self, project: Path, *, evidence: Path | None = None
    ) -> InstrumentationReport:
        del project, evidence
        return InstrumentationReport()


def _occurrence(*causes: AxmCause, more: int = 0) -> AxmViolationOccurrence:
    return AxmViolationOccurrence(
        file=Path("src/lib.rs"),
        span=Span(line=282, column=23),
        access="read",
        causes=causes,
        more_causes=more,
    )


class TestDescribe:
    def test_the_site_leads_and_each_pointer_has_its_origin(self) -> None:
        occ = _occurrence(
            AxmCause(
                by_site="src/heap.rs:68:5",
                pointer="least_tree",
                pointer_site="src/heap.rs:278:5",
                by_pointer="tree",
                by_pointer_site="src/heap.rs:246:5",
            )
        )
        assert occ.describe().splitlines() == [
            "src/lib.rs:282:23: invalid read through `least_tree` (src/heap.rs:278:5)",
            (
                "  caused by the write at src/heap.rs:68:5 "
                "through `tree` (src/heap.rs:246:5)"
            ),
        ]

    def test_a_span_without_a_column_keeps_its_identity(self) -> None:
        occ = AxmViolationOccurrence(file=Path("src/lib.rs"), span=Span(line=10))
        assert occ.describe() == "src/lib.rs@line=10: invalid read dereference"

    def test_each_cause_has_its_own_line(self) -> None:
        occ = _occurrence(
            AxmCause(by_site="src/lib.rs:10:5", pointer="q", by_pointer="p"),
            AxmCause(by_site="src/lib.rs:12:5", pointer="q", by_pointer="r"),
        )
        assert occ.describe().splitlines() == [
            "src/lib.rs:282:23: invalid read through `q`",
            "  caused by the write at src/lib.rs:10:5 through `p`",
            "  caused by the write at src/lib.rs:12:5 through `r`",
        ]

    def test_a_site_reached_through_two_pointers_names_each(self) -> None:
        occ = _occurrence(
            AxmCause(by_site="src/lib.rs:10:5", pointer="q"),
            AxmCause(by_site="src/lib.rs:10:5", pointer="s"),
        )
        assert occ.describe().splitlines() == [
            "src/lib.rs:282:23: invalid read",
            "  through `q`: caused by the write at src/lib.rs:10:5",
            "  through `s`: caused by the write at src/lib.rs:10:5",
        ]

    def test_a_temporary_is_named_after_the_pointer_it_derives_from(self) -> None:
        occ = _occurrence(
            AxmCause(
                by_site="src/lib.rs:81:21",
                pointer="<temp>",
                pointer_site="src/lib.rs:83:39",
                pointer_from="prev",
                by_pointer="<temp>",
                by_pointer_site="src/lib.rs:81:22",
                by_pointer_from="raw",
            )
        )
        assert occ.describe().splitlines() == [
            (
                "src/lib.rs:282:23: invalid read through a temporary from `prev` "
                "(src/lib.rs:83:39)"
            ),
            (
                "  caused by the write at src/lib.rs:81:21 "
                "through a temporary from `raw` (src/lib.rs:81:22)"
            ),
        ]

    def test_a_temporary_derived_from_a_temporary_is_not_named(self) -> None:
        occ = _occurrence(
            AxmCause(by_site="src/lib.rs:10:5", pointer="<temp>", pointer_from="<temp>")
        )
        assert (
            occ.describe().splitlines()[0].endswith("invalid read through a temporary")
        )

    def test_the_pointer_the_write_invalidated_is_named(self) -> None:
        """Invalidated in the caller, used through the callee's parameter."""
        occ = _occurrence(
            AxmCause(
                by_site="src/main.rs:22:5",
                pointer="out",
                pointer_site="src/main.rs:23:5",
                by_pointer="a",
                by_pointer_site="src/main.rs:20:27",
                hit="b",
                hit_site="src/main.rs:21:27",
            )
        )
        assert occ.describe().splitlines() == [
            (
                "src/lib.rs:282:23: invalid read through `out` (src/main.rs:23:5), "
                "derived from `b` (src/main.rs:21:27)"
            ),
            "  caused by the write at src/main.rs:22:5 through `a` (src/main.rs:20:27)",
        ]

    def test_an_unnamed_invalidated_pointer_is_a_temporary(self) -> None:
        occ = _occurrence(
            AxmCause(pointer="tree", hit="<temp>", hit_site="src/h.rs:165:30")
        )
        assert (
            occ.describe()
            .splitlines()[0]
            .endswith("through `tree`, derived from a temporary (src/h.rs:165:30)")
        )

    def test_invalidated_pointers_that_differ_lead_each_cause(self) -> None:
        def cause(hit: str) -> AxmCause:
            return AxmCause(
                by_site="src/lib.rs:6:5", pointer="src", by_pointer="dst", hit=hit
            )

        lines = _occurrence(cause("x"), cause("y")).describe().splitlines()
        assert lines == [
            "src/lib.rs:282:23: invalid read",
            (
                "  through `src`, derived from `x`: "
                "caused by the write at src/lib.rs:6:5 through `dst`"
            ),
            (
                "  through `src`, derived from `y`: "
                "caused by the write at src/lib.rs:6:5 through `dst`"
            ),
        ]

    def test_a_record_with_only_the_write_says_so(self) -> None:
        occ = _occurrence(AxmCause(by_site="src/main.rs:20:5"))
        assert occ.describe().splitlines() == [
            "src/lib.rs:282:23: invalid read",
            "  caused by the write at src/main.rs:20:5",
        ]

    def test_an_access_outside_the_field_names_where_it_was_borrowed(self) -> None:
        occ = _occurrence(
            AxmCause(
                pointer="hdr",
                pointer_site="src/main.rs:29:29",
                outside="src/main.rs:27:26",
            )
        )
        assert occ.describe().splitlines() == [
            "src/lib.rs:282:23: invalid read through `hdr` (src/main.rs:29:29)",
            "  outside the field it was borrowed from at src/main.rs:27:26",
        ]

    def test_causes_beyond_the_listed_ones_are_counted(self) -> None:
        occ = _occurrence(AxmCause(by_site="src/lib.rs:10:5"), more=2)
        assert occ.describe().splitlines()[-1] == "  and 2 more causes"

    def test_without_causes_only_the_access_is_described(self) -> None:
        occ = AxmViolationOccurrence(
            file=Path("src/lib.rs"), span=Span(line=10, column=5), access="write"
        )
        assert occ.describe() == "src/lib.rs:10:5: invalid write dereference"


def test_axm_violation_tool_conforms_to_protocol() -> None:
    tool: DisciplineTool = AxmViolationTool(DummyInstrumentation())
    assert tool.name == "axm-violation"
    assert "Aliasing XOR Mutation" in tool.instructions
    assert tool.report(Path()).is_clean


def test_the_instructions_state_the_goal_and_how_repairs_are_judged() -> None:
    """The repairs listed are examples; the goal and the analysis's rules are not."""
    instructions = AxmViolationTool(DummyInstrumentation()).instructions
    assert "An access through `x` is a violation in two\ncases only" in instructions
    assert "So each pointer has its own validity" in instructions
    assert "`w` itself and the pointers `w`\nwas made from stay valid" in instructions
    assert '"Made from" carries through' in instructions
    assert "Reads\ninvalidate nothing" in instructions
    assert "These are the common shapes, not rules" in instructions
    assert "choose which pointer\nan access goes through" in instructions
    assert "storing `p` in memory (a struct field, an array element)" in instructions
    assert "Do not hide a pointer from the analysis" in instructions


def test_the_instructions_state_the_quality_bar_beyond_the_check() -> None:
    instructions = AxmViolationTool(DummyInstrumentation()).instructions
    assert "necessary, not sufficient" in instructions
    assert "The smallest change that removes the overlap" in instructions
    assert "including early\n  returns and error paths" in instructions
    assert "rather than inlined or duplicated" in instructions


def test_axm_violation_tool_scaffolding(tmp_path: Path) -> None:
    tool = AxmViolationTool(DummyInstrumentation())
    tool.scaffold_workspace(tmp_path, repo_root=tmp_path / "repo")

    script = tmp_path / ".scripts" / "check_axm.sh"
    assert script.exists()
    assert os.access(script, os.X_OK)
    content = script.read_text()
    assert "axm-violation-analyzer" in content
    assert f'DR_AGENT_REPO="${{PROCTOR_DR_AGENT_ROOT:-{tmp_path / "repo"}}}"' in content


def test_axm_violation_tool_scaffolding_default_repo_root(tmp_path: Path) -> None:
    tool = AxmViolationTool(DummyInstrumentation())
    tool.scaffold_workspace(tmp_path)

    script = tmp_path / ".scripts" / "check_axm.sh"
    assert script.exists()
    content = script.read_text()
    assert "axm-violation-analyzer" in content
    match = re.search(r'DR_AGENT_REPO="\$\{PROCTOR_DR_AGENT_ROOT:-([^"}]+)\}"', content)
    assert match is not None
    assert (Path(match.group(1)) / "pyproject.toml").is_file()


def test_axm_violation_tool_verification_command() -> None:
    tool = AxmViolationTool(DummyInstrumentation())

    target_with_fn = RepairTarget(
        file=Path("src/lib.rs"),
        function="fma_array",
        occurrences=(),
    )
    # The whole project, as the gate counts it: no --function.
    assert tool.verification_command(target_with_fn) == ".scripts/check_axm.sh"

    target_without_fn = RepairTarget(
        file=Path("src/lib.rs"),
        function=None,
        occurrences=(),
    )
    assert tool.verification_command(target_without_fn) == ".scripts/check_axm.sh"


def test_the_check_script_follows_the_debug_info_setting(tmp_path: Path) -> None:
    """The agent's checks must build as the gate's do, or each call rebuilds."""
    for debuginfo in (True, False):
        AxmViolationTool(
            DummyInstrumentation(), debuginfo=debuginfo
        ).scaffold_workspace(tmp_path, repo_root=tmp_path / "repo")
        content = (tmp_path / ".scripts" / "check_axm.sh").read_text()
        assert ("--no-debuginfo" in content) is not debuginfo


WRITE_A = AxmCause(by_site="src/model.rs:19:5")
WRITE_B = AxmCause(by_site="src/model.rs:95:9")
OUTSIDE_C = AxmCause(outside="src/model.rs:46:23")


def _site(line: int, *causes: AxmCause) -> AxmViolationOccurrence:
    return AxmViolationOccurrence(
        file=Path("src/report.rs"), span=Span(line=line, column=9), causes=causes
    )


class TestCauseTargets:
    def test_only_for_the_cause_scope(self) -> None:
        tool = AxmViolationTool(DummyInstrumentation())
        report = InstrumentationReport(occurrences=(_site(1, WRITE_A),))
        assert tool.targets(report, scope="function") == ()
        assert tool.targets(report, scope="file") == ()

    def test_sole_causes_by_effect_then_the_causes_of_shared_sites(self) -> None:
        report = InstrumentationReport(
            occurrences=(
                _site(1, WRITE_A),
                _site(2, WRITE_B),
                _site(3, WRITE_B),
                _site(4, WRITE_A, OUTSIDE_C),
                _site(5),  # no located cause: left to the generic grouping
            )
        )
        targets = AxmViolationTool(DummyInstrumentation()).targets(
            report, scope="cause"
        )
        assert [
            (t.causes, t.removed_by_causes(), len(t.occurrences)) for t in targets
        ] == [
            (("write at src/model.rs:95:9",), 2, 2),
            (("write at src/model.rs:19:5",), 1, 2),
            (
                (
                    "write at src/model.rs:19:5",
                    "outside the field borrowed at src/model.rs:46:23",
                ),
                2,
                2,
            ),
        ]
        assert targets[0].file == Path("src/model.rs")
        assert targets[0].function is None
        assert targets[0].label == "write at src/model.rs:95:9"

    def test_a_cause_keyed_by_its_line_is_named_where_it_is_now(self) -> None:
        """The key tells the target apart; the agent reads its locations."""
        key = "write in src/model.rs: `(*x).parent = y;`"
        site = AxmViolationOccurrence(
            file=Path("src/report.rs"),
            span=Span(line=1, column=9),
            causes=(
                AxmCause(by_site="src/model.rs:30:5"),
                AxmCause(by_site="src/model.rs:12:5"),
            ),
            cause_keys=(key,),
            cause_sites=(("src/model.rs:30:5", "src/model.rs:12:5"),),
        )
        (target,) = AxmViolationTool(DummyInstrumentation()).targets(
            InstrumentationReport(occurrences=(site,)), scope="cause"
        )
        assert target.label == key
        assert target.title == "write at src/model.rs:12:5, 30:5: `(*x).parent = y;`"
        assert target.file == Path("src/model.rs")

    def test_a_cause_keyed_by_its_location_is_named_by_it(self) -> None:
        report = InstrumentationReport(occurrences=(_site(1, WRITE_A),))
        (target,) = AxmViolationTool(DummyInstrumentation()).targets(
            report, scope="cause"
        )
        assert target.title == target.label == "write at src/model.rs:19:5"
        assert target.names == ()

    def test_a_cause_no_site_has_alone_is_no_target_by_itself(self) -> None:
        """Fixing it alone removes nothing, which the gate rejects."""
        report = InstrumentationReport(occurrences=(_site(1, WRITE_A, WRITE_B),))
        targets = AxmViolationTool(DummyInstrumentation()).targets(
            report, scope="cause"
        )
        assert [t.causes for t in targets] == [
            ("write at src/model.rs:19:5", "write at src/model.rs:95:9")
        ]

    def test_the_guidance_is_for_cause_targets_only(self) -> None:
        tool = AxmViolationTool(DummyInstrumentation())
        report = InstrumentationReport(occurrences=(_site(1, WRITE_A),))
        (target,) = tool.targets(report, scope="cause")
        guidance = tool.target_guidance(target)
        assert "## Working on a cause" in guidance
        assert "first a repair that lowers the count" in guidance
        assert "an improvement, not a requirement" in guidance
        plain = RepairTarget(
            file=Path("src/report.rs"), function="f", occurrences=report.occurrences
        )
        assert tool.target_guidance(plain) == ""
