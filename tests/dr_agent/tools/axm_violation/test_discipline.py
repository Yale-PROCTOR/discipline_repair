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
    def report(self, project: Path) -> InstrumentationReport:
        del project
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
    def test_both_pointers_are_named_with_where_they_got_their_value(self) -> None:
        occ = _occurrence(
            AxmCause(
                by_site="src/heap.rs:68:5",
                pointer="least_tree",
                pointer_site="src/heap.rs:278:5",
                by_pointer="tree",
                by_pointer_site="src/heap.rs:246:5",
            )
        )
        assert occ.describe() == (
            "line=282,column=23 -- invalid read through `least_tree`, "
            "which got its value at src/heap.rs:278:5\n"
            "  invalidated by a write at src/heap.rs:68:5 through `tree`, "
            "which got its value at src/heap.rs:246:5"
        )

    def test_each_cause_has_its_own_line(self) -> None:
        occ = _occurrence(
            AxmCause(by_site="src/lib.rs:10:5", pointer="q", by_pointer="p"),
            AxmCause(by_site="src/lib.rs:12:5", pointer="q", by_pointer="r"),
        )
        assert occ.describe().splitlines()[1:] == [
            "  invalidated by a write at src/lib.rs:10:5 through `p`",
            "  invalidated by a write at src/lib.rs:12:5 through `r`",
        ]

    def test_a_site_reached_through_two_pointers_names_each(self) -> None:
        occ = _occurrence(
            AxmCause(by_site="src/lib.rs:10:5", pointer="q"),
            AxmCause(by_site="src/lib.rs:10:5", pointer="s"),
        )
        assert occ.describe().splitlines() == [
            "line=282,column=23 -- invalid read",
            "  through `q`: invalidated by a write at src/lib.rs:10:5",
            "  through `s`: invalidated by a write at src/lib.rs:10:5",
        ]

    def test_a_temporary_is_not_named(self) -> None:
        """The agent cannot find a local called `<temp>`."""
        occ = _occurrence(AxmCause(by_site="src/lib.rs:10:5", pointer="<temp>"))
        assert "invalid read through a temporary" in occ.describe()

    def test_a_temporary_is_named_after_the_pointer_it_derives_from(self) -> None:
        occ = _occurrence(
            AxmCause(
                by_site="src/lib.rs:81:21",
                pointer="<temp>",
                pointer_site="src/lib.rs:83:39",
                pointer_from="raw",
                by_pointer="<temp>",
                by_pointer_site="src/lib.rs:81:22",
                by_pointer_from="raw",
            )
        )
        assert occ.describe().splitlines()[1] == (
            "  invalidated by a write at src/lib.rs:81:21 through a temporary "
            "derived from `raw`, which got its value at src/lib.rs:81:22"
        )
        assert (
            occ.describe()
            .splitlines()[0]
            .endswith(
                "invalid read through a temporary derived from `raw`, "
                "which got its value at src/lib.rs:83:39"
            )
        )

    def test_a_temporary_derived_from_a_temporary_is_not_named(self) -> None:
        occ = _occurrence(
            AxmCause(by_site="src/lib.rs:10:5", pointer="<temp>", pointer_from="<temp>")
        )
        assert (
            occ.describe().splitlines()[0].endswith("invalid read through a temporary")
        )

    def test_causes_beyond_the_listed_ones_are_counted(self) -> None:
        occ = _occurrence(AxmCause(by_site="src/lib.rs:10:5"), more=2)
        assert occ.describe().splitlines()[-1] == "  and 2 more causes"

    def test_without_causes_only_the_access_is_described(self) -> None:
        occ = AxmViolationOccurrence(
            file=Path("src/lib.rs"), span=Span(line=10, column=5), access="write"
        )
        assert occ.describe() == "line=10,column=5 -- invalid write dereference"


def test_axm_violation_tool_conforms_to_protocol() -> None:
    tool: DisciplineTool = AxmViolationTool(DummyInstrumentation())
    assert tool.name == "axm-violation"
    assert "Aliasing XOR Mutation" in tool.instructions
    assert tool.report(Path()).is_clean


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
    assert (
        tool.verification_command(target_with_fn)
        == ".scripts/check_axm.sh --function fma_array"
    )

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
