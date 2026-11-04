from __future__ import annotations

import os
import re
from pathlib import Path
from typing import override

from dr_agent.models import InstrumentationReport, RepairTarget
from dr_agent.tools.axm_violation.discipline import (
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


def test_axm_violation_occurrence_fields_and_describe() -> None:
    occ = AxmViolationOccurrence(
        file=Path("src/lib.rs"),
        span=Span(line=42, column=15),
        access="read",
        by_site="src/lib.rs:38:9",
        tag_id=2,
        by_tag=1,
    )
    assert occ.access == "read"
    assert occ.by_site == "src/lib.rs:38:9"
    assert occ.tag_id == 2
    assert occ.by_tag == 1
    assert occ.describe() == (
        "line=42,column=15 -- invalid read dereference "
        "(invalidated by write at src/lib.rs:38:9)"
    )

    occ_no_bysite = AxmViolationOccurrence(
        file=Path("src/lib.rs"),
        span=Span(line=10, column=5),
        access="write",
    )
    assert occ_no_bysite.describe() == "line=10,column=5 -- invalid write dereference"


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
