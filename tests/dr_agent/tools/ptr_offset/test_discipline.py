from __future__ import annotations

import os
import re
from pathlib import Path
from typing import override

import pytest

from dr_agent.models import InstrumentationReport, RepairTarget
from dr_agent.tools.base import DisciplineTool, Instrumentation, Span
from dr_agent.tools.ptr_offset.discipline import PtrOffsetOccurrence, PtrOffsetTool


class DummyInstrumentation(Instrumentation):
    name = "dummy-ptr"

    @override
    def report(
        self, project: Path, *, evidence: Path | None = None
    ) -> InstrumentationReport:
        del project, evidence
        return InstrumentationReport()


def test_ptr_offset_occurrence_requires_value() -> None:
    with pytest.raises(ValueError, match="value"):
        PtrOffsetOccurrence.model_validate({"file": "src/lib.rs", "span": 1})

    occ = PtrOffsetOccurrence(
        file=Path("src/lib.rs"), span=Span(line=81, column=12), value=-558
    )
    assert occ.value == -558
    assert occ.describe() == "src/lib.rs:81:12: offset value `-558`"


def test_ptr_offset_occurrence_names_its_method() -> None:
    occ = PtrOffsetOccurrence(
        file=Path("src/lib.rs"),
        span=Span(line=81, column=12),
        value=-4,
        method="byte_sub",
    )
    assert occ.describe() == "src/lib.rs:81:12: offset value `-4` via `byte_sub`"


def test_renaming_the_method_keeps_the_site() -> None:
    """A repair that turns `offset(-1)` into `sub(1)` has not removed the site."""

    def occurrence(method: str) -> PtrOffsetOccurrence:
        return PtrOffsetOccurrence(
            file=Path("src/lib.rs"),
            span=Span(line=81, column=12),
            value=-1,
            function="walk",
            method=method,
        )

    assert occurrence("offset").key() == occurrence("sub").key()


def test_ptr_offset_tool_conforms_to_protocol() -> None:
    tool: DisciplineTool = PtrOffsetTool(DummyInstrumentation())
    assert tool.name == "ptr-offset"
    assert "Negative pointer offsets" in tool.instructions
    assert tool.report(Path()).is_clean


def test_ptr_offset_tool_scaffolding(tmp_path: Path) -> None:
    tool = PtrOffsetTool(DummyInstrumentation())
    tool.scaffold_workspace(tmp_path, repo_root=tmp_path / "repo")

    script = tmp_path / ".scripts" / "check_offsets.sh"
    assert script.exists()
    assert os.access(script, os.X_OK)
    content = script.read_text()
    assert "ptr-offset-analyzer" in content
    assert f'DR_AGENT_REPO="${{PROCTOR_DR_AGENT_ROOT:-{tmp_path / "repo"}}}"' in content


def test_ptr_offset_tool_scaffolding_default_repo_root(tmp_path: Path) -> None:
    tool = PtrOffsetTool(DummyInstrumentation())
    tool.scaffold_workspace(tmp_path)

    script = tmp_path / ".scripts" / "check_offsets.sh"
    assert script.exists()
    content = script.read_text()
    assert "ptr-offset-analyzer" in content
    match = re.search(r'DR_AGENT_REPO="\$\{PROCTOR_DR_AGENT_ROOT:-([^"}]+)\}"', content)
    assert match is not None
    assert (Path(match.group(1)) / "pyproject.toml").is_file()


def test_ptr_offset_tool_verification_command() -> None:
    tool = PtrOffsetTool(DummyInstrumentation())

    target_with_fn = RepairTarget(
        file=Path("src/lib.rs"),
        function="dequantize",
        occurrences=(),
    )
    # The whole project, as the gate counts it: no --function.
    assert tool.verification_command(target_with_fn) == ".scripts/check_offsets.sh"

    target_without_fn = RepairTarget(
        file=Path("src/lib.rs"),
        function=None,
        occurrences=(),
    )
    assert tool.verification_command(target_without_fn) == ".scripts/check_offsets.sh"


def test_the_check_script_follows_the_debug_info_setting(tmp_path: Path) -> None:
    """The agent's checks must build as the gate's do, or each call rebuilds."""
    for debuginfo in (True, False):
        PtrOffsetTool(DummyInstrumentation(), debuginfo=debuginfo).scaffold_workspace(
            tmp_path, repo_root=tmp_path / "repo"
        )
        content = (tmp_path / ".scripts" / "check_offsets.sh").read_text()
        assert ("--no-debuginfo" in content) is not debuginfo
