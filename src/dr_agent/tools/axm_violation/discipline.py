"""Discipline tool implementation for aliasing XOR mutation (AXM) violations."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, override

from dr_agent.tools.base import DisciplineTool, Instrumentation, Occurrence

if TYPE_CHECKING:
    from dr_agent.models import InstrumentationReport

_AXM_VIOLATION_INSTRUCTIONS = """\
# Aliasing XOR Mutation (AXM) violations

Rust references require upholding the aliasing XOR mutation invariant: data may either
have multiple shared readers (`&T`) or a single exclusive writer (`&mut T`), but never
both concurrently.

In translated C code, raw pointers often alias each other while performing interleaved
writes. When an invalidated pointer is subsequently dereferenced (read or written),
the dynamic analysis flags an AXM violation.

The repair is to restructure the pointer access patterns to satisfy Rust borrow rules:
1. Split borrows: if pointers access disjoint regions or fields, ensure the borrow
   checker can verify their independence (e.g. using disjoint slice indexing or
   separate subfields).
2. Use non-overlapping indexing: instead of multiple aliased mutable pointers, keep a
   single base slice or buffer and index into it.
3. Eliminate interleaved writes across aliases: ensure writes finish before derived
   aliases are read, or avoid retaining multiple active references to the same memory.

## Constraints

- Work only inside the workspace named below. A copy of this project may exist
  elsewhere on the machine; it is not yours to read or change.
- Preserve observable behaviour exactly. The test suite must still pass.
- Do not change the signature of any exported (`#[no_mangle] pub extern "C"`)
  function. This crate is a library and its public API is fixed.
- Keep the change scoped to the target below. Do not restructure unrelated code,
  reformat the file, or 'improve' anything you were not asked about.
"""


class AxmViolationOccurrence(Occurrence):
    """AXM (aliasing XOR mutation) violation observed at runtime."""

    access: str = "read"
    by_site: str = ""
    by_tag: int | None = None
    tag_id: int | None = None

    @override
    def describe(self) -> str:
        site_info = f" (invalidated by write at {self.by_site})" if self.by_site else ""
        return f"{self.span.identity()} -- invalid {self.access} dereference{site_info}"


_CHECK_SCRIPT = ".scripts/check_axm.sh"


class AxmViolationTool(DisciplineTool):
    """Discipline tool for resolving aliasing XOR mutation (AXM) violations."""

    name = "axm-violation"
    instructions = _AXM_VIOLATION_INSTRUCTIONS
    workspace_files = (_CHECK_SCRIPT,)

    def __init__(
        self, instrumentation: Instrumentation, *, debuginfo: bool = True
    ) -> None:
        self.instrumentation = instrumentation
        self.debuginfo = debuginfo
        """Whether the agent's check script builds with debug info, as the gate does."""

    @override
    def report(self, project: Path) -> InstrumentationReport:
        return self.instrumentation.report(project)

    @override
    def scaffold_workspace(
        self, workspace: Path, *, repo_root: Path | None = None
    ) -> None:
        if repo_root is None:
            repo_root = Path(__file__).resolve().parents[4]
        script_path = workspace / _CHECK_SCRIPT
        script_path.parent.mkdir(parents=True, exist_ok=True)
        flags = "" if self.debuginfo else " --no-debuginfo"
        content = f"""\
#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(dirname "$(realpath "${{BASH_SOURCE[0]}}")")"
PROJECT_DIR="$(realpath "$SCRIPT_DIR/..")"
DR_AGENT_REPO="${{PROCTOR_DR_AGENT_ROOT:-{repo_root}}}"

exec uv run --directory "$DR_AGENT_REPO" \\
    axm-violation-analyzer --rust-project "$PROJECT_DIR"{flags} "$@"
"""
        script_path.write_text(content, encoding="utf-8")
        script_path.chmod(0o755)

    @override
    def verification_command(self, target: Any) -> str | None:
        cmd = _CHECK_SCRIPT
        if getattr(target, "function", None):
            cmd += f" --function {target.function}"
        return cmd
