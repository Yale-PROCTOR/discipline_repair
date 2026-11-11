"""Discipline tool implementation for negative pointer offsets."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, override

from dr_agent.tools.base import DisciplineTool, Instrumentation, Occurrence

if TYPE_CHECKING:
    from dr_agent.models import InstrumentationReport

_PTR_OFFSET_INSTRUCTIONS = """\
# Negative pointer offsets

C allows pointer arithmetic with negative offsets. Rust slices require non-negative
indices, so code that walks a pointer backwards cannot be converted to safe slice
indexing as written, and a naive conversion introduces runtime panics.

The repair is to stop moving a raw pointer and instead keep the original base
pointer fixed while tracking the current position as a separate integer offset.
Every access then computes a non-negative index relative to that base.

This prepares the code for a later type-directed translation, which can turn a
pointer into a slice only if every access through it is a non-negative index from a
fixed base. So the only pointer arithmetic the repaired code may keep is a
non-negative forward move from that base (`base.add(i)`, or `base.offset(i)` with
`i >= 0`). Moving backward under another name (`sub`, `wrapping_sub`,
`wrapping_offset`, the `byte_` methods, `add` of a negative cast) is still reported.
Address arithmetic (`with_addr`, `map_addr`, casting pointers to integers and back)
defeats that translation entirely: do not introduce it.

Note that an offset argument may be negative even when the resulting pointer never
precedes the base -- a cursor that alternately advances and retreats while drifting
forward overall is the common case. Such code is still in scope: the negative
*offset* is what blocks the conversion, regardless of where the pointer ends up.

## Reading a site

Each entry of `sites` is one backward move observed at runtime: `site` is its
location (`file:line:column`), `function` the function it is in, `value` the move as a
signed count (elements, or bytes for the `byte_` methods) and `method` the pointer
method that made it, when the analysis recorded it.

## Constraints

- Work only inside the workspace named below. A copy of this project may exist
  elsewhere on the machine; it is not yours to read or change.
- Preserve observable behaviour exactly. The test suite must still pass.
- Do not change the signature of any exported (`#[no_mangle] pub extern "C"`)
  function. This crate is a library and its public API is fixed.
- Keep the change scoped to the target below. Do not restructure unrelated code,
  reformat the file, or 'improve' anything you were not asked about.
- If the base pointer is not reachable from inside the offending function -- for
  instance it is only known to the caller -- stop and say so rather than inventing
  a wrapper. That case is handled elsewhere.
"""


class PtrOffsetOccurrence(Occurrence):
    """Negative pointer offset occurrence observed at runtime."""

    value: int
    """The backward move as a signed count: elements, or bytes for the `byte_`
    methods."""
    method: str | None = None
    """The pointer method that moved backward (`offset`, `sub`, `byte_add`, ...);
    absent from logs of runtimes that tracked `offset` alone.  Not part of
    `key()`: a repair that only renames the method has not removed the site."""

    @override
    def describe(self) -> str:
        via = f" via `{self.method}`" if self.method else ""
        return f"{self.span.identity()} -- offset value `{self.value}`{via}"


_CHECK_SCRIPT = ".scripts/check_offsets.sh"


class PtrOffsetTool(DisciplineTool):
    """Discipline tool for negative pointer offsets."""

    name = "ptr-offset"
    instructions = _PTR_OFFSET_INSTRUCTIONS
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
    ptr-offset-analyzer --rust-project "$PROJECT_DIR"{flags} "$@"
"""
        script_path.write_text(content, encoding="utf-8")
        script_path.chmod(0o755)

    @override
    def verification_command(self, target: Any) -> str | None:
        cmd = _CHECK_SCRIPT
        if getattr(target, "function", None):
            cmd += f" --function {target.function}"
        return cmd
