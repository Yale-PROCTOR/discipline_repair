"""Discipline tool implementation for aliasing XOR mutation (AXM) violations."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, override

from pydantic import BaseModel, ConfigDict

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

## Reading an occurrence

Each occurrence names the pointer that was accessed and the write that invalidated
it: a write to the same memory through another pointer, not obtained from the first.
Both pointers are given with the location where they got their value (an assignment,
or the call that passed a parameter). The two pointers were live at the same time,
which references do not allow; the repair usually belongs where that starts, often
where the second pointer got its value, which can be in another function than the
access. A site can have several causes; each is listed.

## Constraints

- Work only inside the workspace named below. A copy of this project may exist
  elsewhere on the machine; it is not yours to read or change.
- Preserve observable behaviour exactly. The test suite must still pass.
- Do not change the signature of any exported (`#[no_mangle] pub extern "C"`)
  function. This crate is a library and its public API is fixed.
- Keep the change scoped to the target below and to the code at the locations its
  occurrences name: where each pointer got its value and where the invalidating
  write is. These can be in other functions or files than the target; change them
  when that is where the two pointers start to overlap. Do not restructure
  unrelated code, reformat the file, or 'improve' anything you were not asked about.
"""


MAX_CAUSES = 3
"""Causes listed per site; the rest are counted."""


class AxmCause(BaseModel):
    """Why the pointer accessed at a site was invalid.

    `by_site` is the invalidating write; `pointer` is the accessed pointer and
    `by_pointer` the one the write went through, each with the location where it
    got its value. A temporary also names the pointer it derives from
    (`pointer_from`, `by_pointer_from`). Any part the analyzer did not record is
    empty.
    """

    model_config = ConfigDict(frozen=True)

    by_site: str = ""
    pointer: str = ""
    pointer_site: str = ""
    by_pointer: str = ""
    by_pointer_site: str = ""
    pointer_from: str = ""
    by_pointer_from: str = ""


def _pointer(name: str, site: str, derived_from: str = "") -> str | None:
    """A pointer as the agent can find it: its name and where it got its value.

    A temporary has no name to find; the named pointer it derives from stands in.
    """
    if name.startswith("<"):
        shown = "a temporary"
        if derived_from and not derived_from.startswith("<"):
            shown += f" derived from `{derived_from}`"
    elif name:
        shown = f"`{name}`"
    else:
        shown = "a pointer" if site else ""
    if not shown:
        return None
    return f"{shown}, which got its value at {site}" if site else shown


class AxmViolationOccurrence(Occurrence):
    """AXM (aliasing XOR mutation) violation observed at runtime."""

    access: str = "read"
    causes: tuple[AxmCause, ...] = ()
    more_causes: int = 0
    """Causes beyond those in `causes`, which keeps at most `MAX_CAUSES`."""

    def details(self, indent: str = "  ") -> str:
        """The access and its causes, one per line, without the site."""
        pointers = {
            _pointer(c.pointer, c.pointer_site, c.pointer_from) for c in self.causes
        }
        shared = pointers.pop() if len(pointers) == 1 else None
        if not self.causes:
            return f"invalid {self.access} dereference"

        lines = [f"invalid {self.access}" + (f" through {shared}" if shared else "")]
        for cause in self.causes:
            write = (
                f"invalidated by a write at {cause.by_site}"
                if cause.by_site
                else "invalidated by a write"
            )
            by = _pointer(
                cause.by_pointer, cause.by_pointer_site, cause.by_pointer_from
            )
            if by:
                write += f" through {by}"
            own = (
                None
                if shared
                else _pointer(cause.pointer, cause.pointer_site, cause.pointer_from)
            )
            lines.append(indent + (f"through {own}: {write}" if own else write))
        if self.more_causes:
            plural = "s" if self.more_causes > 1 else ""
            lines.append(f"{indent}and {self.more_causes} more cause{plural}")
        return "\n".join(lines)

    @override
    def describe(self) -> str:
        return f"{self.span.identity()} -- {self.details()}"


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
