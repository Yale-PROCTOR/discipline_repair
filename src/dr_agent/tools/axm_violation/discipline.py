"""Discipline tool implementation for aliasing XOR mutation (AXM) violations."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, override

from pydantic import BaseModel, ConfigDict

from dr_agent.tools.base import (
    DisciplineTool,
    Instrumentation,
    Occurrence,
)

if TYPE_CHECKING:
    from dr_agent.models import InstrumentationReport

_AXM_VIOLATION_INSTRUCTIONS = """\
# Aliasing XOR Mutation (AXM) violations

Rust references require upholding the aliasing XOR mutation invariant: data may either
have multiple shared readers (`&T`) or a single exclusive writer (`&mut T`), but never
both concurrently.

In translated C code, raw pointers often alias each other while performing interleaved
writes. When an invalidated pointer is subsequently dereferenced (read or written),
or a pointer obtained from a struct field is used outside that field, the dynamic
analysis flags an AXM violation.

## Reading a site

Each entry of `sites` is one place where an invalid access happened: `site` is its
location (`file:line:column`), `function` the function it is in, `access` whether it
read or wrote, and `causes` why the pointer it went through was invalid, one object
per cause:
- `by_site` is the write that invalidated the pointer, and `by_pointer` the pointer
  that write went through; `pointer` is the pointer accessed at the site.
- Each pointer's `_site` is where it got its value: an assignment, the call that
  passed it, or, for a pointer whose origin the analysis could not follow (e.g. one
  from C code), its first use. A temporary is named `<...>`, and its `_from` names
  the pointer it was computed from.
- `hit` (with `hit_site`, `hit_from`) names the pointer the accessed one was obtained
  from, when the write invalidated that one rather than the accessed pointer itself.
- `outside`, instead of a write: the pointer was obtained from a struct field at that
  location, and the access reaches memory outside that field (a header before it,
  the struct around it, or the next fields used as an array), which a reference to
  the field cannot do.

These locations can be in other functions than the access. A part the analysis did
not record is left out. Up to three causes are listed per site and `more_causes`
counts the rest, which mostly differ only in the pointers; `causes` at the top level
indexes every cause of every site by where it is fixed.

## Repairing

Goal: after the repair, while an object is written through one pointer, no other
pointer to it is in use; pointers that only read may coexist. A violation means two
pointers to the same memory were live together while one of them wrote; the repair
removes that overlap without changing behaviour. Reason from the code at the
locations an occurrence names: where each pointer got its value, and where the write
is.

How the analysis judges a repair: a pointer obtained from another (by an offset, a
cast, a copy, or a call that returns it) counts as the same borrow, so it overlaps
its source and its siblings even when they touch different elements. So does a
pointer stored in memory (a struct field, an array element) and read back: it is the
pointer that was stored, and an occurrence locates it where it was stored. Pointers
to different objects never overlap; within one object, only distinct struct fields
are told apart. A repair that still writes through one such pointer while another is
in use is reported again.

Some repairs that have worked for code like this, if one fits:
- Derive every access from one pointer, computing positions from it, rather than
  keeping a pointer per part or per role.
- End the use of one pointer before the other is written through: finish the writes
  first, or take the pointer again afterwards.
- Change what is borrowed: point to the whole object rather than one field to reach
  the others; turn consecutive fields used as an array into an array.
They are not the only ones; any repair that reaches the goal and keeps behaviour is
fine.

A clean check and passing tests are necessary, not sufficient: the tests do not
exercise every path. Aim for the repair a reviewer would accept:
- The smallest change that removes the overlap where it starts. Prefer reducing two
  pointers to one, or reordering their uses, to copying data. Copy only when the code
  needs old values while it overwrites the same memory, and then only what it reads.
- Correct for every input the function accepts, not only for how its current callers
  happen to call it.
- Ownership as before: what was freed is still freed, on every path, including early
  returns and error paths; what was initialised is still initialised.
- Existing functions reused rather than inlined or duplicated, and no code left
  unused that was used before.
Before finishing, read your whole change once more against these points.

## Constraints

- Work only inside the workspace named below. Nothing else on the machine is yours
  to read or change: not a copy of this project, nor the sources of the analysis,
  the check script's tooling or the tests.
- Preserve observable behaviour exactly. The test suite must still pass.
- Do not hide a pointer from the analysis, e.g. by making it from an integer
  (`p as usize as *mut T`, a transmute): what is reached through it is no longer
  checked, so such a repair is rejected. The site lists name these places under
  `hidden`.
- Do not change the signature of any exported (`#[no_mangle] pub extern "C"`)
  function: those are the crate's fixed API. Keep the layout of `#[repr(C)]` types
  that exported functions use.
- Keep the change scoped to the target below and to the code at the locations its
  sites name: where each pointer got its value and where the invalidating
  write is, and to what those changes require to compile and keep behaviour: the
  declaration of a struct or parameter you change, and its other uses. These can be
  in other functions or files than the target; change them when that is where the
  two pointers start to overlap. Do not restructure unrelated code, reformat the
  file, or 'improve' anything you were not asked about.
"""


MAX_CAUSES = 3
"""Causes listed per site; the rest are counted."""


class AxmCause(BaseModel):
    """Why the pointer accessed at a site was invalid.

    `by_site` is the invalidating write; `pointer` is the accessed pointer and
    `by_pointer` the one the write went through, each with the location where it
    got its value. A temporary also names the pointer it derives from
    (`pointer_from`, `by_pointer_from`). When the write invalidated a pointer the
    accessed one derives from, rather than the accessed one itself, `hit` names it
    (with `hit_site`, `hit_from`). Instead of a write, `outside` is set when the
    access left the field the pointer was borrowed from, at that location. Any
    part the analyzer did not record is empty.
    """

    model_config = ConfigDict(frozen=True)

    by_site: str = ""
    pointer: str = ""
    pointer_site: str = ""
    by_pointer: str = ""
    by_pointer_site: str = ""
    pointer_from: str = ""
    by_pointer_from: str = ""
    hit: str = ""
    hit_site: str = ""
    hit_from: str = ""
    outside: str = ""


def _pointer(name: str, site: str, derived_from: str = "") -> str | None:
    """A pointer as the agent can find it: its name and where it got its value.

    A temporary has no name to find; the named pointer it derives from stands in.
    """
    if name.startswith("<"):
        shown = "a temporary"
        if derived_from and not derived_from.startswith("<"):
            shown += f" from `{derived_from}`"
    elif name:
        shown = f"`{name}`"
    else:
        shown = "a pointer" if site else ""
    if not shown:
        return None
    return f"{shown} ({site})" if site else shown


def _accessed(cause: AxmCause) -> str | None:
    """The accessed pointer and, when the write invalidated another, that one."""
    own = _pointer(cause.pointer, cause.pointer_site, cause.pointer_from)
    hit = _pointer(cause.hit, cause.hit_site, cause.hit_from)
    if hit is None:
        return own
    return f"{own or 'a pointer'}, derived from {hit}"


def _cause(cause: AxmCause) -> str:
    """`caused by the write at <loc> through <pointer> (<loc>)`, or the field
    the access left."""
    if cause.outside:
        return f"outside the field it was borrowed from at {cause.outside}"
    line = "caused by the write"
    if cause.by_site:
        line += f" at {cause.by_site}"
    writer = _pointer(cause.by_pointer, cause.by_pointer_site, cause.by_pointer_from)
    return f"{line} through {writer}" if writer else line


def cause_key(cause: AxmCause) -> str:
    """Where a cause is fixed: the invalidating write, or the field the access
    left; "" when the analyzer recorded neither."""
    if cause.by_site:
        return f"write at {cause.by_site}"
    if cause.outside:
        return f"outside the field borrowed at {cause.outside}"
    return ""


class AxmViolationOccurrence(Occurrence):
    """AXM (aliasing XOR mutation) violation observed at runtime."""

    access: str = "read"
    causes: tuple[AxmCause, ...] = ()
    more_causes: int = 0
    """Causes beyond those in `causes`, which keeps at most `MAX_CAUSES`."""

    cause_keys: tuple[str, ...] | None = None
    """`cause_key` of every distinct cause, including those beyond `causes`: many
    of those differ only in the pointers, not in where they are fixed.  None when
    the report did not record them (then only `causes` is known)."""

    def details(self, indent: str = "  ") -> str:
        """The access and its causes, one per line, without the site.

        What every cause shares (the accessed pointer, and the one it derives
        from) is on the first line; otherwise each cause line starts with it.
        """
        if not self.causes:
            return f"invalid {self.access} dereference"
        accessed = [_accessed(c) for c in self.causes]
        shared = accessed[0] if len(set(accessed)) == 1 else None

        first = f"invalid {self.access}"
        if shared:
            first += f" through {shared}"
        lines = [first]
        for cause, own in zip(self.causes, accessed, strict=True):
            line = _cause(cause)
            if not shared and own:
                line = f"through {own}: {line}"
            lines.append(indent + line)
        if self.more_causes:
            plural = "s" if self.more_causes > 1 else ""
            lines.append(f"{indent}and {self.more_causes} more cause{plural}")
        return "\n".join(lines)

    @override
    def describe(self) -> str:
        return f"{self.location()}: {self.details()}"

    @override
    def record(self) -> dict[str, Any]:
        record = super().record()
        # The parts of a cause the analyzer did not record are empty: left out.
        record["causes"] = [
            cause.model_dump(mode="json", exclude_defaults=True)
            for cause in self.causes
        ]
        if not self.more_causes:
            record.pop("more_causes", None)
        # Already in the cause index of the document the record goes to.
        record.pop("cause_keys", None)
        return record

    def _keys(self) -> tuple[str, ...]:
        if self.cause_keys is not None:
            return self.cause_keys
        return tuple(dict.fromkeys(cause_key(cause) for cause in self.causes))

    @override
    def causes_of(self) -> tuple[str, ...]:
        return tuple(key for key in self._keys() if key)

    @override
    def has_unlisted_causes(self) -> bool:
        if "" in self._keys():
            return True
        return self.cause_keys is None and self.more_causes > 0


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
