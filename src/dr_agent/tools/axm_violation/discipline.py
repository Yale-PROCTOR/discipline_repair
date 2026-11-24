"""Discipline tool implementation for aliasing XOR mutation (AXM) violations."""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, override

from pydantic import BaseModel, ConfigDict

from dr_agent.models import RepairTarget
from dr_agent.tools.base import (
    SITES_FILE,
    DisciplineTool,
    Instrumentation,
    Occurrence,
    check_script,
)
from dr_agent.tools.sites import (
    cause_id,
    cause_index,
    cause_names,
    position,
    split_location,
)

if TYPE_CHECKING:
    from dr_agent.models import InstrumentationReport, TargetScope

_AXM_VIOLATION_INSTRUCTIONS = """\
# Aliasing XOR Mutation (AXM) violations

Rust references require upholding the aliasing XOR mutation invariant: data may either
have multiple shared readers (`&T`) or a single exclusive writer (`&mut T`), but never
both concurrently. Translated C code often keeps several raw pointers to the same memory
and writes through one of them while another is used later. The dynamic analysis
reports where that happens.

## What the analysis checks

It follows every pointer the program makes and remembers what it was made from:
- a copy (`q = p`), an offset or cast of `p`, a pointer to one of its fields
  (`&raw mut (*p).f`), and a pointer a call returns from `p` are each a new pointer
  made from `p`;
- storing `p` in memory (a struct field, an array element) makes a new pointer there,
  made from `p` and named after it (`<temp>`, with `_from`, when the stored value
  was a temporary, such as a cast `p as *mut T`); reading it back
  (`q = (*list).head`) makes `q` from the stored one.
"Made from" carries through: a pointer made from `q`, where `q` was made from `p`, is
made from `p` too.

The rule: a write through a pointer `w` invalidates every other pointer that covers
the bytes it writes (see below), with one exception: `w` itself and the pointers `w`
was made from stay valid. The pointers made from `w` that cover those bytes are
invalidated too, for example a copy of `w` already stored in a struct. Reads
invalidate nothing. An invalidated pointer stays invalid, and so does any pointer made
from it afterwards. Using one is a violation, even much later and in another call (the
analysis spans the whole test run); a write through one is that violation and
invalidates nothing else.

So each pointer has its own validity. An access through `x` is a violation in two
cases only: a write since `x` was made covered bytes `x` covers (and did not go
through `x` or a pointer made from `x`), or `x` was made from a pointer that was
already invalid then. `x` does not become invalid just because the pointer it was
made from does later.

Which bytes a pointer covers: a pointer to one field (`&mut (*p).f`,
`&raw mut (*p).f`) covers only that field. Writes to other fields leave it valid, and
using it outside the field is a violation too. Any other pointer covers the whole
object. So a write to a field, through any pointer, invalidates the whole-object
pointers to that object and the pointers to that field (but not the writing pointer
or the pointers that one was made from); pointers into one array conflict whatever
elements they touch.

The usual case in translated C: a pointer is stored (into a list, a tree, an output
parameter), the code goes on writing through the local it was stored from, and that
invalidates the stored copy; the next access that reads it from the structure is the
violation. An object stored in several places (a list's `head` and `tail`, a parent's
link and a cache) has one copy per place, and a write through any one of them
invalidates the others.

## Reading a site

Each entry of `sites` is one violation: `site` is where the invalidated pointer was
used (`file:line:column`), `function` the function it is in, `access` whether it read
or wrote, and `causes` why the pointer was invalid, one object per cause:
- `pointer` is the pointer used at the site, `by_site` the write that invalidated it,
  and `by_pointer` the pointer that write went through. Storing a pointer is a write
  too, to the memory it is stored in, so one location can be both where a copy was
  stored and the write of another cause.
- Each pointer's `_site` is where it was made: an assignment, a read from memory, the
  call that passed it, or, for a pointer whose origin the analysis could not follow
  (e.g. one from C code), its first use. A temporary is named `<...>`, and its `_from`
  names the pointer it was computed from. Each call of a function makes its pointers
  anew, so one name at one `_site` can be two pointers, made in two calls: a cause
  whose `pointer` and `by_pointer` have the same name and `_site` is such a pair.
- `hit` (with `hit_site`, `hit_from`) is set when the write invalidated a pointer the
  used one was made from, rather than the used one itself: typically a copy stored in
  memory, located where it was stored, while `pointer_site` is where it was read back.
- `outside`, instead of a write: the pointer was made for one field at that location,
  and the access reaches memory outside that field (a header before it, the struct
  around it, or the next fields used as an array), which a reference to the field
  cannot do.

These locations can be in other functions than the access. A part the analysis did
not record is left out, and so is a key with nothing in it, anywhere in the file: no
`hidden` means nothing is hidden. A site lists up to three cause objects, one per pair
of pointers as made at their `_site`s (a variable assigned in several places appears
once per assignment), and `more_causes` counts the rest.

`causes`, at the top level of the file, groups them: one entry per write (or field),
whatever the pointers, sorted by `only_cause_of`, highest first. `cause` names it by
where it is and the text of its line: `write at <by_site>: `<line>``, or `outside the
field borrowed at <outside>: `<line>``. Identical lines in a file are one cause,
listed at each of their locations. `only_cause_of` counts the sites fixing it alone
removes, and `sites` lists the locations of all the sites it is a cause of. A site
goes away once every cause of it is fixed. So a site's cause objects that belong to a
cause are those whose `by_site` (or `outside`) is one of that cause's locations;
`target` names the target's causes this way. `hidden` lists the
places the analysis cannot see through (see the constraints), and `observed` says when
the sites were observed.

The check (`.scripts/check_axm.sh`) runs the analysis: it builds the crate and runs the
test suite under it, but does not tell whether the tests pass. It prints the count
against the start of the attempt, the causes gone and new, and the causes now; every
site goes to `.prompts/check.json`, in the same form as `.prompts/sites.json`. A
cause is told apart by the text of its line (its `id`), not by where it is: an edit
that moves the line keeps the cause, at its new location, while an edit that changes
the line's text makes it a new cause. Take a cause as fixed only when its sites are
gone too; the count is what the gate judges.

## Repairing

Change the code so that the rule above holds for every access, with the same
behaviour. A cause is located at the write that invalidated the pointer, but the
change usually belongs elsewhere: where the pointers were made or stored (the `_site`
locations), or in the order of the writes and uses. Moving the write to another line
while it still comes after the copies are made only moves the cause.

Repairs, in the order to try them; keep the first that fits and lowers the count:
1. Reorder: make the writes before the pointer is copied or stored; or, after the
   write, take the pointer again instead of using one made before the write: read it
   back from where it is stored, or store it again from the pointer written through.
2. Write through the copy of the same object that the later accesses read back, or a
   pointer made from it, rather than through the pointer it was made from or through
   another copy.
   Where an object is stored in several places, store the other copies again from the
   one written through, or keep a single stored copy.
3. One pointer: derive every access from one pointer, computing positions from it,
   rather than keeping several pointers into the same object and writing through
   them.
4. Borrow only what is written: a pointer to the one field a write needs, which writes
   to other fields leave valid.
5. Borrow what is reached: a pointer to the whole object rather than to one field when
   the code reaches the other fields from it; consecutive fields used as an array
   become an array.
These are the common shapes, not rules: check that one fits the code before applying
it, and any repair that makes the rule hold and keeps behaviour is fine. A sign that
it does not fit: the change needs code whose only purpose is to choose which pointer
an access goes through (comparing pointer values, searching for a copy, special cases
for where an object happens to be stored). Then try the next one rather than making
the code fit this one.

A clean check and passing tests are necessary, not sufficient: the tests do not
exercise every path. Aim for the repair a reviewer would accept:
- The smallest change that removes the overlap where it starts. Prefer reducing two
  pointers to one, or reordering their uses, to copying data. Copy only when the code
  needs old values while it overwrites the same memory, and then only what it reads.
- Correct for every input the function accepts, not only for how its current callers
  happen to call it.
- The same cost: what took constant time still does. Do not replace something the
  code keeps (a pointer to an end, a count) with a walk or search that recomputes it.
- Ownership as before: what was freed is still freed, on every path, including early
  returns and error paths; what was initialised is still initialised.
- Existing functions reused rather than inlined or duplicated, and no code left
  unused that was used before.
Before finishing, read your whole change once more against these points.

## Constraints

- Work only inside the workspace named below. Nothing else on the machine is yours
  to read or change: not a copy of this project, nor the sources of the analysis,
  the check script's tooling, or the test harness and its test inputs outside the
  workspace. Run the scripts you are given; read the workspace's own code.
- Preserve observable behaviour exactly. The test suite must still pass.
- Do not hide a pointer from the analysis, e.g. by making it from an integer
  (`p as usize as *mut T`, a transmute): what is reached through it is no longer
  checked, so an attempt that adds one is rejected. The site lists name these
  places under `hidden`.
- Do not change the signature of any exported (`#[no_mangle] pub extern "C"`)
  function: those are the crate's fixed API. Keep the layout of `#[repr(C)]` types
  that exported functions use.
- Keep the change scoped to the target below and to the code at the locations its
  sites name: where each pointer was made and where the invalidating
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


def cause_location(cause: AxmCause) -> str:
    """Where a cause is fixed: the invalidating write, or the field the access
    left; "" when the analyzer recorded neither."""
    return cause.by_site or cause.outside


def cause_key(cause: AxmCause, line: str | None = None) -> str:
    """What tells a cause apart: the text of the `line` its location is on, in
    its file, so that it keeps its key when lines move; the location itself when
    the line is not known.  Identical lines in a file are one cause.  "" when
    the analyzer recorded no location."""
    location = cause_location(cause)
    if not location:
        return ""
    kind = "write" if cause.by_site else _OUTSIDE
    if line:
        file, _, _ = split_location(location)
        return f"{kind} in {file}: `{line}`"
    return f"{kind} at {location}"


def source_line(text: str) -> str:
    """A line as `cause_key` takes it: its whitespace collapsed."""
    return " ".join(text.split())


_OUTSIDE = "outside the field borrowed"

_BY_TEXT = re.compile(rf"^(write|{_OUTSIDE}) in (.+?): `(.*)`$")


def name_cause(key: str, locations: Sequence[str]) -> str:
    """`write at <locations>: `<line>``, from a `cause_key` and where the cause is
    now; the key itself when it is a location already."""
    match = _BY_TEXT.match(key)
    if match is None or not locations:
        return key
    kind, file, line = match.groups()
    first, *rest = locations
    shown = [first, *(_within(location, file) for location in rest)]
    return f"{kind} at {', '.join(shown)}: `{line}`"


def cause_file(key: str) -> str:
    """The file a `cause_key` is in."""
    match = _BY_TEXT.match(key)
    if match is not None:
        return match.group(2)
    file, _, _ = split_location(key.rpartition(" at ")[2])
    return file


def _within(location: str, file: str) -> str:
    """`line:column` of a location in `file`, the location otherwise."""
    prefix = f"{file}:"
    return location.removeprefix(prefix)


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
    cause_sites: tuple[tuple[str, ...], ...] | None = None
    """Where each of `cause_keys` is (`cause_location`), in the same order."""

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
        record.pop("cause_sites", None)
        return record

    def _keys(self) -> tuple[str, ...]:
        if self.cause_keys is not None:
            return self.cause_keys
        return tuple(dict.fromkeys(cause_key(cause) for cause in self.causes))

    def _sites(self) -> tuple[tuple[str, ...], ...]:
        if self.cause_keys is not None and self.cause_sites is not None:
            return self.cause_sites
        where: dict[str, dict[str, None]] = {key: {} for key in self._keys()}
        for cause in self.causes:
            where.setdefault(cause_key(cause), {})[cause_location(cause)] = None
        return tuple(tuple(locations) for locations in where.values())

    @override
    def causes_of(self) -> tuple[str, ...]:
        return tuple(key for key in self._keys() if key)

    @override
    def cause_locations(self) -> tuple[tuple[str, ...], ...]:
        return tuple(
            locations
            for key, locations in zip(self._keys(), self._sites(), strict=True)
            if key
        )

    @override
    @classmethod
    def cause_name(cls, cause: str, locations: Sequence[str]) -> str:
        return name_cause(cause, locations)

    @override
    def has_unlisted_causes(self) -> bool:
        if "" in self._keys():
            return True
        return self.cause_keys is None and self.more_causes > 0


_CAUSE_GUIDANCE = """\
## Working on a cause

The target is a cause: its sites go away when it is fixed, wherever they are. Start
from the pointer used at its sites and where it was made: the `_site` locations of
the cause objects whose `by_site` (or `outside`) is one of the target's locations, in
`{sites}`; for a write, also where the writing pointer was made. Follow a pointer
into the caller when it was passed in, and fix the overlap where it starts. The other
causes of the target's sites are in scope too: fixing them is what removes the sites
this cause shares with them.

Work in this order: first a repair that lowers the count (the repairs above, in their
order), then run the check. Try an idea by making the change and running the check,
rather than by working out its effect on the whole program first, and go by what the
check reports. Undo at once a change after which it reports more sites than before
the change. Once it reports fewer sites than at the start, the attempt would be
accepted: improve on it only from there, and undo a further change that leaves more
sites than the fewest the check has reported in this attempt.
If the count did not drop and the summary shows this target's cause gone but a new
cause, at another write, on the same sites, the analysis had reported only the first
write that invalidated the pointer; the next one is now visible: fix it too. When the
count did drop, fixing such a new cause is an improvement, not a requirement.
"""

_CHECK_SCRIPT = ".scripts/check_axm.sh"


class AxmViolationTool(DisciplineTool):
    """Discipline tool for resolving aliasing XOR mutation (AXM) violations."""

    name = "axm-violation"
    instructions = _AXM_VIOLATION_INSTRUCTIONS
    workspace_files = (_CHECK_SCRIPT,)
    occurrence = AxmViolationOccurrence

    def __init__(
        self,
        instrumentation: Instrumentation,
        *,
        debuginfo: bool = True,
        scope: TargetScope = "cause",
    ) -> None:
        self.instrumentation = instrumentation
        self.debuginfo = debuginfo
        self.scope = scope
        """Whether the agent's check script builds with debug info, as the gate does."""

    @override
    def report(
        self, project: Path, *, evidence: Path | None = None
    ) -> InstrumentationReport:
        return self.instrumentation.report(project, evidence=evidence)

    @override
    def scaffold_workspace(
        self, workspace: Path, *, repo_root: Path | None = None
    ) -> None:
        if repo_root is None:
            repo_root = Path(__file__).resolve().parents[4]
        script_path = workspace / _CHECK_SCRIPT
        script_path.parent.mkdir(parents=True, exist_ok=True)
        flags = "" if self.debuginfo else " --no-debuginfo"
        content = check_script(
            "axm-violation-analyzer", repo_root=repo_root, flags=flags
        )
        script_path.write_text(content, encoding="utf-8")
        script_path.chmod(0o755)

    @override
    def targets(
        self, report: InstrumentationReport, *, scope: TargetScope
    ) -> tuple[RepairTarget, ...]:
        """By cause, for `scope` "cause": first each cause that is the only cause of
        some site, the most such sites first (fixing it alone removes them); then
        the causes of each site that has several, the fewest first (no single
        one of them removes it). Sites with no located cause are left out."""
        if scope != "cause":
            return ()
        sites = sorted(report.occurrences, key=position)
        by_cause: dict[str, list[Occurrence]] = {}
        for site in sites:
            for key in site.causes_of():
                by_cause.setdefault(key, []).append(site)

        groups: list[tuple[str, ...]] = [
            (cause_id(entry),) for entry in cause_index(sites) if entry["only_cause_of"]
        ]
        together: set[tuple[str, ...]] = {
            keys
            for site in sites
            if len(keys := site.causes_of()) > 1 and not site.has_unlisted_causes()
        }
        groups.extend(sorted(together, key=lambda keys: (len(keys), keys)))
        names = cause_names(sites)
        return tuple(_cause_target(keys, by_cause, names) for keys in groups)

    @override
    def target_guidance(self, target: RepairTarget) -> str:
        if not target.causes:
            return ""
        return _CAUSE_GUIDANCE.format(sites=SITES_FILE)

    @override
    def verification_command(self, target: Any) -> str | None:
        del target  # the check covers the whole project, as the gate does
        return _CHECK_SCRIPT


def _cause_target(
    keys: tuple[str, ...],
    by_cause: dict[str, list[Occurrence]],
    names: dict[str, str],
) -> RepairTarget:
    """The target of fixing `keys`: every site they are a cause of."""
    members: dict[str, Occurrence] = {}
    for key in keys:
        for site in by_cause[key]:
            members.setdefault(site.key(), site)
    shown = tuple(names[key] for key in keys)
    return RepairTarget(
        file=Path(cause_file(keys[0])),
        function=None,
        occurrences=tuple(sorted(members.values(), key=position)),
        causes=keys,
        names=shown if shown != keys else (),
    )
