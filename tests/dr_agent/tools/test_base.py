from __future__ import annotations

from pathlib import Path
from typing import Any, override

from dr_agent.models import InstrumentationReport, RepairTarget
from dr_agent.tools.base import (
    CHECK_LOG_FILE,
    CHECK_SITES_FILE,
    SITES_FILE,
    DisciplineTool,
    Instrumentation,
    Occurrence,
    Span,
    check_script,
    normalise_path,
)


class DummyTool(DisciplineTool):
    name = "dummy"
    instructions = "Dummy instructions"

    @override
    def report(
        self, project: Path, *, evidence: Path | None = None
    ) -> InstrumentationReport:
        del project, evidence
        return InstrumentationReport()

    @override
    def scaffold_workspace(
        self, workspace: Path, *, repo_root: Path | None = None
    ) -> None:
        pass

    @override
    def verification_command(self, target: Any) -> str | None:
        return "echo ok"


class TestSpanCoercion:
    def test_scalar_offset(self) -> None:
        assert Span.model_validate(42).start == 42

    def test_pair_becomes_bounds(self) -> None:
        span = Span.model_validate([10, 20])
        assert (span.start, span.end) == (10, 20)

    def test_mapping_passes_through(self) -> None:
        span = Span.model_validate({"line": 81, "column": 9})
        assert (span.line, span.column) == (81, 9)

    def test_opaque_string_is_kept_verbatim(self) -> None:
        span = Span.model_validate("81:9-81:38")
        assert span.raw == "81:9-81:38"
        assert span.identity() == "81:9-81:38"

    def test_uninterpretable_sequence_is_not_lost(self) -> None:
        span = Span.model_validate(["a", "b", "c"])
        assert span.raw is not None


class TestOccurrenceParsing:
    def test_unknown_fields_are_preserved(self) -> None:
        occurrence = Occurrence.model_validate(
            {
                "file": "src/lib.rs",
                "span": [81, 110],
                "hits": 4096,
                "pointer": "dst",
            }
        )
        assert occurrence.extra == {"hits": 4096, "pointer": "dst"}

    def test_known_fields_are_not_swept_into_extra(self) -> None:
        occurrence = Occurrence.model_validate(
            {
                "file": "src/lib.rs",
                "span": 81,
                "function": "cp_ptr",
            }
        )
        assert occurrence.function == "cp_ptr"
        assert occurrence.extra == {}

    def test_key_normalises_path_spelling(self) -> None:
        plain = Occurrence.model_validate({"file": "src/lib.rs", "span": 81})
        dotted = Occurrence.model_validate({"file": "./src/lib.rs", "span": 81})
        assert plain.key() == dotted.key()

    def test_distinct_sites_have_distinct_keys(self) -> None:
        first = Occurrence.model_validate({"file": "src/lib.rs", "span": 81})
        second = Occurrence.model_validate({"file": "src/lib.rs", "span": 141})
        assert first.key() != second.key()

    def test_describe_returns_span_identity(self) -> None:
        occ = Occurrence(
            file=Path("src/lib.rs"),
            span=Span(line=10, column=5),
        )
        assert occ.describe() == "line=10,column=5"


class TestSiteIdentityUnderDrift:
    @staticmethod
    def site(line: int, column: int, function: str | None = "cp_inflate") -> Occurrence:
        return Occurrence.model_validate(
            {
                "file": "src/lib.rs",
                "span": {"line": line, "column": column},
                "function": function,
            }
        )

    def test_key_survives_a_line_shift(self) -> None:
        assert self.site(494, 20).key() == self.site(497, 20).key()

    def test_columns_distinguish_sites_within_one_function(self) -> None:
        assert self.site(494, 20).key() != self.site(506, 31).key()

    def test_functions_distinguish_sites_at_one_column(self) -> None:
        assert self.site(142, 9, "cp_ptr").key() != self.site(494, 9).key()

    def test_ordinal_disambiguates_a_shared_function_and_column(self) -> None:
        first = self.site(494, 20)
        second = first.model_copy(update={"ordinal": 1})
        assert first.key() != second.key()

    def test_identity_falls_back_to_the_span_without_a_function(self) -> None:
        unattributed = self.site(494, 20, None)
        assert unattributed.key() == "src/lib.rs@line=494,column=20"


def test_normalise_path_strips_leading_dots() -> None:
    assert normalise_path(Path("./src/lib.rs")) == "src/lib.rs"


def test_discipline_tool_subclasses() -> None:
    assert issubclass(DummyTool, DisciplineTool)
    tool: DisciplineTool = DummyTool()
    assert tool.name == "dummy"
    assert tool.instructions == "Dummy instructions"
    assert tool.report(Path()).is_clean


def test_instrumentation_subclasses() -> None:
    class SimpleInstrumentation(Instrumentation):
        name = "simple"

        @override
        def report(
            self, project: Path, *, evidence: Path | None = None
        ) -> InstrumentationReport:
            del project, evidence
            return InstrumentationReport()

    assert issubclass(SimpleInstrumentation, Instrumentation)
    inst: Instrumentation = SimpleInstrumentation()
    assert inst.name == "simple"
    assert inst.report(Path()).is_clean


def test_the_check_script_compares_against_the_start_and_keeps_the_rest() -> None:
    """The agent reads in the script where each output goes."""
    script = check_script("axm-violation-analyzer", repo_root=Path("/repo"))
    assert "axm-violation-analyzer --rust-project" in script
    assert f'--since "$PROJECT_DIR/{SITES_FILE}"' in script
    assert f'--sites "$PROJECT_DIR/{CHECK_SITES_FILE}"' in script
    assert f'--log-file "$PROJECT_DIR/{CHECK_LOG_FILE}"' in script
    assert "--function" not in script


def test_a_tool_has_no_targets_or_guidance_of_its_own_by_default() -> None:
    """Every site is then grouped by file or function, with no extra text."""

    class Plain(DisciplineTool):
        name = "plain"
        instructions = ""

        @override
        def report(
            self, project: Path, *, evidence: Path | None = None
        ) -> InstrumentationReport:
            return InstrumentationReport()

        @override
        def scaffold_workspace(
            self, workspace: Path, *, repo_root: Path | None = None
        ) -> None:
            pass

        @override
        def verification_command(self, target: object) -> str | None:
            return None

    site = Occurrence(file=Path("src/a.rs"), span=Span(line=1, column=1))
    report = InstrumentationReport(occurrences=(site,))
    target = RepairTarget(file=Path("src/a.rs"), function=None, occurrences=(site,))
    assert Plain().targets(report, scope="cause") == ()
    assert Plain().target_guidance(target) == ""
