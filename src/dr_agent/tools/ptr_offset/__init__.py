"""Negative pointer offset discipline repair and dynamic instrumentation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from dr_agent.tools.ptr_offset.discipline import PtrOffsetOccurrence, PtrOffsetTool

if TYPE_CHECKING:
    from dr_agent.tools.ptr_offset.analyzer import PtrOffsetAnalyzer

__all__ = [
    "PtrOffsetAnalyzer",
    "PtrOffsetOccurrence",
    "PtrOffsetTool",
]


def __getattr__(name: str) -> Any:
    if name == "PtrOffsetAnalyzer":
        from dr_agent.tools.ptr_offset.analyzer import PtrOffsetAnalyzer

        return PtrOffsetAnalyzer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
