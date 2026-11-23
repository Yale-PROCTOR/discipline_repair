from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from dr_agent.config import RunConfig, layout


def test_run_config_defaults(tmp_path: Path) -> None:
    config = RunConfig(
        rust_project=tmp_path / "in",
        output=tmp_path / "out",
    )
    assert config.agent == "opencode"
    assert config.model is None
    assert config.max_attempts_per_target == 2
    assert config.ptr_offset_group_by == "file"
    assert config.axm_group_by == "cause"
    assert config.debuginfo is True
    assert set(config.tools) <= {"ptr-offset", "axm-violation"}
    assert config.test_runner == "testinfra"


def test_run_config_via_model_validate(tmp_path: Path) -> None:
    raw = {
        "rust_project": str(tmp_path / "in"),
        "output": str(tmp_path / "out"),
        "agent": "fake",
        "model": "test-model-1",
        "max_attempts_per_target": 4,
    }
    config = RunConfig.model_validate(raw)
    assert config.agent == "fake"
    assert config.model == "test-model-1"
    assert config.max_attempts_per_target == 4


def test_run_config_refuses_unknown_keys(tmp_path: Path) -> None:
    """A typo or an outdated name must not silently fall back to a default."""
    with pytest.raises(ValidationError, match="analyzer_root"):
        RunConfig.model_validate(
            {
                "rust_project": tmp_path / "in",
                "output": tmp_path / "out",
                "analyzer_root": tmp_path / "ptr",
            }
        )


def test_run_config_under(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    config = RunConfig.under(
        run_dir,
        rust_project=tmp_path / "in",
        agent="fake",
        model="test-model-2",
        max_attempts_per_target=3,
    )
    places = layout(run_dir)
    assert config.output == places.project
    assert config.artifacts_dir == places.artifacts
    assert config.workdir == places.workdir
    assert config.agent == "fake"
    assert config.model == "test-model-2"
    assert config.max_attempts_per_target == 3


def test_run_config_validates_agent(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="Input should be"):
        RunConfig.model_validate(
            {
                "rust_project": tmp_path / "in",
                "output": tmp_path / "out",
                "agent": "invalid_agent",
            }
        )


def test_run_config_validates_test_runner(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="Input should be"):
        RunConfig.model_validate(
            {
                "rust_project": tmp_path / "in",
                "output": tmp_path / "out",
                "test_runner": "invalid_runner",
            }
        )


def test_run_config_accepts_agent_alias_names(tmp_path: Path) -> None:
    config = RunConfig(
        rust_project=tmp_path / "in",
        output=tmp_path / "out",
        agent="claude",
    )
    assert config.agent == "claude"


def test_run_config_validates_group_by(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="Input should be"):
        RunConfig.model_validate(
            {
                "rust_project": tmp_path / "in",
                "output": tmp_path / "out",
                "axm_group_by": "module",
            }
        )


def test_function_targets_need_debug_info(tmp_path: Path) -> None:
    """Without it no function is recovered and every target is file level."""
    with pytest.raises(ValidationError, match="needs debuginfo"):
        RunConfig(
            rust_project=tmp_path / "in",
            output=tmp_path / "out",
            axm_group_by="function",
            debuginfo=False,
        )


def test_file_targets_do_without_debug_info(tmp_path: Path) -> None:
    config = RunConfig(
        rust_project=tmp_path / "in", output=tmp_path / "out", debuginfo=False
    )
    assert config.debuginfo is False


class TestReplayFor:
    """Which recorded reports a tool replays in place of its analyzer."""

    def test_a_tool_replays_its_own_list(self, tmp_path: Path) -> None:
        config = RunConfig(
            rust_project=tmp_path / "in",
            output=tmp_path / "out",
            replay=(tmp_path / "shared.json",),
            ptr_offset_replay=(tmp_path / "ptr.json",),
            axm_replay=(tmp_path / "axm-0.json", tmp_path / "axm-1.json"),
        )
        assert config.replay_for("ptr-offset") == (tmp_path / "ptr.json",)
        assert config.replay_for("axm-violation") == (
            tmp_path / "axm-0.json",
            tmp_path / "axm-1.json",
        )

    def test_without_one_it_replays_the_shared_list(self, tmp_path: Path) -> None:
        config = RunConfig(
            rust_project=tmp_path / "in",
            output=tmp_path / "out",
            replay=(tmp_path / "shared.json",),
            axm_replay=(tmp_path / "axm.json",),
        )
        assert config.replay_for("ptr-offset") == (tmp_path / "shared.json",)

    def test_without_any_it_runs_live(self, tmp_path: Path) -> None:
        config = RunConfig(
            rust_project=tmp_path / "in",
            output=tmp_path / "out",
            axm_replay=(tmp_path / "axm.json",),
        )
        assert config.replay_for("ptr-offset") == ()
