"""Unit tests for tuning.store and load_configs tuned-override integration."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from stages.stage_base import apply_run_overrides, load_configs
from tuning.store import (
    FORBIDDEN_KEYS,
    resolve_tuned,
    save_tuned,
    validate_tuned_payload,
)


@dataclass(frozen=True)
class _DummyObjective:
    lambda_kl: float = 0.0
    lambda_wd: float = 0.0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> _DummyObjective:
        return cls(**data)


@pytest.mark.parametrize("bad_key", sorted(FORBIDDEN_KEYS))
def test_forbidden_keys_rejected(bad_key: str) -> None:
    payload = {"training": {bad_key: 1}}
    with pytest.raises(ValueError, match="Forbidden"):
        validate_tuned_payload(payload)


def test_alpha_allowed_only_when_tier2_enabled() -> None:
    payload = {"adapter": {"alpha": 32}}
    with pytest.raises(ValueError, match="Forbidden"):
        validate_tuned_payload(payload, allow_alpha=False)
    validate_tuned_payload(payload, allow_alpha=True)


def test_store_round_trip(tmp_path: Path) -> None:
    overrides = {
        "training": {"learning_rate": 0.0006},
        "objective": {"lambda_kl": 0.01, "lambda_wd": 0.0},
    }
    meta = {
        "method": "a1",
        "protocol": "sequential",
        "epochs": 10,
        "batch_size": 8,
        "seq_len": 128,
        "model": "gpt2",
        "ranks_validated": [4, 8, 16],
    }
    yaml_path, meta_path = save_tuned(
        "a1", "sequential", overrides, meta, repo_root=tmp_path
    )
    assert yaml_path.is_file()
    assert meta_path.is_file()

    resolved = resolve_tuned(
        "a1",
        "sequential",
        mode="auto",
        epochs=10,
        batch_size=8,
        seq_len=128,
        model="gpt2",
        rank=16,
        repo_root=tmp_path,
    )
    assert resolved.overrides == overrides
    assert resolved.sha256 is not None
    assert resolved.warnings == []


def test_hard_staleness_falls_back_to_defaults(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    save_tuned(
        "a1",
        "sequential",
        {"training": {"learning_rate": 0.0005}},
        {"method": "a1", "protocol": "sequential", "epochs": 5},
        repo_root=tmp_path,
    )
    with caplog.at_level(logging.WARNING):
        resolved = resolve_tuned(
            "a1", "sequential", mode="auto", epochs=10, repo_root=tmp_path
        )
    assert resolved.overrides == {}
    assert any("Hard staleness mismatch" in w for w in resolved.warnings)


def test_soft_staleness_warns_but_applies(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    save_tuned(
        "a1",
        "sequential",
        {"training": {"learning_rate": 0.0005}},
        {"method": "a1", "protocol": "sequential", "epochs": 10},
        repo_root=tmp_path,
    )
    with caplog.at_level(logging.WARNING):
        resolved = resolve_tuned(
            "a1", "sequential", mode="auto", epochs=10, rank=32, repo_root=tmp_path
        )
    assert resolved.overrides == {"training": {"learning_rate": 0.0005}}
    assert any("rank=32" in w for w in resolved.warnings)


def test_load_configs_applies_tuned_and_logs(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    stage_yaml = tmp_path / "stage_a1.yaml"
    stage_yaml.write_text(
        yaml.safe_dump(
            {
                "training": {"learning_rate": 0.001},
                "objective": {"lambda_kl": 0.0, "lambda_wd": 0.0},
            }
        ),
        encoding="utf-8",
    )
    tuned_yaml = tmp_path / "tuned.yaml"
    tuned_yaml.write_text(
        yaml.safe_dump(
            {
                "training": {"learning_rate": 0.0006},
                "objective": {"lambda_kl": 0.02},
            }
        ),
        encoding="utf-8",
    )

    with caplog.at_level(logging.INFO):
        cfg = load_configs(stage_yaml, _DummyObjective, tuned=tuned_yaml)

    assert cfg.training.learning_rate == pytest.approx(0.0006)
    assert cfg.objective.lambda_kl == pytest.approx(0.02)
    assert "learning_rate" in caplog.text
    assert "(tuned)" in caplog.text

    # --tuned off disables overrides
    cfg_off = load_configs(stage_yaml, _DummyObjective, tuned="off")
    assert cfg_off.training.learning_rate == pytest.approx(0.001)
    assert cfg_off.objective.lambda_kl == pytest.approx(0.0)

    # Precedence: CLI overrides still beat tuned file
    args = SimpleNamespace(
        rank=8,
        model=None,
        output_dir=None,
        no_jit=False,
        epochs=3,
        steps=None,
        eval_batches=None,
    )
    cfg_cli = apply_run_overrides(cfg, args)
    assert cfg_cli.adapter.rank == 8
    assert cfg_cli.training.epochs == 3
    assert cfg_cli.training.learning_rate == pytest.approx(0.0006)
