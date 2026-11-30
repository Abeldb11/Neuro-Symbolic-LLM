"""Unit tests for tuning.trial_runner and runner CLI flags."""

from __future__ import annotations

import math

import pytest

from experiments import run_stage_a1, run_stage_a2, run_stage_a3
from tuning.trial_runner import extract_validation_objectives


def test_extract_validation_objectives_sequential() -> None:
    results = {
        "loss": [[3.5, 3.6], [3.2, 3.4]],
        "kl": [[0.1, 0.2], [0.15, 0.25]],
        "mean_forgetting": [None, 0.05],
        "test": {"d1": {"loss": 99.0}},  # must be ignored (R1)
    }
    obj = extract_validation_objectives(results, protocol="sequential")
    assert obj.ce == pytest.approx(3.3)
    assert obj.kl == pytest.approx(0.2)
    assert obj.forgetting == pytest.approx(0.05)


def test_extract_validation_objectives_joint() -> None:
    results = {
        "loss": [[3.1, 3.3]],
        "kl": [[0.04, 0.06]],
        "mean_forgetting": [None],
    }
    obj = extract_validation_objectives(results, protocol="joint")
    assert obj.ce == pytest.approx(3.2)
    assert obj.kl == pytest.approx(0.05)
    assert obj.forgetting is None


def test_extract_validation_objectives_rejects_nan() -> None:
    results = {
        "loss": [[math.nan]],
        "kl": [[0.1]],
        "mean_forgetting": [None, 0.0],
    }
    with pytest.raises(ValueError, match="Non-finite"):
        extract_validation_objectives(results, protocol="sequential")


@pytest.mark.parametrize("mod", [run_stage_a1, run_stage_a2, run_stage_a3])
def test_runners_accept_skip_test_and_tuned_flags(mod) -> None:
    args = mod.parse_args(["--skip-test", "--tuned", "off"])
    assert args.skip_test is True
    assert args.tuned == "off"

    default_args = mod.parse_args([])
    assert default_args.skip_test is False
    assert default_args.tuned == "auto"
