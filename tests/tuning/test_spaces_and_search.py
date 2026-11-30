"""Unit tests for tuning.spaces, tuning.objective, and dry-run/search plumbing."""

from __future__ import annotations

import pytest

from tuning.objective import ce_constraint_value, compute_calibration_stats
from tuning.spaces import (
    default_trial_params,
    load_search_space,
    materialize_trial_config,
    sampled_to_overrides,
)
from tuning.trial_runner import TrialObjectives


@pytest.mark.parametrize(
    ("method", "expected_dims", "expected_trials"),
    [
        ("a1", 3, 60),
        ("a2", 8, 160),
        ("a3", 6, 120),
    ],
)
def test_search_space_dimensions_and_budgets(
    method: str, expected_dims: int, expected_trials: int
) -> None:
    space = load_search_space(method)
    assert space.num_dims == expected_dims
    assert space.default_budget == expected_trials


def test_gated_param_off_sets_zero() -> None:
    space = load_search_space("a1")
    sampled = default_trial_params(space)
    sampled["lambda_kl_enabled"] = False
    sampled["lambda_kl_val"] = 0.25
    overrides = sampled_to_overrides(space, sampled)
    assert overrides["objective"]["lambda_kl"] == 0.0

    sampled["lambda_kl_enabled"] = True
    overrides_on = sampled_to_overrides(space, sampled)
    assert overrides_on["objective"]["lambda_kl"] == pytest.approx(0.25)


def test_materialize_trial_config_does_not_mutate_base() -> None:
    space = load_search_space("a1")
    base = {"training": {"learning_rate": 0.001}, "objective": {"lambda_kl": 0.0}}
    sampled = default_trial_params(space)
    sampled["learning_rate"] = 0.0002
    mat = materialize_trial_config(base, space, sampled)
    assert mat["training"]["learning_rate"] == pytest.approx(0.0002)
    assert base["training"]["learning_rate"] == pytest.approx(0.001)


def test_calibration_and_ce_constraint() -> None:
    outcomes = [
        TrialObjectives(ce=3.0, kl=0.1, forgetting=0.0),
        TrialObjectives(ce=3.1, kl=0.12, forgetting=0.0),
        TrialObjectives(ce=2.9, kl=0.08, forgetting=0.0),
    ]
    stats = compute_calibration_stats(
        method="a1",
        protocol="sequential",
        ranks=[4, 8, 16],
        n_seeds=3,
        outcomes=outcomes,
        wall_times_s=[1.0, 1.2, 1.1],
    )
    assert stats.forgetting_uninformative is True
    assert stats.sigma_ce > 0
    assert ce_constraint_value(3.05, baseline_ce=3.0, sigma_ce=stats.sigma_ce) < 0
    assert ce_constraint_value(3.50, baseline_ce=3.0, sigma_ce=stats.sigma_ce) > 0
