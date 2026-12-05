import math

import pytest

from tuning import OBJECTIVES, SPACES
from tuning.spaces import (
    apply_params,
    default_params,
    default_trial_params,
    param_distance,
)
from tuning.targets import extract_targets
from tuning.trials import stage_yaml


@pytest.mark.parametrize("method", ["a1", "a2", "a3"])
def test_defaults_are_inside_the_space(method):
    for p in SPACES[method]:
        if p.kind == "cat":
            assert p.default in p.choices
        elif p.kind == "log":
            assert p.low <= p.default <= p.high
        else:  # log0: default may be exactly 0 (off)
            assert p.default == 0.0 or p.low <= p.default <= p.high
    assert set(default_params(method)) == {p.name for p in SPACES[method]}


def test_default_trial_params_encode_off_switches():
    enc = default_trial_params("a1")
    assert enc["lambda_kl__on"] is False and "lambda_kl" not in enc
    assert enc["lr"] == 1e-3


def test_a2_aux_weights_are_strictly_positive():
    for p in SPACES["a2"]:
        if p.name in ("lambda_hid", "lambda_cp", "lambda_stab"):
            assert p.kind == "log" and p.low > 0


def test_apply_params_writes_the_stage_yaml_paths():
    cfg = stage_yaml(
        "a2",
        {
            **default_params("a2"),
            "lr": 5e-4,
            "ff_dim": 128,
            "lambda_cp": 0.2,
            "predict_delta": True,
        },
    )
    assert cfg["training"]["learning_rate"] == 5e-4
    assert cfg["objective"]["cpc"]["weight"] == 0.2
    assert cfg["objective"]["hid"]["predictor"]["ff_dim"] == 128
    assert cfg["objective"]["hid"]["predictor"]["predict_delta"] is True
    a3 = stage_yaml("a3", {**default_params("a3"), "infer_steps": 8})
    assert a3["a3_hybrid"]["infer_steps"] == 8
    with pytest.raises(KeyError):
        apply_params("a1", {}, {"eta_z": 0.1})


def test_param_distance():
    d = default_params("a3")
    assert param_distance("a3", d, d) == 0.0
    assert param_distance("a3", d, {**d, "infer_steps": 8}) == 1.0


def _results(**extra):
    base = {
        "domains": ["x", "y"],
        "base_loss": [3.5, 3.7],
        "loss": [[3.4, 3.6], [3.0, 3.2]],
        "kl": [[0, 0], [0.1, 0.3]],
    }
    return {**base, **extra}


def test_extract_a1_means_last_row_over_domains():
    t = extract_targets("a1", _results())
    assert t["task"] == pytest.approx(3.1)
    assert t["kl"] == pytest.approx(0.2)
    assert t["base_task"] == pytest.approx(3.6)


def test_extract_a2_and_a3_and_missing_values():
    r = _results(
        a2_diagnostics={
            "final": {
                "x": {"pred_rel_mean": 0.4, "cpc_ref": 2.0},
                "y": {"pred_rel_mean": 0.6, "cpc_ref": 1.0},
            }
        }
    )
    t = extract_targets("a2", r)
    assert t["hid"] == pytest.approx(0.5) and t["cpc"] == pytest.approx(1.5)
    with pytest.raises(ValueError, match="cpc_ref"):
        extract_targets(
            "a2",
            _results(
                a2_diagnostics={
                    "final": {"x": {"pred_rel_mean": 0.4}, "y": {"pred_rel_mean": 0.6}}
                }
            ),
        )
    r3 = _results(
        a3_heldout={"final": {"x": {"pc_unscaled": 1.0}, "y": {"pc_unscaled": 3.0}}}
    )
    assert extract_targets("a3", r3)["pc"] == pytest.approx(2.0)
    with pytest.raises(ValueError, match="pc_unscaled"):
        extract_targets("a3", _results())


def test_non_finite_targets_are_rejected():
    bad = _results()
    bad["loss"] = [[3.4, 3.6], [math.nan, 3.2]]
    with pytest.raises(ValueError, match="non-finite"):
        extract_targets("a1", bad)


def test_objectives_match_the_plan():
    assert OBJECTIVES == {
        "a1": ("task", "kl"),
        "a2": ("task", "hid", "cpc"),
        "a3": ("task", "pc"),
    }


def test_reference_arm_needs_no_auxiliary_targets():
    t = extract_targets("a2", _results(), arm="a1_mode")
    assert set(t) == {"task", "kl", "base_task"}
