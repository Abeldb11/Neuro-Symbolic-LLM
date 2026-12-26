"""Unit tests for the external metrics in metrics/performance.py.
"""

import math

import jax.numpy as jnp
import pytest

from metrics.performance import (
    calibration_stats,
    ece_from_stats,
    expected_calibration_error,
    kl_to_base,
    mean_forgetting,
    mean_seen_loss,
    paired_deltas,
    sample_mean_std,
    token_accuracy,
)


def _logits(preds, vocab=4, strength=10.0):
    """[1,T,V] logits whose argmax at position t is preds[t]."""
    out = jnp.zeros((1, len(preds), vocab))
    for t, p in enumerate(preds):
        out = out.at[0, t, p].set(strength)
    return out


def test_token_accuracy_is_causal_and_ignores_masked_labels():
    labels = jnp.array([[0, 1, 2, 3]])
    # position t predicts label t+1; last position is never scored
    assert float(token_accuracy(_logits([1, 2, 3, 0]), labels)) == 1.0
    assert float(token_accuracy(_logits([1, 2, 0, 0]), labels)) == pytest.approx(2 / 3)
    masked = jnp.array([[0, 1, -100, 3]])
    # only targets 1 and 3 are scored; predictions 1 and 3 are right
    assert float(token_accuracy(_logits([1, 0, 3, 0]), masked)) == 1.0


def test_token_accuracy_all_masked_is_zero_not_nan():
    labels = jnp.full((1, 4), -100)
    assert float(token_accuracy(_logits([0, 0, 0, 0]), labels)) == 0.0


def test_token_accuracy_rejects_bad_shapes():
    with pytest.raises(ValueError):
        token_accuracy(jnp.zeros((2, 3)), jnp.zeros((2, 3), dtype=jnp.int32))


def test_kl_is_zero_for_identical_and_positive_otherwise():
    labels = jnp.array([[0, 1, 2, 3]])
    base = _logits([1, 2, 3, 0], strength=3.0)
    assert float(kl_to_base(base, base, labels)) == pytest.approx(0.0, abs=1e-6)
    assert float(kl_to_base(base, _logits([0, 0, 0, 0], strength=3.0), labels)) > 0.0


def test_kl_with_labels_ignores_masked_positions():
    base = _logits([1, 2, 3, 0], strength=3.0)
    adapted = base.at[0, 1].set(jnp.array([5.0, 0.0, 0.0, 0.0]))  # differs at t=1
    full = jnp.array([[0, 1, 2, 3]])
    masked = jnp.array([[0, 1, -100, 3]])  # target of position 1 is masked
    assert float(kl_to_base(base, adapted, full)) > 0.0
    assert float(kl_to_base(base, adapted, masked)) == pytest.approx(0.0, abs=1e-6)


def test_kl_validates_shapes():
    with pytest.raises(ValueError):
        kl_to_base(jnp.zeros((1, 3, 4)), jnp.zeros((1, 3, 5)))
    with pytest.raises(ValueError):
        kl_to_base(jnp.zeros((1, 3, 4)), jnp.zeros((1, 3, 4)), jnp.zeros((1, 2)))


def test_ece_known_value_and_pooling_matches_single_pass():
    # 4 tokens, confidence ~1.0, accuracy 50% -> ECE ~0.5
    labels = jnp.array([[0, 1, 1, 1, 1]])
    logits = _logits([1, 1, 0, 0, 0], vocab=3, strength=20.0)
    assert float(expected_calibration_error(logits, labels)) == pytest.approx(
        0.5, abs=1e-3
    )
    # pooling sufficient statistics over two halves == one pass over the whole
    a = calibration_stats(logits, labels)
    pooled = ece_from_stats(*(x + x for x in a))
    assert float(pooled) == pytest.approx(
        float(expected_calibration_error(logits, labels)), abs=1e-6
    )


def test_ece_rejects_zero_bins():
    with pytest.raises(ValueError):
        calibration_stats(_logits([0, 0]), jnp.array([[0, 0]]), bins=0)


def test_mean_seen_loss_averages_only_seen_tasks_and_skips_nan():
    loss = jnp.array([[1.0, jnp.nan, jnp.nan], [2.0, 4.0, jnp.nan]])
    assert float(mean_seen_loss(loss, 0)) == pytest.approx(1.0)
    assert float(mean_seen_loss(loss, 1)) == pytest.approx(3.0)
    assert math.isnan(float(mean_seen_loss(jnp.full((2, 2), jnp.nan), 1)))


def test_forgetting_on_losses_is_increase_over_best_seen():
    # task 0: best 1.0 then 3.0 -> +2.0 ; task 1: best 2.0 then 2.5 -> +0.5
    loss = jnp.array([[1.0, 9.0, 9.0], [2.0, 2.0, 9.0], [3.0, 2.5, 1.0]])
    got = float(mean_forgetting(loss, 2, higher_is_better=False))
    assert got == pytest.approx((2.0 + 0.5) / 2)


def test_forgetting_is_negative_when_loss_improves():
    loss = jnp.array([[2.0, 9.0], [1.0, 1.0]])
    assert float(mean_forgetting(loss, 1, higher_is_better=False)) == pytest.approx(
        -1.0
    )


def test_forgetting_is_undefined_at_t0_and_nan_without_finite_history():
    with pytest.raises(ValueError):
        mean_forgetting(jnp.ones((2, 2)), 0)
    all_nan = jnp.full((2, 2), jnp.nan)
    assert math.isnan(float(mean_forgetting(all_nan, 1, higher_is_better=False)))


def test_paired_deltas_pair_by_seed_and_exclude_reference():
    values = {"a1": {0: 1.0, 1: 2.0}, "a2": {0: 0.5, 1: 2.5, 2: 9.0}}
    out = paired_deltas(values, "a1")
    assert out == {"a2": {0: -0.5, 1: 0.5}}
    with pytest.raises(KeyError):
        paired_deltas(values, "missing")


def test_sample_mean_std_uses_ddof_one():
    assert sample_mean_std([]) == (None, None)
    assert sample_mean_std([2.0]) == (2.0, None)
    mean, std = sample_mean_std([1.0, 3.0])
    assert mean == 2.0 and std == pytest.approx(math.sqrt(2))