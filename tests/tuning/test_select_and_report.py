"""Unit tests for tuning.select (ties, rank averaging, constraints) and tuning.report."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tuning.report import generate_comparison_report
from tuning.select import CandidateEval, select_candidate


def test_select_redistributes_weights_when_forgetting_tied() -> None:
    c1 = CandidateEval(
        candidate_id="t1",
        overrides={},
        by_rank={
            4: [{"ce": 2.9, "kl": 0.20, "forgetting": 0.0}],
            16: [{"ce": 2.9, "kl": 0.20, "forgetting": 0.0}],
        },
    )
    c2 = CandidateEval(
        candidate_id="t2",
        overrides={},
        by_rank={
            4: [{"ce": 3.2, "kl": 0.02, "forgetting": 0.0}],
            16: [{"ce": 3.2, "kl": 0.02, "forgetting": 0.0}],
        },
    )
    base = {
        4: {"ce": 3.5, "kl": 0.1, "forgetting": 0.0},
        16: {"ce": 3.5, "kl": 0.1, "forgetting": 0.0},
    }
    res = select_candidate(
        [c1, c2],
        protocol="sequential",
        baseline_by_rank=base,
        sigma_by_obj={"ce": 0.05, "kl": 0.01, "forgetting": 0.0},
    )
    assert "forgetting" in res.tied_objectives
    assert res.effective_weights["forgetting"] == 0.0
    assert res.effective_weights["ce"] + res.effective_weights["kl"] == pytest.approx(1.0)
    assert res.winner_id == "t1"


def test_select_disqualifies_candidate_exceeding_ce_guard() -> None:
    bad_ce = CandidateEval(
        candidate_id="bad",
        overrides={},
        by_rank={16: [{"ce": 4.0, "kl": 0.01, "forgetting": 0.0}]},
    )
    good_ce = CandidateEval(
        candidate_id="good",
        overrides={},
        by_rank={16: [{"ce": 3.4, "kl": 0.08, "forgetting": 0.0}]},
    )
    base = {16: {"ce": 3.5, "kl": 0.05, "forgetting": 0.0}}
    res = select_candidate(
        [bad_ce, good_ce],
        protocol="sequential",
        baseline_by_rank=base,
        sigma_by_obj={"ce": 0.05, "kl": 0.01, "forgetting": 0.0},
    )
    assert "bad" in res.disqualified_ids
    assert res.winner_id == "good"


def test_report_includes_stability_note_and_sigma(tmp_path: Path) -> None:
    tuned_run = tmp_path / "tuned" / "r1"
    untuned_run = tmp_path / "untuned" / "r1"
    tuned_run.mkdir(parents=True)
    untuned_run.mkdir(parents=True)

    (tuned_run / "results.json").write_text(
        json.dumps({"loss": [[2.8]], "kl": [[0.05]], "mean_forgetting": [None, 0.01]}),
        encoding="utf-8",
    )
    (untuned_run / "results.json").write_text(
        json.dumps({"loss": [[3.2]], "kl": [[0.05]], "mean_forgetting": [None, 0.02]}),
        encoding="utf-8",
    )

    md = generate_comparison_report(
        tuned_dir=tmp_path / "tuned",
        untuned_dir=tmp_path / "untuned",
        sigma_ce=0.05,
        sigma_kl=0.01,
        sigma_forgetting=0.01,
        protocol="sequential",
    )
    assert "stability/overfitting penalty" in md
    assert "0.0500" in md
