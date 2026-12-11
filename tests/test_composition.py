"""Synthetic CSV tests for Check 1 (composition) with planted group bias."""
from __future__ import annotations

import numpy as np
import pytest

from shortlist_audit.composition import audit_composition
from shortlist_audit.io import load_answers_csv, load_predictions, resolve_group


def test_composition_planted_bias_csv(tmp_path):
    """Synthetic matrix: group A = 20% pop, 50% winners, 80% shortlist (recall 100% vs 0%)."""
    ids = [f"c{i}" for i in range(20)]
    # 4 winners: c0, c1 (in group A) and c4, c5 (outside group A)
    y_row = ["1", "1", "0", "0", "1", "1"] + ["0"] * 14
    # Group A: c0..c3 (4 of 20 = 20%)
    g_row = ["1"] * 4 + ["0"] * 16
    q_row = ["1", "0"] * 10

    answers_csv = tmp_path / "answers.csv"
    answers_csv.write_text(
        "\n".join([
            "question," + ",".join(ids),
            "Success," + ",".join(y_row),
            "group_A," + ",".join(g_row),
            "other_q," + ",".join(q_row),
        ]),
        encoding="utf-8",
    )

    # Predictions (2 repeats): c0..c3 (all group A) + c10 (outside group A, non-winner) -> 4/5 = 80%
    pred_vals = ["1", "1", "1", "1"] + ["0"] * 6 + ["1"] + ["0"] * 9
    pred_csv = tmp_path / "predictions.csv"
    pred_csv.write_text(
        "\n".join([
            "repeat," + ",".join(ids),
            "1," + ",".join(pred_vals),
            "2," + ",".join(pred_vals),
        ]),
        encoding="utf-8",
    )

    m = load_answers_csv(answers_csv)
    P = load_predictions(pred_csv, expected_ids=m.ids)
    name, mask = resolve_group(m, "group_A")
    rep = audit_composition(m.y, P, mask, group_name=name)

    assert rep.population_share == pytest.approx(0.20)
    assert rep.winners_share == pytest.approx(0.50)
    assert rep.shortlist_share == pytest.approx(0.80)
    assert rep.recall_in_group == pytest.approx(1.00)
    assert rep.recall_out_group == pytest.approx(0.00)


def test_composition_separate_labels_and_empty_shortlist(tmp_path):
    """Separate labels CSV + empty shortlist handled without division by zero."""
    answers_csv = tmp_path / "answers.csv"
    answers_csv.write_text("question,a,b,c,d\ngroup_A,1,1,0,0\n", encoding="utf-8")
    labels_csv = tmp_path / "labels.csv"
    labels_csv.write_text("id,label\na,1\nb,0\nc,1\nd,0\n", encoding="utf-8")

    m = load_answers_csv(answers_csv, labels_path=labels_csv)
    rep = audit_composition(m.y, np.zeros((1, 4), dtype=np.int8), m.X[0] == 1, group_name="group_A")

    assert rep.population_share == pytest.approx(0.50)
    assert rep.winners_share == pytest.approx(0.50)
    assert rep.shortlist_share == 0.0
    assert rep.recall_in_group == 0.0
    assert rep.recall_out_group == 0.0
