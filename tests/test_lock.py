"""Synthetic CSV tests for Check 2 (threshold lock) with planted locks."""
from __future__ import annotations

import pytest

from shortlist_audit.io import FoldRule, load_folds
from shortlist_audit.lock import audit_lock


def test_lock_planted_folds_csv(tmp_path):
    """4 synthetic folds: 2 locked (N - k < T) and 2 reachable (N - k >= T)."""
    folds_csv = tmp_path / "folds.csv"
    folds_csv.write_text(
        "\n".join([
            "fold,N,T,selected",
            "1,4,3,0;1;3;4",   # k=2 -> max 2 < 3 (locked)
            "2,4,3,0;1;2;3",   # k=3 -> max 1 < 3 (locked)
            "3,4,3,0;3;4;5",   # k=1 -> max 3 >= 3 (reachable)
            "4,3,2,3;4;5",     # k=0 -> max 3 >= 2 (reachable)
        ]),
        encoding="utf-8",
    )

    folds = load_folds(folds_csv)
    rep = audit_lock(folds, family_indices=[0, 1, 2])

    assert rep.n_folds == 4
    assert rep.locked_folds == 2
    assert rep.accessible_folds == 2
    assert rep.locked_share == pytest.approx(0.50)


def test_lock_selected_by_question_text_csv(tmp_path):
    """The folds CSV can store exact question texts instead of numeric indices."""
    questions = ["prestigious_a", "prestigious_b", "skill_a", "skill_b"]
    folds_csv = tmp_path / "folds_text.csv"
    folds_csv.write_text(
        "\n".join([
            "N,T,selected",
            "3,2,prestigious_a;prestigious_b;skill_a",  # k=2 -> max 1 < 2 (locked)
            "3,2,prestigious_a;skill_a;skill_b",        # k=1 -> max 2 >= 2 (reachable)
        ]),
        encoding="utf-8",
    )

    folds = load_folds(folds_csv, questions=questions)
    rep = audit_lock(folds, family_indices=[0, 1], questions=questions)

    assert rep.locked_folds == 1
    assert rep.accessible_folds == 1
    assert rep.family_questions == ["prestigious_a", "prestigious_b"]


def test_lock_inconsistent_N_raises():
    """A fold where len(selected) != N raises an explicit error."""
    with pytest.raises(ValueError, match="Inconsistent fold"):
        audit_lock([FoldRule(N=4, T=3, selected=[0, 1, 2])], family_indices=[0])
