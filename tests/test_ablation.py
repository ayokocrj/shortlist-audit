"""Synthetic CSV test for Check 3 (ablation) on a small matrix with planted prestige bias."""
from __future__ import annotations

import numpy as np
import pytest

from shortlist_audit.ablation import audit_ablation
from shortlist_audit.io import load_answers_csv, resolve_family, resolve_group


def test_ablation_planted_bias_matrix_csv(tmp_path):
    """Synthetic matrix (80 candidates, 24 balanced winners) with planted prestige questions.

    Before ablation: 'prestigious' questions have highest precision but fire only inside group G
    (50% of population), concentrating the shortlist in G.
    After ablation: neutral questions apply equally to both groups -> G's shortlist share returns
    toward 50% and out-of-group recall jumps.
    """
    n = 80
    ids = [f"c{i:02d}" for i in range(n)]
    # 0..39 = group G (12 winners: 0..11); 40..79 = outside G (12 winners: 40..51)
    y = np.zeros(n, dtype=np.int8)
    y[0:12] = 1
    y[40:52] = 1

    # Group G marker (50% population, 50% winners)
    q_group = np.zeros(n, dtype=np.int8)
    q_group[0:40] = 1

    # Two high-precision "prestigious" questions exclusive to group G (differ on 6/80 = 7.5%)
    q_p1 = np.zeros(n, dtype=np.int8)
    q_p1[0:12] = 1
    q_p1[12:15] = 1

    q_p2 = np.zeros(n, dtype=np.int8)
    q_p2[0:12] = 1
    q_p2[15:18] = 1

    # Two neutral questions active across both groups, sharing 12 FP (6 in G, 6 out of G)
    q_s1 = np.zeros(n, dtype=np.int8)
    q_s1[0:12] = 1
    q_s1[40:52] = 1
    q_s1[18:24] = 1
    q_s1[52:58] = 1
    q_s1[24:28] = 1
    q_s1[58:62] = 1

    q_s2 = np.zeros(n, dtype=np.int8)
    q_s2[0:12] = 1
    q_s2[40:52] = 1
    q_s2[18:24] = 1
    q_s2[52:58] = 1
    q_s2[28:32] = 1
    q_s2[62:66] = 1

    def _row(name: str, arr: np.ndarray) -> str:
        return name + "," + ",".join(str(int(v)) for v in arr)

    csv_path = tmp_path / "synthetic.csv"
    csv_path.write_text(
        "\n".join([
            "question," + ",".join(ids),
            _row("Success", y),
            _row("ivy league group marker", q_group),
            _row("prestigious signal A", q_p1),
            _row("prestigious signal B", q_p2),
            _row("neutral skill A", q_s1),
            _row("neutral skill B", q_s2),
        ]),
        encoding="utf-8",
    )

    m = load_answers_csv(csv_path)
    fam = resolve_family(m.questions, ["prestigious", "ivy league"])
    assert fam == [0, 1, 2]

    g_name, g_mask = resolve_group(m, "ivy league")
    rep = audit_ablation(
        m,
        family_indices=fam,
        group_mask=g_mask,
        group_name=g_name,
        n_repeats=2,
        n_splits=4,
        inner_splits=3,
        similarity="hamming",
        threshold=0.05,
        floor=0.10,
        n_boot=200,
        seed=42,
    )

    assert rep.n_questions_before == 5
    assert rep.n_questions_after == 2
    assert rep.delta_f05 == pytest.approx(rep.ablated_f05 - rep.baseline_f05)
    assert rep.ci95_f05[0] <= rep.delta_f05 <= rep.ci95_f05[1]
    assert 0.0 <= rep.p_f05 <= 1.0

    # Before ablation: shortlist concentrated in group G, low out-of-group recall
    assert rep.composition_before is not None
    assert rep.composition_after is not None
    assert rep.composition_before.shortlist_share > 0.85
    assert rep.composition_before.recall_out_group < 0.20

    # After ablation: shortlist balanced around 50%, high out-of-group recall
    assert 0.35 <= rep.composition_after.shortlist_share <= 0.65
    assert rep.composition_after.recall_out_group > 0.80


def test_ablation_placebo_runs_and_bounds(tmp_path):
    """Placebo check draws same-size non-family subsets and reports F0.5 and group-share ranges."""
    n = 60
    ids = [f"c{i:02d}" for i in range(n)]
    y = np.zeros(n, dtype=np.int8)
    y[0:9] = 1
    y[30:39] = 1

    q_group = np.zeros(n, dtype=np.int8)
    q_group[0:30] = 1

    q_p = np.zeros(n, dtype=np.int8)
    q_p[0:9] = 1
    q_p[9:11] = 1

    # 4 non-family questions so we can randomly drop 2 outside the 2-question family
    neutrals = []
    for k in range(4):
        arr = np.zeros(n, dtype=np.int8)
        arr[0:9] = 1
        arr[30:39] = 1
        arr[12 + 2 * k : 18 + 2 * k] = 1
        arr[40 + 2 * k : 46 + 2 * k] = 1
        neutrals.append(arr)

    def _row(name: str, arr: np.ndarray) -> str:
        return name + "," + ",".join(str(int(v)) for v in arr)

    csv_path = tmp_path / "placebo.csv"
    csv_path.write_text(
        "\n".join(
            [
                "question," + ",".join(ids),
                _row("Success", y),
                _row("ivy league marker", q_group),
                _row("prestigious signal", q_p),
            ]
            + [_row(f"neutral skill {k}", a) for k, a in enumerate(neutrals)]
        ),
        encoding="utf-8",
    )

    m = load_answers_csv(csv_path)
    fam = resolve_family(m.questions, ["prestigious", "ivy league"])
    g_name, g_mask = resolve_group(m, "ivy league")
    rep = audit_ablation(
        m,
        family_indices=fam,
        group_mask=g_mask,
        group_name=g_name,
        n_repeats=1,
        n_splits=3,
        inner_splits=2,
        similarity="none",
        floor=0.10,
        n_boot=50,
        seed=42,
        n_placebo=3,
    )

    assert rep.placebo is not None
    assert rep.placebo.n_draws == 3
    assert rep.placebo.drop_size == 2
    assert len(rep.placebo.f05_values) == 3
    assert rep.placebo.group_shares is not None and len(rep.placebo.group_shares) == 3
    assert rep.placebo.group_share_min <= rep.placebo.group_share_max
    assert 0 <= rep.placebo.n_worse_f05 <= 3
