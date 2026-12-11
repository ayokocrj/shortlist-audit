"""End-to-end CLI tests (composition, lock, ablation) on synthetic CSV files."""
from __future__ import annotations

import json

import numpy as np

from shortlist_audit.cli import main


def _write_synthetic_dataset(tmp_path):
    """Create a small synthetic CSV dataset (40 candidates) with predictions and folds."""
    n = 40
    ids = [f"c{i:02d}" for i in range(n)]
    y = np.zeros(n, dtype=np.int8)
    y[0:8] = 1
    y[20:28] = 1

    q_group = np.zeros(n, dtype=np.int8)
    q_group[0:20] = 1

    q_p1 = np.zeros(n, dtype=np.int8)
    q_p1[0:8] = 1
    q_p1[8:10] = 1

    q_s1 = np.zeros(n, dtype=np.int8)
    q_s1[0:8] = 1
    q_s1[20:28] = 1
    q_s1[10:14] = 1
    q_s1[28:32] = 1

    def _row(name, arr):
        return name + "," + ",".join(str(int(v)) for v in arr)

    answers = tmp_path / "answers.csv"
    answers.write_text(
        "\n".join([
            "question," + ",".join(ids),
            _row("Success", y),
            _row("ivy league group", q_group),
            _row("prestigious badge", q_p1),
            _row("neutral skill", q_s1),
        ]),
        encoding="utf-8",
    )

    preds = tmp_path / "predictions.csv"
    preds.write_text(
        "\n".join([
            "repeat," + ",".join(ids),
            "1," + ",".join(str(int(v)) for v in q_p1),
        ]),
        encoding="utf-8",
    )

    folds = tmp_path / "folds.csv"
    folds.write_text(
        "\n".join([
            "fold,N,T,selected",
            "1,3,2,0;1;2",  # k=2 -> max 1 < 2 (locked)
            "2,2,1,0;2",    # k=1 -> max 1 >= 1 (reachable)
        ]),
        encoding="utf-8",
    )
    return answers, preds, folds


def test_cli_all_three_subcommands_json(tmp_path, capsys):
    answers, preds, folds = _write_synthetic_dataset(tmp_path)

    assert main(["composition", "--answers", str(answers), "--predictions", str(preds), "--group", "ivy league", "--json"]) == 0
    comp = json.loads(capsys.readouterr().out)
    assert comp["shortlist_share"] == 1.0
    assert comp["population_share"] == 0.5

    assert main(["lock", "--answers", str(answers), "--folds", str(folds), "--keywords", "prestigious", "ivy league", "--json"]) == 0
    lock = json.loads(capsys.readouterr().out)
    assert lock["locked_folds"] == 1
    assert lock["accessible_folds"] == 1

    assert main([
        "ablation",
        "--answers", str(answers),
        "--keywords", "prestigious", "ivy league",
        "--group", "ivy league",
        "--repeats", "1",
        "--splits", "4",
        "--inner-splits", "3",
        "--similarity", "none",
        "--floor", "0.1",
        "--n-boot", "100",
        "--json",
    ]) == 0
    abl = json.loads(capsys.readouterr().out)
    assert abl["n_questions_before"] == 3
    assert abl["n_questions_after"] == 1
    assert abl["composition_after"]["shortlist_share"] == 0.5
