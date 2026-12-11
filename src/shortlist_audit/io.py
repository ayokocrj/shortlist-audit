"""CSV loaders (with .npz compatibility) for answer matrices, labels, predictions, and folds."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class AnswerMatrix:
    """Binary response matrix (questions x candidates) with 0/1 labels."""

    X: np.ndarray          # (Q, F) int8, 1 = yes, 0 = no or blank
    y: np.ndarray          # (F,) int8, 1 = positive / winner
    questions: list[str]   # question text in row order
    ids: list[str]         # candidate ids in column order


@dataclass(frozen=True)
class FoldRule:
    """Voting rule for one fold: at least T positive answers among N selected questions."""

    N: int
    T: int
    selected: list[int]    # row indices into the answer matrix


def _to_binary(values: np.ndarray) -> np.ndarray:
    """Convert '0', '1', or '' cells to int8 (blank counted as 0)."""
    clean = np.char.strip(values.astype(str))
    if not np.isin(clean, ["0", "1", ""]).all():
        raise ValueError("Answer cells must be 0, 1, or blank.")
    return (clean == "1").astype(np.int8)


def load_answers_csv(
    path: str | Path,
    labels_path: str | Path | None = None,
    label_row: str = "Success",
) -> AnswerMatrix:
    """Load a questions x candidates binary matrix from CSV.

    Labels are read either from `label_row` inside the matrix (rule-forest-icaif format)
    or from a separate two-column CSV (`labels_path`: candidate id, 0/1 label).
    """
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if df.shape[1] < 2:
        raise ValueError("Answer CSV must contain a question column and at least one candidate.")
    q_col = df.columns[0]
    df = df.set_index(q_col)

    if labels_path is not None:
        ldf = pd.read_csv(labels_path, dtype=str, keep_default_na=False)
        if ldf.shape[1] < 2:
            raise ValueError("Labels CSV must contain two columns: candidate id and label (0/1).")
        id_col, val_col = ldf.columns[0], ldf.columns[1]
        label_map = dict(zip(ldf[id_col].str.strip(), ldf[val_col].str.strip()))
        missing = [c for c in df.columns if c not in label_map]
        if missing:
            raise ValueError(f"Missing labels for {len(missing)} candidate(s), e.g. {missing[0]}")
        raw_y = np.array([label_map[c] for c in df.columns], dtype=str)
        q_df = df.drop(index=label_row, errors="ignore")
    else:
        if label_row not in df.index:
            raise ValueError(f"Label row '{label_row}' not found (or provide --labels).")
        raw_y = np.char.strip(df.loc[label_row].to_numpy(dtype=str))
        q_df = df.drop(index=label_row)

    if not np.isin(raw_y, ["0", "1"]).all():
        raise ValueError("Every label must be strictly 0 or 1.")
    y = (raw_y == "1").astype(np.int8)
    X = _to_binary(q_df.to_numpy())
    return AnswerMatrix(X=X, y=y, questions=list(q_df.index), ids=list(q_df.columns))


def load_predictions(path: str | Path, expected_ids: list[str] | None = None) -> np.ndarray:
    """Load binary predictions of shape (R, F) from CSV (or a rule-forest-icaif .npz file).

    Accepted CSV layouts: `repeat,<id1>,<id2>,...` or `<id1>,<id2>,...` (one row per repeat).
    """
    p = Path(path)
    if p.suffix.lower() == ".npz":
        z = np.load(p)
        pred = np.atleast_2d(z["pred"]).astype(np.int8)
        if expected_ids is not None and "ids" in z.files:
            npz_ids = [str(x) for x in z["ids"]]
            if npz_ids != list(expected_ids):
                pos = {cid: i for i, cid in enumerate(npz_ids)}
                pred = pred[:, [pos[cid] for cid in expected_ids]]
        return pred

    df = pd.read_csv(p, dtype=str, keep_default_na=False)
    if df.shape[1] >= 2 and (df.columns[0].lower() in {"repeat", "run", "fold"}):
        df = df.iloc[:, 1:]
    if expected_ids is not None:
        missing = [cid for cid in expected_ids if cid not in df.columns]
        if missing:
            raise ValueError(f"Missing predictions for {len(missing)} candidate(s), e.g. {missing[0]}")
        df = df[list(expected_ids)]
    raw = np.char.strip(df.to_numpy(dtype=str))
    if not np.isin(raw, ["0", "1"]).all():
        raise ValueError("Prediction values must be 0 or 1.")
    return (raw == "1").astype(np.int8)


def load_folds(path: str | Path, questions: list[str] | None = None) -> list[FoldRule]:
    """Load per-fold rules (N, T, selected) from CSV (or a rule-forest-icaif .npz file).

    CSV columns: `N`, `T`, `selected` (semicolon-separated row indices or exact question texts).
    """
    p = Path(path)
    q_to_idx = {q.strip().lower(): i for i, q in enumerate(questions or [])}

    def _parse_selected(raw: str) -> list[int]:
        items = [s.strip() for s in str(raw).split(";") if s.strip()]
        out: list[int] = []
        for item in items:
            if item.isdigit():
                out.append(int(item))
            elif item.lower() in q_to_idx:
                out.append(q_to_idx[item.lower()])
            else:
                raise ValueError(f"Unknown question in selected: {item!r}")
        return out

    if p.suffix.lower() == ".npz":
        z = np.load(p)
        return [
            FoldRule(N=int(n), T=int(t), selected=_parse_selected(s))
            for n, t, s in zip(z["N"], z["T"], z["selected"])
        ]

    df = pd.read_csv(p, dtype=str, keep_default_na=False)
    for col in ("N", "T", "selected"):
        if col not in df.columns:
            raise ValueError(f"Missing required column '{col}' in folds CSV.")
    return [
        FoldRule(N=int(row["N"]), T=int(row["T"]), selected=_parse_selected(row["selected"]))
        for _, row in df.iterrows()
    ]


def resolve_family(
    questions: list[str],
    keywords: list[str] | None = None,
    family_file: str | Path | None = None,
) -> list[int]:
    """Return sorted row indices for a question family (by keywords or line-based text file)."""
    if family_file is not None:
        lines = [
            line.strip()
            for line in Path(family_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        q_to_idx = {q.strip().lower(): i for i, q in enumerate(questions)}
        indices: set[int] = set()
        for line in lines:
            if line.isdigit():
                idx = int(line)
                if not (0 <= idx < len(questions)):
                    raise ValueError(f"Question index out of range: {idx}")
                indices.add(idx)
            elif line.lower() in q_to_idx:
                indices.add(q_to_idx[line.lower()])
            else:
                raise ValueError(f"Question not found in matrix: {line!r}")
        result = sorted(indices)
    elif keywords:
        low_kw = [k.strip().lower() for k in keywords if k.strip()]
        result = [
            i for i, q in enumerate(questions) if any(k in q.lower() for k in low_kw)
        ]
    else:
        raise ValueError("Provide either --keywords or --family-file.")

    if not result:
        raise ValueError("No question matched the requested family.")
    return result


def resolve_group(matrix: AnswerMatrix, group_query: str) -> tuple[str, np.ndarray]:
    """Resolve a binary group row by index, exact question text, or unique substring."""
    q_str = group_query.strip()
    if q_str.isdigit():
        idx = int(q_str)
        if not (0 <= idx < len(matrix.questions)):
            raise ValueError(f"Group index out of range: {idx}")
        return matrix.questions[idx], matrix.X[idx] == 1

    low = q_str.lower()
    exact = [i for i, q in enumerate(matrix.questions) if q.strip().lower() == low]
    if len(exact) == 1:
        idx = exact[0]
        return matrix.questions[idx], matrix.X[idx] == 1

    matches = [i for i, q in enumerate(matrix.questions) if low in q.lower()]
    if len(matches) == 1:
        idx = matches[0]
        return matrix.questions[idx], matrix.X[idx] == 1
    if not matches:
        raise ValueError(f"No question matched group query {group_query!r}.")
    preview = "; ".join(f"[{i}] {matrix.questions[i]}" for i in matches[:5])
    raise ValueError(f"Ambiguous group query {group_query!r} ({len(matches)} matches): {preview}")
