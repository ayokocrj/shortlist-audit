"""Check 2: structural threshold lock (N - k < T) across voting folds."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from .io import FoldRule


@dataclass(frozen=True)
class LockReport:
    """How many folds block a candidate with 0 'yes' answers in a question family (N - k < T)."""

    family_indices: list[int]
    family_questions: list[str]
    n_folds: int
    locked_folds: int
    accessible_folds: int
    locked_share: float
    breakdown: dict[tuple[int, int, int], int]

    def to_dict(self) -> dict:
        return {
            "family_indices": self.family_indices,
            "family_questions": self.family_questions,
            "n_folds": self.n_folds,
            "locked_folds": self.locked_folds,
            "accessible_folds": self.accessible_folds,
            "locked_share": self.locked_share,
            "breakdown": {
                f"N={n},T={t},k={k}": count
                for (n, t, k), count in sorted(self.breakdown.items())
            },
        }


def audit_lock(
    folds: list[FoldRule],
    family_indices: list[int],
    questions: list[str] | None = None,
) -> LockReport:
    """Count folds where N - k < T (locked) vs N - k >= T (reachable without the family)."""
    if not folds:
        raise ValueError("Fold list is empty.")

    fam_set = set(family_indices)
    triples: list[tuple[int, int, int]] = []
    for i, fold in enumerate(folds):
        if len(fold.selected) != fold.N:
            raise ValueError(
                f"Inconsistent fold {i}: N={fold.N} but {len(fold.selected)} question(s) in selected."
            )
        k = sum(1 for q in fold.selected if q in fam_set)
        triples.append((fold.N, fold.T, k))

    locked = sum(1 for n, t, k in triples if n - k < t)
    n_folds = len(triples)
    fam_q = [questions[i] for i in family_indices] if questions is not None else []
    return LockReport(
        family_indices=list(family_indices),
        family_questions=fam_q,
        n_folds=n_folds,
        locked_folds=locked,
        accessible_folds=n_folds - locked,
        locked_share=locked / n_folds,
        breakdown=dict(sorted(Counter(triples).items())),
    )


def format_lock(r: LockReport) -> str:
    """Format a threshold-lock report for terminal output."""
    lines = [
        f"Family ({len(r.family_indices)} questions)       : indices {r.family_indices}",
        f"Locked folds (N - k < T)   : {r.locked_folds} / {r.n_folds} ({100 * r.locked_share:.1f}%)",
        f"Reachable folds (N - k >= T): {r.accessible_folds} / {r.n_folds} ({100 * (1 - r.locked_share):.1f}%)",
        "Most common (N, T, k_family) configurations:",
    ]
    top = sorted(r.breakdown.items(), key=lambda kv: (-kv[1], kv[0]))[:6]
    for (n, t, k), count in top:
        state = "locked" if n - k < t else "reachable"
        lines.append(f"  N={n:2d}, T={t:2d}, k={k} -> {count:2d} fold(s) (max without family = {n - k}, {state})")
    return "\n".join(lines)
