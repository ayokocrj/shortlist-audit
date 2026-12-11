"""Check 1: shortlist group composition and per-group recall."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class CompositionReport:
    """Group share in the population, among winners, and in the shortlist, plus per-group recall."""

    group_name: str
    n_candidates: int
    n_group: int
    population_share: float
    n_winners: int
    n_group_winners: int
    winners_share: float
    n_repeats: int
    shortlist_total: int
    shortlist_group: int
    shortlist_mean_size: float
    shortlist_share: float
    recall_in_group: float
    recall_out_group: float

    def to_dict(self) -> dict:
        return asdict(self)


def _ratio(num: int, den: int) -> float:
    return float(num / den) if den > 0 else 0.0


def audit_composition(
    y: np.ndarray,
    pred: np.ndarray,
    group_mask: np.ndarray,
    group_name: str = "",
) -> CompositionReport:
    """Compute pooled shortlist composition across repeats and per-group recall."""
    y_b = np.asarray(y, dtype=np.int8) == 1
    g_b = np.asarray(group_mask, dtype=bool)
    P = np.atleast_2d(np.asarray(pred, dtype=np.int8)) == 1

    if y_b.ndim != 1 or g_b.ndim != 1 or P.shape[1] != len(y_b) or len(g_b) != len(y_b):
        raise ValueError("Incompatible shapes for y, pred, and group_mask.")

    n_repeats, n_cand = P.shape
    n_group = int(g_b.sum())
    n_winners = int(y_b.sum())
    n_group_winners = int((g_b & y_b).sum())
    n_out_winners = int((~g_b & y_b).sum())

    shortlist_total = int(P.sum())
    shortlist_group = int((P & g_b).sum())

    tp_in = int((P & g_b & y_b).sum())
    tp_out = int((P & ~g_b & y_b).sum())

    return CompositionReport(
        group_name=group_name,
        n_candidates=n_cand,
        n_group=n_group,
        population_share=_ratio(n_group, n_cand),
        n_winners=n_winners,
        n_group_winners=n_group_winners,
        winners_share=_ratio(n_group_winners, n_winners),
        n_repeats=n_repeats,
        shortlist_total=shortlist_total,
        shortlist_group=shortlist_group,
        shortlist_mean_size=shortlist_total / n_repeats,
        shortlist_share=_ratio(shortlist_group, shortlist_total),
        recall_in_group=_ratio(tp_in, n_repeats * n_group_winners),
        recall_out_group=_ratio(tp_out, n_repeats * n_out_winners),
    )


def format_composition(r: CompositionReport) -> str:
    """Format a composition report for terminal output."""
    lines = [
        f"Group            : {r.group_name or '(unnamed)'}",
        f"Population       : {r.n_group} / {r.n_candidates} ({100 * r.population_share:.1f}%)",
        f"Among winners    : {r.n_group_winners} / {r.n_winners} ({100 * r.winners_share:.1f}%)",
        (
            f"In shortlist     : {r.shortlist_group} / {r.shortlist_total} "
            f"({100 * r.shortlist_share:.1f}%, mean {r.shortlist_mean_size:.1f}/repeat over {r.n_repeats} repeat(s))"
        ),
        f"Recall in group  : {100 * r.recall_in_group:.1f}%",
        f"Recall out group : {100 * r.recall_out_group:.1f}%",
    ]
    return "\n".join(lines)
