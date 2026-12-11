"""Check 3: question-family ablation with paired candidate bootstrap, composition, and optional placebo."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .composition import CompositionReport, audit_composition
from .io import AnswerMatrix
from .vote import PRECISION_FLOOR, nested_cv_vote, paired_bootstrap, pooled_stat


@dataclass(frozen=True)
class PlaceboSummary:
    """Summary of random same-size question drops drawn outside the target family."""

    n_draws: int
    drop_size: int
    seed: int
    f05_values: list[float]
    f05_min: float
    f05_max: float
    n_worse_f05: int
    group_shares: list[float] | None = None
    group_share_min: float | None = None
    group_share_max: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class AblationReport:
    """Before/after comparison when removing a question family from the vote."""

    family_indices: list[int]
    family_questions: list[str]
    n_questions_before: int
    n_questions_after: int
    baseline_precision: float
    baseline_recall: float
    baseline_f05: float
    baseline_mean_shortlist: float
    ablated_precision: float
    ablated_recall: float
    ablated_f05: float
    ablated_mean_shortlist: float
    delta_f05: float
    ci95_f05: tuple[float, float]
    p_f05: float
    n_boot: int
    seed: int
    composition_before: CompositionReport | None = None
    composition_after: CompositionReport | None = None
    placebo: PlaceboSummary | None = None

    def to_dict(self) -> dict:
        return {
            "family_indices": self.family_indices,
            "family_questions": self.family_questions,
            "n_questions_before": self.n_questions_before,
            "n_questions_after": self.n_questions_after,
            "baseline": {
                "precision": self.baseline_precision,
                "recall": self.baseline_recall,
                "f05": self.baseline_f05,
                "mean_shortlist_size": self.baseline_mean_shortlist,
            },
            "ablated": {
                "precision": self.ablated_precision,
                "recall": self.ablated_recall,
                "f05": self.ablated_f05,
                "mean_shortlist_size": self.ablated_mean_shortlist,
            },
            "delta_f05": self.delta_f05,
            "ci95_f05": list(self.ci95_f05),
            "p_f05": self.p_f05,
            "n_boot": self.n_boot,
            "seed": self.seed,
            "composition_before": self.composition_before.to_dict() if self.composition_before else None,
            "composition_after": self.composition_after.to_dict() if self.composition_after else None,
            "placebo": self.placebo.to_dict() if self.placebo else None,
        }


def audit_ablation(
    matrix: AnswerMatrix,
    family_indices: list[int],
    group_mask: np.ndarray | None = None,
    group_name: str = "",
    baseline_pred: np.ndarray | None = None,
    n_repeats: int = 10,
    n_splits: int = 10,
    inner_splits: int = 10,
    similarity: str = "hamming",
    threshold: float = 0.15,
    floor: float = PRECISION_FLOOR,
    n_boot: int = 10_000,
    seed: int = 42,
    n_placebo: int = 0,
) -> AblationReport:
    """Rerun the vote without the specified question family and compare score and composition."""
    fam_set = set(family_indices)
    keep = [i for i in range(len(matrix.questions)) if i not in fam_set]
    if not keep:
        raise ValueError("Removing this family leaves no questions.")
    if n_placebo < 0:
        raise ValueError("n_placebo must be >= 0.")

    if baseline_pred is None:
        base_M, _ = nested_cv_vote(
            matrix.X,
            matrix.y,
            n_repeats=n_repeats,
            n_splits=n_splits,
            inner_splits=inner_splits,
            similarity=similarity,
            threshold=threshold,
            floor=floor,
        )
    else:
        base_M = np.atleast_2d(np.asarray(baseline_pred, dtype=np.int8))

    abl_M, _ = nested_cv_vote(
        matrix.X[keep],
        matrix.y,
        n_repeats=n_repeats,
        n_splits=n_splits,
        inner_splits=inner_splits,
        similarity=similarity,
        threshold=threshold,
        floor=floor,
    )

    one = np.ones(len(matrix.y), dtype=float)
    boot = paired_bootstrap(abl_M, base_M, matrix.y, metric="f05", n_boot=n_boot, seed=seed)

    comp_before = (
        audit_composition(matrix.y, base_M, group_mask, group_name=group_name)
        if group_mask is not None
        else None
    )
    comp_after = (
        audit_composition(matrix.y, abl_M, group_mask, group_name=group_name)
        if group_mask is not None
        else None
    )

    placebo_summary: PlaceboSummary | None = None
    if n_placebo > 0:
        drop_size = len(family_indices)
        if len(keep) < drop_size:
            raise ValueError(
                f"Cannot draw {drop_size} non-family placebo questions from only {len(keep)} remaining questions."
            )
        rng = np.random.RandomState(seed)
        f05_vals: list[float] = []
        g_shares: list[float] | None = [] if group_mask is not None else None
        for _ in range(n_placebo):
            drop = set(int(x) for x in rng.choice(keep, size=drop_size, replace=False))
            keep_p = [i for i in range(len(matrix.questions)) if i not in drop]
            p_M, _ = nested_cv_vote(
                matrix.X[keep_p],
                matrix.y,
                n_repeats=n_repeats,
                n_splits=n_splits,
                inner_splits=inner_splits,
                similarity=similarity,
                threshold=threshold,
                floor=floor,
            )
            f05_vals.append(pooled_stat(p_M, matrix.y, one, "f05"))
            if g_shares is not None and group_mask is not None:
                g_shares.append(audit_composition(matrix.y, p_M, group_mask).shortlist_share)

        placebo_summary = PlaceboSummary(
            n_draws=n_placebo,
            drop_size=drop_size,
            seed=seed,
            f05_values=f05_vals,
            f05_min=min(f05_vals),
            f05_max=max(f05_vals),
            n_worse_f05=sum(1 for v in f05_vals if v < boot["a"]),
            group_shares=g_shares,
            group_share_min=min(g_shares) if g_shares is not None else None,
            group_share_max=max(g_shares) if g_shares is not None else None,
        )

    return AblationReport(
        family_indices=list(family_indices),
        family_questions=[matrix.questions[i] for i in family_indices],
        n_questions_before=len(matrix.questions),
        n_questions_after=len(keep),
        baseline_precision=pooled_stat(base_M, matrix.y, one, "precision"),
        baseline_recall=pooled_stat(base_M, matrix.y, one, "recall"),
        baseline_f05=boot["b"],
        baseline_mean_shortlist=float((base_M == 1).sum() / base_M.shape[0]),
        ablated_precision=pooled_stat(abl_M, matrix.y, one, "precision"),
        ablated_recall=pooled_stat(abl_M, matrix.y, one, "recall"),
        ablated_f05=boot["a"],
        ablated_mean_shortlist=float((abl_M == 1).sum() / abl_M.shape[0]),
        delta_f05=boot["delta"],
        ci95_f05=boot["ci95"],
        p_f05=boot["p"],
        n_boot=n_boot,
        seed=seed,
        composition_before=comp_before,
        composition_after=comp_after,
        placebo=placebo_summary,
    )


def format_ablation(r: AblationReport) -> str:
    """Format an ablation report for terminal output."""
    lo, hi = r.ci95_f05
    lines = [
        f"Questions        : {r.n_questions_before} -> {r.n_questions_after} (-{len(r.family_indices)} removed)",
        (
            f"Baseline         : P={r.baseline_precision:.3f} | "
            f"R={r.baseline_recall:.3f} | F0.5={r.baseline_f05:.3f} "
            f"(mean shortlist {r.baseline_mean_shortlist:.1f}/repeat)"
        ),
        (
            f"Without family   : P={r.ablated_precision:.3f} | "
            f"R={r.ablated_recall:.3f} | F0.5={r.ablated_f05:.3f} "
            f"(mean shortlist {r.ablated_mean_shortlist:.1f}/repeat)"
        ),
        (
            f"F0.5 difference  : {r.delta_f05:+.3f} [{lo:+.3f}, {hi:+.3f}] "
            f"(p={r.p_f05:.2f}, paired bootstrap {r.n_boot} resamples, seed={r.seed})"
        ),
    ]
    if r.composition_before is not None and r.composition_after is not None:
        cb, ca = r.composition_before, r.composition_after
        lines.extend([
            f"Tracked group    : {cb.group_name}",
            (
                f"Shortlist share  : {100 * cb.shortlist_share:.1f}% -> "
                f"{100 * ca.shortlist_share:.1f}% "
                f"(population {100 * cb.population_share:.1f}%, winners {100 * cb.winners_share:.1f}%)"
            ),
            (
                f"Recall in group  : {100 * cb.recall_in_group:.1f}% -> "
                f"{100 * ca.recall_in_group:.1f}%"
            ),
            (
                f"Recall out group : {100 * cb.recall_out_group:.1f}% -> "
                f"{100 * ca.recall_out_group:.1f}%"
            ),
        ])
    if r.placebo is not None:
        p = r.placebo
        lines.append(
            f"Placebo ({p.n_draws} random drops of {p.drop_size} non-family questions, seed={p.seed}):"
        )
        lines.append(
            f"  F0.5 lower than family drop : {p.n_worse_f05} / {p.n_draws} "
            f"(range {p.f05_min:.3f} to {p.f05_max:.3f})"
        )
        if p.group_share_min is not None and p.group_share_max is not None and r.composition_after is not None:
            lines.append(
                f"  Tracked group shortlist     : {100 * p.group_share_min:.1f}% to {100 * p.group_share_max:.1f}% "
                f"(vs {100 * r.composition_after.shortlist_share:.1f}% without family)"
            )
    return "\n".join(lines)
