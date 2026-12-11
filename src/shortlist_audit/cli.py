"""Command-line interface: three shortlist audit checks (composition, lock, ablation)."""
from __future__ import annotations

import argparse
import json
import sys

from .ablation import audit_ablation, format_ablation
from .composition import audit_composition, format_composition
from .io import load_answers_csv, load_folds, load_predictions, resolve_family, resolve_group
from .lock import audit_lock, format_lock
from .vote import PRECISION_FLOOR, SIMILARITIES


def _add_answers_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--answers", required=True, help="CSV binary answer matrix (questions x candidates).")
    p.add_argument("--labels", default=None, help="Optional separate labels CSV (columns: id, label).")
    p.add_argument("--label-row", default="Success", help="Label row name inside --answers (default: Success).")


def _add_family_args(p: argparse.ArgumentParser) -> None:
    grp = p.add_mutually_exclusive_group(required=True)
    grp.add_argument("--keywords", nargs="+", help="Case-insensitive keywords defining the question family.")
    grp.add_argument("--family-file", help="Text file listing one question text or row index per line.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="shortlist-audit",
        description="Three shortlist audit checks on CSV matrices: composition, lock, and ablation.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_comp = sub.add_parser("composition", help="Group share (population, winners, shortlist) and per-group recall.")
    _add_answers_args(p_comp)
    p_comp.add_argument("--predictions", required=True, help="Predictions CSV (or rule-forest-icaif .npz).")
    p_comp.add_argument("--group", required=True, help="Row index, exact question text, or unique substring.")
    p_comp.add_argument("--json", action="store_true", help="Print output as JSON.")

    p_lock = sub.add_parser("lock", help="Count folds where a candidate without a question family cannot reach T of N.")
    _add_answers_args(p_lock)
    p_lock.add_argument("--folds", required=True, help="Folds CSV (N,T,selected) or rule-forest-icaif .npz.")
    _add_family_args(p_lock)
    p_lock.add_argument("--json", action="store_true", help="Print output as JSON.")

    p_abl = sub.add_parser("ablation", help="Rerun the vote without a question family and compare score and composition.")
    _add_answers_args(p_abl)
    _add_family_args(p_abl)
    p_abl.add_argument("--group", default=None, help="Optional group to track before and after ablation.")
    p_abl.add_argument("--baseline-predictions", default=None, help="Optional precomputed baseline predictions (CSV or .npz).")
    p_abl.add_argument("--repeats", type=int, default=10, help="Number of CV repeats (default: 10).")
    p_abl.add_argument("--splits", type=int, default=10, help="Number of outer folds (default: 10).")
    p_abl.add_argument("--inner-splits", type=int, default=10, help="Number of inner folds (default: 10).")
    p_abl.add_argument("--similarity", choices=SIMILARITIES, default="hamming", help="Pool redundancy filter (default: hamming).")
    p_abl.add_argument("--threshold", type=float, default=0.15, help="Pool similarity threshold (default: 0.15).")
    p_abl.add_argument("--floor", type=float, default=PRECISION_FLOOR, help="Pool precision floor (default: 0.02001).")
    p_abl.add_argument("--n-boot", type=int, default=10_000, help="Paired bootstrap resamples (default: 10000).")
    p_abl.add_argument("--seed", type=int, default=42, help="Random seed for bootstrap and placebo draws (default: 42).")
    p_abl.add_argument("--placebo", type=int, default=0, help="Random same-size drops outside the family for a placebo check (default: 0).")
    p_abl.add_argument("--json", action="store_true", help="Print output as JSON.")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    matrix = load_answers_csv(args.answers, labels_path=args.labels, label_row=args.label_row)

    if args.command == "composition":
        pred = load_predictions(args.predictions, expected_ids=matrix.ids)
        g_name, g_mask = resolve_group(matrix, args.group)
        report = audit_composition(matrix.y, pred, g_mask, group_name=g_name)
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2) if args.json else format_composition(report))
        return 0

    if args.command == "lock":
        fam = resolve_family(matrix.questions, keywords=args.keywords, family_file=args.family_file)
        folds = load_folds(args.folds, questions=matrix.questions)
        report = audit_lock(folds, fam, questions=matrix.questions)
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2) if args.json else format_lock(report))
        return 0

    if args.command == "ablation":
        fam = resolve_family(matrix.questions, keywords=args.keywords, family_file=args.family_file)
        g_name, g_mask = resolve_group(matrix, args.group) if args.group else ("", None)
        base_pred = (
            load_predictions(args.baseline_predictions, expected_ids=matrix.ids)
            if args.baseline_predictions
            else None
        )
        report = audit_ablation(
            matrix,
            family_indices=fam,
            group_mask=g_mask,
            group_name=g_name,
            baseline_pred=base_pred,
            n_repeats=args.repeats,
            n_splits=args.splits,
            inner_splits=args.inner_splits,
            similarity=args.similarity,
            threshold=args.threshold,
            floor=args.floor,
            n_boot=args.n_boot,
            seed=args.seed,
            n_placebo=args.placebo,
        )
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2) if args.json else format_ablation(report))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
