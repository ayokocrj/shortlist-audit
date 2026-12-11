# shortlist-audit

A small open-source command-line tool for auditing shortlists built from a binary response matrix (`questions x candidates`), labels, and predictions read from CSV.

This project is a factual extension of the open publication [`Vela-Research/rule-forest-icaif`](https://github.com/Vela-Research/rule-forest-icaif) (MIT-licensed code, pinned commit `6fcedcc92f11a8e138947476d21845603ec89817`). **No source data are copied into this repository**: to reproduce the founder results, clone `rule-forest-icaif` in a sibling directory at that commit.

## Three checks

1. **`composition`** — share of a group in the population, among positive labels (winners), and in the shortlist (pooled across repeats), plus per-group recall.
2. **`lock`** — number of voting folds where a candidate with zero "yes" answers in a question family cannot reach threshold `T` out of `N` (`N - k < T`).
3. **`ablation`** — rerun the equal-weight vote without a question family, then compare F0.5 via paired candidate bootstrap (10,000 resamples, seed 42), shortlist composition, and an optional `--placebo K` random-drop control.

## Expected CSV formats

- **Answers (`--answers`)**: first column = question text, remaining columns = candidate IDs, cells `1`, `0`, or blank (counted as `0`). Labels (`0`/`1`) are read either from the `Success` row (configurable via `--label-row`) or from a separate two-column CSV (`--labels`, columns `id,label`).
- **Predictions (`--predictions`)**: columns `repeat,<id1>,<id2>,...` (or `<id1>,<id2>,...`), one row per repeat, values `0`/`1`. Published `.npz` prediction files from `rule-forest-icaif` are also read directly without copying or conversion.
- **Folds (`--folds`)**: columns `N,T,selected`, where `selected` lists semicolon-separated question indices or exact question texts (or a `rule-forest-icaif` `.npz` file).

## Question families

### `school_prestige`

Selection rule: the 7 questions in `gpt_4o_mini.csv` whose wording contains `prestigious`, `ivy league`, `top-tier`, or `well-regarded` — **fixed before this run, after an exploratory look at the same data; not a pre-registered hypothesis** (checked across all 50 questions):

- `[6]` `is the founder's educational background from a prestigious institution?`
- `[8]` `does the founder have an ivy league education?`
- `[10]` `did the founder complete an mba from a well-regarded institution?`
- `[12]` `does the founder hold an advanced degree from a prestigious institution?`
- `[19]` `has the founder graduated from a prestigious university?`
- `[21]` `does the founder hold a phd from a prestigious institution?`
- `[35]` `did the founder complete their education at a top-tier institution?`

## Installation

```bash
python -m pip install -e .
```

*(If Python's `Scripts` / `bin` directory is not on your `PATH`, use `python -m shortlist_audit` in place of `shortlist-audit`.)*

## Reproducing results on `rule-forest-icaif`

Clone the upstream repository into a sibling folder outside this repo and check out the pinned commit:

```bash
git clone https://github.com/Vela-Research/rule-forest-icaif.git ../rule-forest-icaif
git -C ../rule-forest-icaif checkout 6fcedcc92f11a8e138947476d21845603ec89817
```

Run the three checks (including the 60-draw placebo check) from `shortlist-audit`:

```bash
python -m shortlist_audit composition --answers ../rule-forest-icaif/data/founders/answers/gpt_4o_mini.csv --predictions ../rule-forest-icaif/results/predictions/vote_hamming_0.15.npz --group "ivy league"

python -m shortlist_audit lock --answers ../rule-forest-icaif/data/founders/answers/gpt_4o_mini.csv --folds ../rule-forest-icaif/results/predictions/vote_hamming_0.15.npz --keywords prestigious "ivy league" top-tier well-regarded

python -m shortlist_audit ablation --answers ../rule-forest-icaif/data/founders/answers/gpt_4o_mini.csv --baseline-predictions ../rule-forest-icaif/results/predictions/vote_hamming_0.15.npz --keywords prestigious "ivy league" top-tier well-regarded --group "ivy league" --placebo 60
```

### Verified numbers (8,173 founders, 158 successes)

| Check | Metric | Verified value |
|---|---|---|
| Published baseline | Precision / Recall / F0.5 (mean shortlist) | `0.103` / `0.080` / `0.097` (`123.5`/repeat) |
| Composition (Ivy League) | Population / Successes / Shortlist | `15.0%` / `31.0%` / `81.6%` |
| Composition (Ivy League) | Recall in group / out of group | `21.0%` / `2.2%` |
| Lock (`school_prestige`) | Locked folds (`N - k < T`) | `78 / 100` (`22 / 100` reachable) |
| Ablation (without 7 questions) | Precision / Recall / F0.5 (mean shortlist) | `0.090` / `0.099` / `0.091` (`174.5`/repeat) |
| Ablation (without 7 questions) | F0.5 difference (95% paired bootstrap CI) | `-0.006 [-0.038, +0.026]` (`p = 0.73`) |
| Ablation (without 7 questions) | Ivy League share in shortlist | `33.9%` (recall `11.0%` vs `9.4%`) |
| Placebo (`--placebo 60`, seed 42) | Ivy League shortlist across 60 random 7-q drops | `67.5%` to `92.5%` (vs `33.9%` without family) |
| Placebo (`--placebo 60`, seed 42) | Random drops with lower F0.5 than family drop | `23 / 60` (range `0.054` to `0.113`) |

## Tests

Unit tests use small synthetic CSV matrices with planted bias or threshold locks to verify the code only (no synthetic number is ever presented as an empirical result):

```bash
python -m pytest -v
```

## Limitations and license

- Methodological limitations (including shortlist size change and the broader 19-question counter-result): [`docs/limitations.md`](docs/limitations.md)
- MIT License: [`LICENSE`](LICENSE)
- Third-party MIT attribution for `src/shortlist_audit/vote.py` (adapted from `Vela-Research/rule-forest-icaif`): [`NOTICE`](NOTICE)
