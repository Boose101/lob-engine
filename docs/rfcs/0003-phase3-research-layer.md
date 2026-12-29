# RFC 0003: Phase 3 — Python Research Layer (`lob_engine.alpha` & `lob_engine.eval`)

- **Status:** Checkpoint 1 committed; Checkpoint 2 implemented, pending Jonah's review (uncommitted); Checkpoint 3 planned
- **Date:** 2026-12-28 (Dated-Cut Phase 3 Scope)
- **Builds on:** RFC 0002 (`extract_features`, `run_backtest`, read-only NumPy views)
- **Tooling:** Python 3.11–3.13, NumPy and the standard library only; `mypy --strict`

---

## 0. Dated-Cut Scope Gate (What's In / What's Out / Done Criteria)

### What's In (Phase 3)
- **`lob_engine.alpha`:** labelled datasets and label-free feature matrices from the Phase 2 feature table, purged and embargoed walk-forward splits, and OLS / Ridge regression on multi-level order flow imbalance (OFI) by QR and SVD.
- **`lob_engine.eval`:** out-of-sample predictive scores with Newey-West and stationary block bootstrap uncertainty, Probabilistic and Deflated Sharpe Ratios as functions, and text/Markdown tearsheets.

**Phase 3 ends with evidence about predictions**, not about trading: does order flow predict price changes out of sample, by how much, and how sure are we? Sharpe ratios of a strategy need a strategy that trades the model, which is the optional Checkpoint 4.

| Checkpoint | Content |
| --- | --- |
| **1. Foundation (committed)** | Contracts, domain types, builders, splitter, unit tests |
| **2. Alpha models (MATH 405; implemented, in review)** | OLS / Ridge, causal walk-forward runner |
| **3. Evaluation (STAT 420), next** | 3a: predictive scores, HAC, bootstrap. 3b: PSR / DSR functions, predictive tearsheet. Carried over from Checkpoint 2: hardening of incremental fits and the other items of section 1.9 |
| **4. Rust bridge (optional)** | `LinearOfiStrategy`, returns from backtests, strategy tearsheet, latency sweeps; starts only after 2 and 3 are accepted |

Checkpoints 1 to 3 are the plan. If time runs short, the bridge is cut first, then tearsheet polish, then PSR / DSR. Target dates are agreed with Jonah at each checkpoint review; none are set here. Each checkpoint delivers a short runnable example (sections 1.5 and 1.8).

### What's Out
- Nonlinear models, feature search, portfolio construction, multi-symbol research, live trading.
- New runtime dependencies (SciPy, pandas, scikit-learn) and plotting; Python callbacks per tick.
- Changes to Phase 1/2 code in Checkpoints 1 to 3. Anything additive there needs its own approval.
- **Several sessions.** One feature table, and so one `AlphaDataset`, is one contiguous session. Training on several is reserved for later: an ordered collection keyed by session, in which horizons, lags and bootstrap blocks never cross from one session to the next. Concatenating tables by hand is not supported.
- Reducing event tables to decision rows in Python (section 1.4).
- **Claims about markets.** Synthetic tapes are artifacts of their generator. They test the code and are not market evidence.

### Done Criteria
All checkpoints pass these commands and are reviewed by Jonah before they are committed:

```sh
uv run pytest -q
uv run mypy python
uv run stubtest --mypy-config-file pyproject.toml lob_engine._core
cargo fmt --all --check
RUSTFLAGS="-D warnings" cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
```

- **Checkpoint 1:** datasets equal an independent computation exactly, on synthetic tapes, books that run empty and a Replace-style tape with repeated timestamps. Every fold satisfies `max(train) + purge + embargo < min(test)`. Phase 2 buffers are neither changed nor kept alive. Arguments that break a rule documented in sections 1 and 2.1 raise `ValueError`.
- **Checkpoint 2:** on data with `cond(X) <= 1e4`, QR and SVD coefficients agree within 1e-10 relative, and noise-free data returns the true ones within 1e-10. Collinear and constant columns give the documented solution. Changing `X` and `y` of a test block leaves the coefficients of its fold bit-identical. **Prefix test:** two tables agree up to some row and differ afterwards, including in which later rows are one-sided. For every block that starts in the common part, the start, the training rows and the fitted coefficients are identical. Predictions of common rows agree within 1e-12 relative or 1e-12 ticks absolute, whichever is larger. Block ends are compared only for blocks wholly inside the common part. **Negative test:** a model that centres its predictions on the mean of the block, and so uses later rows, must fail this comparison. The prefix and leakage tests of the runner use time-grid tables, one of them made from a Replace-style tape with repeated timestamps. Tests with repeated *row* timestamps leave the sampling interval unknown, since no grid has them.
- **Checkpoint 3:** statistics match a direct reference implementation within 1e-12 relative, and published worked examples to their printed precision. The same seed gives identical intervals for any batch size. In 1,000 simulated AR(1) series (coefficient 0.3, n = 1,000), nominal 95% intervals cover the true mean in 90% to 97% of cases. (Exploratory: a prototype with seed 1, 1,000 resamples and otherwise the defaults of section 2.3 gave 93% for both HAC and bootstrap. Both are known to fall slightly short on autocorrelated data.) With overlapping labels, in 1,000 series of sums over 20 consecutive normal draws (n = 5,000, `overlap=20`), coverage is 88% to 97%. All degenerate cases of section 2.4 are tested.

---

## 1. `lob_engine.alpha` Contract

### 1.1 Domain types (Checkpoint 1)
All types are frozen dataclasses. "Rows" are in time order; *source rows* are those of the feature table.

| Type | Fields | Rules |
| --- | --- | --- |
| `FeatureSpec` | `extracted_depth` K; `selected_depth` D; `target`, `horizon_steps`, `tick_size_nanos`, `symbol`, `sample_interval_ns`, `source_id`, each or None | 1 <= D <= K; target and horizon both set or both None; horizon and tick size >= 1; interval >= 0 (0 = a row after every event) |
| `FeatureMatrix` | `X` f64 (n, p); `timestamps_ns`, `source_indices` i64 (n,); `feature_names`; `spec` | `X` finite; p >= 1 unique names, exactly D of them `ofi_l<number>`; timestamps non-decreasing; source rows >= 0, strictly increasing; spec without target |
| `AlphaDataset` | the same, and `y` f64 (n,); `label_end_indices`, `label_end_timestamps_ns` i64 (n,) | also `y` finite; `label_end_indices == source_indices + horizon`; label times non-decreasing and consistent with the row times; spec with target |
| `SignalResult` | `predictions` f64 (n,); `timestamps_ns`, `source_indices` i64 (n,); `spec`; `model_name`; `metadata` | rows as above; spec without target; predictions finite, or **NaN for "no prediction"**; metadata values `str`, `int` or `float` |
| `SplitIndices` | `train`, `test` i64; `fold` from 0 | non-empty, >= 0, strictly increasing; train ends before test begins; they count dataset rows, not source rows. `train_slice`, `test_slice` give the same as `slice(start, stop)`, or `ValueError` if there are gaps |
| `AlphaModel` (Protocol) | `fit(AlphaDataset) -> Self`; `predict(FeatureMatrix) -> SignalResult` | `predict` never receives labels; for the runner, instances must support `copy.deepcopy` (section 1.7) |

- **Row identity.** Timestamps repeat, so only `source_indices` identifies a row, and only **within one feature table**. A join across objects must also compare `spec.source_id`, a name for the table that the caller supplies. It is not computed or verified in Checkpoint 1; without it, keeping tables apart is up to the caller.
- **One clock.** Row times and label-end times describe rows of the same table. If a label ends at a row that is in the dataset, both times must be equal; otherwise its time must lie between those of the neighbouring rows in the dataset. Contradictions are refused. An error that fits between the neighbours cannot be detected.
- **`AlphaDataset`** also has `horizon_steps` (from the spec) and `features`, the same rows as a `FeatureMatrix`; it shares the bytes of `X`, times and source rows, which hold exactly these rows and no labels. `take(rows)` on both types selects by slice with a positive step, or by an array of strictly increasing row numbers within bounds; the spec is kept. **`take` copies** the selected rows into bytes of their own, for slices and index arrays alike. Rows left out, such as held-out labels, therefore cannot be read through the `.base` of an array, and the original can be freed. The cost is the size of the selection, about `8 p + 40` bytes per row. A slice needs no more than that; checking an index array takes one byte per entry, and scattered rows one temporary field at a time.
- **None means unknown.** When Checkpoint 2 compares specs, None is compatible with any value; only the `source_id` of the two inputs of a run must be equal (section 1.7). Tick size and symbol are what the caller passes to the builder, or else what the Arrow schema metadata says; an entry is parsed only if it is needed. That needs PyArrow: if `import pyarrow` raises `ImportError`, whether it is missing or broken, they stay None, so pass them explicitly where results must not depend on installed extras. Any error of `to_pyarrow()` itself surfaces.
- **Input.** Arrays must be plain `ndarray` or `memmap` of the exact dtype. Nothing is cast, and other subclasses such as masked arrays are refused. Numbers may be Python or NumPy integers and floats, but not `bool`, `timedelta64` or zero-dimensional arrays; they are stored as Python `int` and `float`, so arithmetic on sizes cannot overflow. Names are non-empty strings. The functions are annotated for NumPy scalars; dataclass constructors are annotated with the stored types, so there strict mypy wants `int(...)`.
- **Immutability.** Array values live in `bytes`. Each access returns a new read-only array object over them, so reassigning its shape or dtype changes only that object. Mappings are checked, copied and exposed read-only. Constructors accept only arrays, never this internal storage. Pickle and `copy` hand over the bytes and run the same validation as a constructor (folds of a splitter: section 1.3), so copies are just as immutable. This guards against accidents, not intent: `object.__setattr__` still works, and so do the private helpers.
- **Signals describe features, not targets.** `SignalResult.spec` is that of a label-free input. Like `FeatureMatrix`, it refuses a spec with a target or horizon. What a model was trained to predict is recorded on the walk-forward result (section 1.7).
- **Final.** The types are `typing.final`, which type checkers enforce. `dataclasses.asdict` does not work on types with mappings; use `to_dict()` on `SignalResult` and `EvalReport`.
- **Comparison.** Types with arrays compare by identity. Types with mappings (`SignalResult`, `EvalReport`) are not hashable.

### 1.2 Builders (Checkpoint 1)
```python
build_feature_matrix(features, *, depth=None, **about) -> FeatureMatrix
build_alpha_dataset(features, *, horizon_steps=1, target="midprice", depth=None, **about) -> AlphaDataset
# about: tick_size_nanos, symbol, sample_interval_ns, source_id; keywords, None by default, stored in the spec
```

> **Choose target and horizon deliberately.** The default horizon of one row keeps calls short and is not a recommendation. If the target is the microprice, report its results beside midprice results (section 1.4).

`sample_interval_ns` is recorded only if the caller passes it, because the feature table does not state it. A positive value is checked: the timestamps of *all* source rows must be consecutive multiples of it, as `extract_features` writes them. 0 and None are not checked. These arguments are validated before anything is computed.

`features` is a `FeatureResult` or any object whose `as_numpy()` returns these columns (Protocol `FeatureTable`):

| Column | dtype | Shape | Used by |
| --- | --- | --- | --- |
| `timestamp_ns`, `bid_px`, `ask_px`, `spread_ticks` | int64 | (T,) | both |
| `imbalance_l1`, `imbalance_lk` | float64 | (T,) | both |
| `ofi` | float64 | (T, K), 1 <= K <= 256 | both |
| `midprice` or `microprice`, whichever is the target | float64 | (T,) | `build_alpha_dataset` |

A used column that is missing, is not a plain `ndarray` or `memmap`, or has another dtype or shape raises `ValueError`. So does a `timestamp_ns` that decreases anywhere, even at rows that would be dropped. Other columns, such as quantities, are ignored. `build_feature_matrix` never looks at the price columns that targets are made of.

The columns of `X` are `ofi_l1 .. ofi_lD`, `imbalance_l1`, `imbalance_lk` and `spread_ticks`, in this order. D is `depth`, by default all K extracted levels; `imbalance_lk` always covers K.

- **Target:** `y[i] = price[i + h] - price[i]` in ticks, with `price` the midprice or microprice. h counts source rows, *before* any are dropped, so dropping never stretches a horizon.
- **Scoring population (causal):** `build_feature_matrix` keeps row i if both sides have a price and all selected features are finite *at i*. Nothing later matters.
- **Labelled population:** `build_alpha_dataset` keeps those of these rows for which i + h exists, both sides have a price there, and the price is finite at both ends. If the difference of two finite prices overflows a float, it raises `ValueError`; prices in ticks cannot get there.

**Labelled rows are conditioned on the future.** Whether row i has a label depends on the book at i + h. That is acceptable for fitting and for scoring predictions, but not for deciding when to trade: a strategy cannot skip the moments after which the book runs empty. Trading decisions use the causal population. Evaluators must report how many causal rows had no label.

**Memory.** With T source rows, n kept rows and p = D + 3 columns, peak extra memory is about `17 n p + 110 n + 4 T` bytes: the matrix, its immutable copy, one byte per cell to check it, and a few columns. Checking a time grid takes `9 T` bytes for a moment before that. About half remains afterwards. If no row is kept, no column is filled; what remains is the table check of `T` bytes and the D feature names.

### 1.3 Walk-forward splitter (Checkpoint 1)
For supervised experiments on labelled rows. Its guarantee is that no training label reaches into the test block. It does *not* simulate a schedule: blocks are placed by counting labelled rows back from the end of the data, which nobody knows in advance. Section 1.7 has the causal schedule.

`WalkForwardSplit(*, n_splits, test_size, min_train_size, purge=None, embargo=0, mode="expanding", train_size=None, separate_timestamps=None).split(dataset | n_rows) -> tuple[SplitIndices, ...]`

- Test blocks have `test_size` rows, follow each other without gaps, and end at the last row.
- **Invariant:** `max(train) + purge + embargo < min(test)`. h dataset rows span at least h source rows, so the purge covers the whole target window. Where rows were dropped, by the builder or by `take`, it removes more than necessary; that is accepted for a rule that needs no lookup.
- **Purge:** None means the dataset's horizon. An explicit value below the horizon (in rows of the original table) is rejected, even if dropped rows or the embargo would make up for it: purge accounts for the horizon, embargo is extra distance, and one simple rule is easier to trust than their sum. A bare row count has no horizon, so it requires an explicit purge (0 is allowed), whose choice is up to the caller.
- **Window:** `expanding` trains on everything before the gap, `rolling` on the last `train_size` rows (default `min_train_size`). Early windows may be shorter, but never below `min_train_size`.
- Too few rows for all folds, or more than an int64 array can address, is an error. There is no randomness.
- **Memory:** folds are read-only slices of shared buffers, which cover only rows that are in a fold and not a long gap between them, so storage is O(rows in use + folds). A pickled or deep-copied fold consists of the ends of its ranges and of its buffers; the row numbers are made anew, once for all folds copied together, and each fold only has its boundaries checked. For N rows and F folds that is O(N + F) work, and the copies share memory again. Folds pickled one by one each make their own buffers. A `SplitIndices` built by hand is always validated in full.

**Equal timestamps.** The invariant is about rows, not time. Rows can share a timestamp, so by rows alone the last training label could end at the *same* timestamp as the first test row, though never at a later one. By default, the splitter therefore also moves each training end back until every training label satisfies `label_end_timestamps_ns < timestamps_ns[min(test)]`. The two cutoffs do not add up: training ends at whichever comes first, this one or `purge + embargo` rows. On a coarse clock this can remove many rows, and the embargo may add nothing.

| `separate_timestamps` | Dataset | Row count |
| --- | --- | --- |
| None (default) | both cutoffs | rows only, as there are no timestamps |
| True | both cutoffs | `ValueError` |
| False | rows only | rows only |

If fewer than `min_train_size` rows remain, `split` raises `ValueError`.

### 1.4 What rows and targets mean

**Intermediate books.** An ITCH Replace is stored as a Cancel and an Add with the same timestamp. With event sampling (`sample_interval_ns=0`), each gives a row, and the first shows a book that never existed between two messages. A horizon of one row can then measure the inside of a message.

- *Checkpoint 1 guarantees* that features and targets are exactly those of the table's rows, and that rows can be identified. It does *not* detect intermediate rows; both builders keep them.
- *Supported path for later checkpoints:* **time-grid extraction** (`sample_interval_ns > 0`). Each row is a decision row: it shows the book after all events up to its time, its OFI adds up over all events in between, and its horizon is a fixed time. The Checkpoint 2 runner refuses `sample_interval_ns=0` and warns if it is unknown.
- *Out of scope:* reducing an event table to the last row per timestamp in Python. The OFI of merged rows would have to be added up again, and is lost where one of them is one-sided and therefore NaN.
- *Limit:* a grid has at most 50,000,000 rows. A session of 6.5 hours cannot be sampled finer than about every 0.47 ms; finer grids need shorter tapes.
- *Possible later:* a Rust sampling mode with one row per change of timestamp. It touches Phase 2, so it needs its own approval and is not part of this RFC.

**The microprice contains the features.** By definition

`microprice = midprice + 0.5 * spread_ticks * imbalance_l1`

so a microprice change is a midprice change plus the change of a product of two feature columns. When a queue imbalance reverts to its mean, that term is predictable without any move of the market, and can look like alpha. The default target is therefore `"midprice"`. `"microprice"` is an explicit choice, and its results must be reported beside midprice results.

**The default horizon is short.** *Exploratory observation* (synthetic tape, seed 7, 20,000 events, other generator settings at their defaults; event sampling, depth 5, horizon 1): 92% of microprice targets and 97% of midprice targets were zero. Such data checks plumbing. That tape also spans only 10 ms, and annualized statistics of sub-second tapes are not meaningful.

### 1.5 Example (Checkpoint 1)
```python
import lob_engine as le
from lob_engine.alpha import WalkForwardSplit, build_alpha_dataset, build_feature_matrix

le.generate_synthetic_tape("demo.lob", seed=1, count=50_000)
table = le.extract_features("demo.lob", depth=5, sample_interval_ns=1_000)
data = build_alpha_dataset(
    table, horizon_steps=20, target="midprice", sample_interval_ns=1_000, source_id="demo"
)
causal = build_feature_matrix(table, sample_interval_ns=1_000, source_id="demo")
print(len(causal) - len(data), "rows without a label")

splitter = WalkForwardSplit(n_splits=5, test_size=2_000, min_train_size=5_000, embargo=100)
for fold in splitter.split(data):
    train, test = data.take(fold.train_slice), data.take(fold.test_slice)
    # model.fit(train).predict(test.features)
```

### 1.6 Linear models (Checkpoint 2: `alpha/linear.py`)
```python
OlsModel(*, solver: Literal["qr", "svd"] = "qr", rcond: float | None = None)
RidgeModel(*, penalty: float, rcond: float | None = None)
SelectedRidgeModel(*, penalties: Sequence[float] | NDArray, validation_size: int, embargo: int = 0, rcond=None)
# all are AlphaModels; fitted.result -> LinearFit:
#   intercept, coefficients (original units); level, centres, scales, weights (standardized);
#   penalty, singular_values, rank, feature_names, spec, n_obs
select_penalty(dataset, penalties, *, validation_size, embargo=0, rcond=None) -> PenaltySelection   # penalty, errors (root mean squared)
```
**Why not the normal equations.** OFI of neighbouring levels is strongly correlated. Solving with `X'X` squares the condition number: at `cond(X) = 1e8`, all 16 digits of a double are gone. QR works on `X` itself, and the SVD on its factor `R`, which has the same singular values.

- **Preparation:** columns are centred and divided by their standard deviation, from training rows only.
- **Two sets of parameters:** predictions are `level + sum(coefficients * (x - centres))`. `intercept` states the same model without centres, for reading. It is not used to predict: with features around 1e12, `intercept + x * coefficient` subtracts two huge numbers and loses all but a few digits. `weights` are the coefficients of the standardized columns, so `coefficients = weights / scales`.
- **Range:** a coefficient can be too small for a float when its weight is not (1e-350, for features around 1e200), and a weight when its coefficient is not (1e-408, for features around 1e-200 and a penalty of 1e308). Either is then reported as 0, and predictions use the other: `(x - centre) * weight / scale`, with exponents kept apart so that only the result can overflow or vanish. Hence inputs may have quite another scale than the training data. If both are below 2.3e-308, predictions lose digits, and if both are 0, the relationship is lost. A coefficient too large for a float raises `ValueError`.
- **OLS:** `Z = QR`, then `R b = Q'y`. The SVD of `R` **decides the rank**. If it is deficient, the same SVD gives the minimum-norm solution in standardized units. Rank and solution come from one decomposition, so they cannot disagree about a value at the cutoff.
- **Which singular values count as zero:** with an explicit `rcond`, those at or below `rcond * max(s)`. By default, those at or below the larger of
  - `eps * max(n, p) * max(s)`, for the rounding of the solver, and
  - `eps * sqrt(n) * sum(|v_j| * max|x_j| / sd_j)`, with v the right singular vector, for the rounding of the *data*. A value is stored to within `eps * |x|`, which is large in standardized units if the offset of a column is large compared to its variation. This is the bound on what such errors contribute to the direction v. Hence `x` and `x + 1e5` count as collinear, while an offset in one column does not affect directions without it. The mask need not be a prefix of the sorted values.
- **Equal columns** are merged before anything is solved: k copies of z are one column `sqrt(k) z` in a rotated basis, whose weight they share equally. That is the minimum-norm and the ridge solution for *every* `rcond`, also 0. Columns that are only collinear, such as `x` and `x + 1e5`, are subject to the cutoff, so an explicit `rcond=0` keeps their rounding residue as a direction.
- **Ridge:** minimises `mean((y - b0 - Zb)^2) + penalty * sum(b^2)` over standardized columns `Z`, with `b0` not penalised. With `Z = U S V'`, `b = V diag(s / (s^2 + n * penalty)) U'y`. The *mean* keeps a penalty comparable between folds of different size. Penalty 0 is minimum-norm OLS; a negative or non-finite one raises `ValueError`. For penalties above 1, the penalty is taken out as a common divisor and applied last, together with the scales: `n * penalty` cannot overflow, and coefficients are right for every finite penalty as long as they are in the range of a float.
- **Choosing the penalty:** `SelectedRidgeModel.fit` sees training rows only. The last `validation_size` of them are the validation tail. Each candidate is fitted on the rows whose label was known when the tail began, by the same two cutoffs as in the runner: `label_end_indices + embargo < s`, with s the first source row of the tail, **and** `label_end_timestamps_ns` before its timestamp. It is scored by its error on the tail. The smallest error wins; among those whose mean squared error is within 1e-12 relative of it, the *largest* penalty. The winner is then fitted again on all training rows. `rcond` applies to every one of these fits. Candidates must be distinct, finite and >= 0, and there must be at least one, in a sequence such as a tuple or list, or a one-dimensional array; sets, mappings and iterators are refused, because they have no meaningful order or may not end. Too few rows on either side raise `ValueError`. The grid is the caller's choice and has no default. The chosen penalty is in `LinearFit.penalty` and in the metadata of each fold's signal.
- **Reported errors** (`PenaltySelection.errors`) are *root* mean squared errors (RMSE), in the unit of the target. Squares of small errors vanish and squares of large ones overflow. Candidates are compared by the square of the *ratio* of their RMSE, which is the same rule as the one on mean squared errors above and does not depend on the unit of the target. An error too large for a float raises `ValueError`. A single difference of target and prediction may be too large, though, as long as the RMSE is not: both are then halved before they are subtracted.
- **Errors too small for a float:** an RMSE can be smaller than every residual, and so below 5e-324, the smallest positive float. Candidates are therefore compared with their exponents kept apart, before anything is rounded, and a positive RMSE is reported as at least 5e-324: 0 means that there was no error at all. Below 4.5e-308, reported numbers have fewer digits than those compared. There, `PenaltySelection` accepts every penalty that can have won, given that each number is off by up to 5e-324; otherwise it has to be the one the rule selects.
- **Special columns:** a column is constant if `max - min <= 1e-12 * max(abs(x))` on the training rows, which includes `max == min`. It is not scaled and gets coefficient 0. Its `centre` is reported as 0 and its `scale` as 1. If K = 1, `imbalance_l1` equals `imbalance_lk`; the rank is deficient and the weight is shared equally.
- **Errors:** `RuntimeError` for predict before fit. `ValueError` for feature names that are missing, extra or in another order, for a spec whose depths, tick size, symbol or sample interval contradict those of the training data (None contradicts nothing; `source_id` may differ, since predicting on another table is legitimate), for empty training data, and for `n < p + 1`. Predicting zero rows returns zero predictions.
- **Transactional fitting:** results are assigned after everything has succeeded, so a failed `fit` leaves the previous fit intact.
- **Prefix behaviour:** a prediction depends on its own row and the fit only. Predicting a prefix gives the prefix of the predictions. The requirement is 1e-12 relative, since matrix products need not be bit-identical across sizes; the implementation adds up column by column instead, which makes them identical in every bit.

**Choices made in the implementation**

- *Finding equal columns:* columns are grouped by their exact values in one block of rows after the other. A column that differs from all others is not looked at again, so many distinct columns with the same few values cost no comparison of all pairs: the work is `O(n p)`. Forming the groups at the start takes one pass over the p columns.
- *Standard deviation* is the root of the mean square (divisor n), so that `Z'Z / n` has ones on its diagonal, in line with the mean in the objective. Columns are centred twice, which removes what rounding leaves of a large mean, and scaled in two steps, so that no square overflows. `centres` holds the first mean; the effect of the second, which is below its last digit, is in `level`.
- *Tiny targets:* if all targets are below 2^-900 in size (about 1e-271), they are multiplied by 2^1000 before anything is computed and the exponent is taken out of the coefficients at the end, in the same step as the scales. Otherwise a target like 5e-324 would lose its digits, although its coefficient on a feature around 1e-200 is an ordinary 5e-124.
- *Triangular system:* `solver="qr"` solves `R b = Q'y` by back substitution; `solver="svd"` always uses the SVD of `R`.
- *Blocks:* standardized rows are reduced 16,384 at a time: each block is stacked below the `R` of the rows before it and decomposed again. y is an additional column, which turns into `Q'y`. So neither `Z` nor `Q` nor `U` ever exists as a whole. Beyond the dataset, a fit takes a column of n numbers and a few blocks, instead of several copies of the matrix. Predicting takes two columns, and a mask of one byte per row to find results that are not finite; columns predicted by weight and scale take a few more for exponents. Validation reuses its two columns for all candidates, with one such mask for each.
- *`rcond`* must be >= 0 and < 1. Singular values that count as zero are left out for **every** penalty, not only for 0. An exact zero contributes nothing to the ridge formula, but its rounding error would be blown up by a tiny penalty.
- *`singular_values`* are those of the standardized matrix and always p numbers. Each constant column, and each repetition of a column, adds an exact 0, which does not count towards `rank`. The bound `n >= p + 1` and the default `rcond` use p with constant columns included.
- *`LinearFit.spec`* is that of the training data, with target and horizon. *`PenaltySelection.errors`* maps each candidate to its error, read-only and in the order given.
- *Consistency:* a `LinearFit` refuses a rank above the number of positive singular values, weights or coefficients other than 0 with rank 0, and original-unit parameters that are not those of the standardized ones. Coefficients may differ from `weights / scales` by 64 eps, or by what rounding takes from numbers next to 0; the intercept by 1e-12 of the numbers it is the sum of. Overflow in one of these does not count as agreement. A `PenaltySelection` refuses a penalty that its errors do not select.
- *Metadata* of a signal are `penalty`, `rank` and `n_obs`; model names are `ols`, `ridge` and `selected_ridge`.
- *Overflow:* data, coefficients or predictions (including any single term of one) beyond the range of a float raise `ValueError`. A prediction is never NaN by accident, because NaN means "no prediction". `predict` also refuses anything but a `FeatureMatrix`, such as a dataset with labels.

### 1.7 Causal walk-forward runner (Checkpoint 2: `alpha/walk_forward.py`)
```python
CausalSchedule(*, first_test: int, test_size: int, min_train_size: int, embargo: int = 0,
               mode="expanding", train_size: int | None = None)
run_walk_forward(make_model: Callable[[], AlphaModel], features: FeatureMatrix,
                 dataset: AlphaDataset, schedule: CausalSchedule, *, incremental: bool = False) -> WalkForwardResult
WalkForwardResult: folds: tuple[FoldResult, ...], target, horizon_steps, source_id, feature_names, spec, schedule
FoldResult: fold, model | None, signal: SignalResult, train_mean: float, n_train: int
```
The runner does what could have been done at the time:

1. **Schedule** on the rows of the causal `FeatureMatrix`, counted from the *start*: tests begin at row `first_test`, then every `test_size` rows; the last block may be shorter. Labels play no part.
2. **Train** on the labelled rows whose label ends before the block starts: `label_end_indices + embargo < s`, with s the source row of the first test row, and `label_end_timestamps_ns` before its timestamp. `rolling` keeps the last `train_size` of them.
3. **Predict** every causal row of the block with a new model. If fewer than `min_train_size` labelled rows are known, the block stays where it is and its predictions are NaN.
4. **Join** labels afterwards by `source_indices`, for scoring only.

`features` and `dataset` must have the same `source_id`, feature names in the same order, and otherwise compatible specs. `target` and `horizon_steps` of the result are those of `dataset.spec`.

**What is guaranteed, and by whom.** The runner enforces the structure: which rows are in a block, which labels were known, inputs without labels, and a new model for each block. `make_model` must return a fresh instance every time; the runner remembers those it has seen and raises `ValueError` if one comes back. It cannot enforce that a model predicts each row from that row and its fit alone, because a model receives a whole block at once. **That is an obligation of the model.** The linear models here meet it; custom models are trusted extensions, and the prefix test of section 0, with its negative test, is how to check them.

**Choices made in the implementation**

- *Skipped blocks* have `model=None`, `train_mean=NaN`, NaN predictions and the model name `skipped`; `make_model` is not called. `n_train` is then the number of labelled rows that were known (within the rolling window), fewer than `min_train_size`, so the result shows how far a block was from being trained.
- *`source_id` must be equal*, so None and a name do not match. None on both sides is allowed; section 2.2 reports such a source as unverified.
- *One table.* The name is taken on trust, but the contents must not contradict each other: rows that `features` and `dataset` share must have equal feature values, and all times must fit together. The times of labelled rows and of label ends must equal that of the same row in `features`, or lie between those of the rows around it.
- *The declared grid is checked.* If either spec states an interval, it holds for both; 0 is refused. All rows and label ends must then lie on one grid: source row r is at `t0 + r * interval`, with `t0` a multiple of the interval, as `extract_features` writes it. Repeated timestamps are thus only possible if the interval is unknown in both specs, which gives a warning. The strict timestamp cutoffs cover that case.
- *`spec`* of the result, and of every signal, is that of `features`. The result checks that its folds are numbered, follow each other, have the scheduled size and place, and have a model exactly if there were enough training rows. `n_train` must not decrease, exceed the rolling window, or exceed the number of source rows whose labels can end before the block. Fits of the built-in models must have as many rows as the fold says, and the target, horizon and features of the run; the metadata of their signals must be those of the fit, and the name of the signal that of the model. The signal of a skipped block must be named `skipped`.
- *Nothing to test:* if `first_test` is not a row of `features`, the run raises `ValueError` instead of returning no folds.
- *Contract of a model:* `make_model` must return an instance, not a class. `fit` must return the instance itself, and a signal must have the rows, times and spec of its block; anything else raises `ValueError`. Errors raised by a model are passed on, for example if `min_train_size` is too small for the validation tail of `SelectedRidgeModel`. Predictions of NaN are allowed.
- *Training mean:* if the sum of the targets overflows, they are divided before they are added up. The mean of finite numbers is always finite. Incremental fits supply it from their running mean.
- *Models in the result are detached.* `FoldResult.model` is stored as a deep copy, made after the block was predicted, and every access returns another one. Fitting `fold.model` again, or an instance the factory has kept, therefore changes neither the fold nor what the next access returns. As with arrays, `fold.model is fold.model` is False. The stored model cannot be replaced, and neither `FoldResult.model` on the class nor anything public reachable from it hands it out.
- *Snapshot contract for custom models:* `copy.deepcopy(model)` must return another instance of the same class that **keeps what was fitted** and **shares no state that can change**. Both are obligations of the model. Python's default copies the attributes of an instance, which is enough for many classes, but not what a closure, a class attribute or a registry holds, and a `__deepcopy__` can leave anything out. The runner raises `ValueError` if copying fails or returns the model itself or another class. It notices nothing else: shared state goes undetected, and so does a copy that has not been fitted. Running out of memory while copying is passed on as `MemoryError`. A copy of a built-in model has a `LinearFit` of its own, with its own arrays and spec; the rest of its state is numbers, strings and tuples of them. The arrays are small, one number per feature. The descriptors behind the array fields, such as `LinearFit.coefficients` on the class, have no public members, so nothing public writes to a finished fit. Forcing a write by `object.__setattr__` or `__set__` only reaches the copy that was read, not the model of the fold.
- *Copies of rows:* the block is copied for each fold. So are the training rows, `8 p + 40` bytes each, whenever a model is fitted from scratch; that is what keeps a custom model from reaching rows it must not see. Incremental fits read the shared dataset instead, up to the last known row and no further. Both copies are dropped after the fold, unless a custom model keeps them.
- *Factory models are not kept alive.* Which models were returned is remembered by weak references, so an original is released once its snapshot is stored. Objects that do not support them, such as instances of classes with `__slots__` but no `__weakref__`, are kept until the run ends. A snapshot keeps whatever the model keeps: one that stores its training data does so in every fold, unless its `__deepcopy__` leaves them out.

**Incremental fits (EXPERIMENTAL, `incremental=True`).** By default, every block is fitted from scratch. With an expanding window, though, every fold trains on the rows of the fold before it and a few more. If asked to, `OlsModel`, `RidgeModel` and `SelectedRidgeModel` use that: each new row is reduced once, into a triangle that all later folds use.

> **Known defects.** Two kinds of data make incremental fits differ from fits from scratch by far more than rounding, without a warning: **rank mismatch with repeated singular values**, and **penalty selection at the rounding noise floor**. Section 1.9 has reproducers and the plan. Until then, use this path to explore, and the default for results.

- *State:* the R factor of the *centred* columns and y, in their own units; the number of rows; the means, in two parts so that nothing is lost to an offset; the smallest and largest value of each column; and which columns are equal so far. It has `O(p^2)` numbers.
- *Update:* new rows are centred about their own mean and stacked below the old R, with one more row, `sqrt(m n / (m + n)) * (new mean - old mean)`. That row is exactly what moving both parts to their common mean adds to `C'C`. The QR of the stack is the new R. Householder QR is backward stable column by column, so the state is as good as the QR of all rows. No `X'X` is formed, and no raw offset is squared.
- *Standardization* stays exact although means and deviations change with every fold, because it is applied afterwards: means are already out, the standard deviation of a column is the norm of its column in R divided by `sqrt(n)`, and dividing columns of R by these gives the R of the standardized matrix. Constant columns, equal columns and the penalty are treated there, on at most `p + 1` rows, by the same code as for a fit from scratch: one SVD, the same cutoffs, the same formulas. The penalty enters the ridge formula with the current n.
- *Choosing the penalty:* the rows known before the validation tail also only grow, so `SelectedRidgeModel` has a second triangle for them. Scoring is not incremental, since the tail is another one in every fold: each candidate predicts all `validation_size` rows of it. That is a fixed amount of work per fold.
- *All rows are read again*, exactly as by `fit`, for a fold in which
  - a value exceeds 2^900 in size (about 8e270), or all values of a column or of the target are below 2^-900;
  - a singular value is within `eps * max(n, p) * max(s) / 2` of its cutoff, so that rounding could decide the rank. This includes collinear columns with an explicit `rcond=0`; with the default cutoff, they do not need it;
  - a singular value that counts is below `1e-6 * max(s)`, where rounding alone changes predictions noticeably, whichever way they are computed;
  - there are fewer rows than in a fold before, which only happens for the selection, if `make_model` returns models with different validation tails.

  A run in which this happens in every fold is quadratic again.
- *Not incremental:* custom models, which get a new model and a copy of the training rows for every block; and rolling windows, which would have to remove rows from R. Removing rows is less stable than adding them, and the cost of rolling windows is linear anyway. For these, `incremental=True` changes nothing.
- *What changes:* apart from the known defects, a fold equals the same model fitted to its training rows alone up to rounding, no longer bit for bit. The rank can differ if singular values are repeated. The chosen penalty can differ if two candidates are at the very limit of the tie rule, or if their validation errors are themselves at rounding level, for example with targets without noise. For columns that are not close to collinear, weights and predictions agree to about 1e-14 relative to the largest one; in general, the difference grows with the condition number of the standardized columns, in weights also with its square, as rounding errors of any solver do. The tests require 1e-10 for condition numbers around 1e3. Past folds still depend on past rows only, and that is tested bit for bit: changing any later row changes nothing.

**Cost.** *Linear cost of expanding runs is PENDING* until the hardened incremental path is the default (section 1.9). Today's default fits an expanding window from scratch, and the rows it copies and reduces over a run add up quadratically. The first line of the table holds for `incremental=True` only, and only if no fold reads all rows again. With N rows, blocks of B rows, p features, and an expanding or a rolling window of W rows:

| Fits | Training rows gone through | Calculated payload in bytes | Work of the solver |
| --- | --- | --- | --- |
| expanding, incremental (experimental) | N, or 2 N with selection | `8 (p + 1)` per row | `O(N p^2 + (N / B) p^3)` |
| expanding, from scratch (default) | about `N^2 / (2 B)` | `8 p + 40` per row | `O(N^2 p^2 / B)` |
| rolling | at most `N W / B` | `8 p + 40` per row | `O(N W p^2 / B)` |

These are bounds for the solver and its training data. The run as a whole also has to

- check its inputs once: values of shared rows (`O(N p)`), times and the grid (`O(N)`), and the clock, by a binary search for every row (`O(N log N)`);
- find the training rows of each block with binary searches, `O((N / B) log N)`;
- predict all rows, `O(N p)`, and with C candidates and a validation tail of V rows, score `O((N / B) C V p)`. Computing the parameters of each candidate adds `O((N / B) C p^2)`, which is the larger part if the tail is shorter than p.

So with a rolling window, or with incremental fits that never read all rows again, the total is linear in N but for the logarithm of the searches, which is hardly noticeable in practice. With an expanding window by default, it is quadratic. From scratch, `SelectedRidgeModel` roughly doubles the work of the solver but copies nothing more, since it selects on a view of its training rows. For N = 1,000,000, B = 100 and p = 20, copies for fits from scratch add up to about 1 TB; incremental fits go through 0.17 GB.

**Memory.** *PENDING* until the hardened incremental path is the default (section 1.9): what is held at any one time grows linearly with N, for models whose own state does not grow with their training data (see *Factory models* above for those that keep them). The claim is not to be relied on before that, because the default copies all training rows of an expanding window anew for every block. Only one such copy is held at a time, and the peaks measured below grow about linearly, but the copies of a run add up to `O(N^2 / B)` rows. Beyond the inputs, what is held is

- during a fit from scratch, one copy of its training rows, a column of n numbers and a few blocks of 16,384 rows; during an incremental one, a block and the triangles;
- during validation and prediction, two columns and a mask of the rows predicted;
- during the checks of the inputs, index, time and mask columns with one entry per row, for the clock and the grid, and two batches of features with a mask, for up to 65,536 shared rows at a time;
- the result: predictions, times and rows of all blocks, and one small fit for each.

**Measured** by `benchmarks/walk_forward_scaling.py`, for 8 features, blocks of 5,000 rows and a rolling window of 20,000:

```sh
uv run python benchmarks/walk_forward_scaling.py --rows 400000   # the default is 200000
```

Each cell has the numbers for 100,000, 200,000 and 400,000 rows. The payload is *calculated* by the formulas above, over blocks that were fitted; for selection, it is an upper bound. The peak is that of traced allocations above the input baseline (`tracemalloc`), which has the arrays of NumPy but not the workspace of LAPACK, so it is not the memory of the process. Times are from one machine with 8 cores.

| Model | Fits | Seconds | Payload in MB (calculated) | Peak traced MB |
| --- | --- | --- | --- | --- |
| `OlsModel` | expanding, incremental (experimental) | 0.05, 0.08, 0.17 | 6.8, 14.0, 28.4 | 10.0, 10.0, 16.4 |
| `OlsModel` | expanding, from scratch (default) | 0.32, 1.27, 4.64 | 98.2, 405.0, 1642.5 | 15.9, 28.8, 54.5 |
| `OlsModel` | rolling | 0.12, 0.27, 0.53 | 35.9, 77.5, 160.7 | 10.0, 10.6, 16.4 |
| `SelectedRidgeModel` | expanding, incremental (experimental) | 0.07, 0.14, 0.28 | 13.7, 28.1, 56.9 | 10.0, 10.0, 16.4 |
| `SelectedRidgeModel` | expanding, from scratch (default) | 0.57, 2.20, 9.22 | 98.2, 405.0, 1642.5 | 15.9, 28.8, 54.5 |
| `SelectedRidgeModel` | rolling | 0.23, 0.51, 1.06 | 35.9, 77.5, 160.7 | 10.0, 10.6, 16.4 |

### 1.8 Example (Checkpoint 2)
```python
import lob_engine as le
from lob_engine.alpha import (
    CausalSchedule, SelectedRidgeModel, build_alpha_dataset, build_feature_matrix, run_walk_forward
)

le.generate_synthetic_tape("demo.lob", seed=1, count=50_000)
table = le.extract_features("demo.lob", depth=5, sample_interval_ns=1_000)
about = {"sample_interval_ns": 1_000, "source_id": "demo"}
result = run_walk_forward(
    lambda: SelectedRidgeModel(penalties=(0.0, 0.01, 0.1, 1.0), validation_size=1_000, embargo=20),
    build_feature_matrix(table, **about),
    build_alpha_dataset(table, horizon_steps=20, **about),
    CausalSchedule(first_test=5_000, test_size=4_000, min_train_size=3_000, embargo=20),
)
for fold in result.folds:
    rows, penalty = len(fold.signal.predictions), fold.signal.metadata["penalty"]
    print(f"block {fold.fold}: {fold.n_train} training rows, penalty {penalty}, {rows} predictions")
```
The tape is synthetic, so this shows how the parts fit together and nothing about markets. The test suite runs this example.

### 1.9 Deferred from Checkpoint 2 to the next checkpoint
Checkpoint 2 lands with fits from scratch as the default. Incremental fits stay in the code as an experiment. The following is in scope for the next checkpoint.

**High 2: rank mismatch with repeated singular values.** The default cutoff of a singular value depends on its singular vector. If singular values are equal, these vectors are any basis of a plane, and each way to reduce the rows finds another one. The checks for rounding compare values with cutoffs, but do not see that the cutoffs themselves are arbitrary.

- *Reproducer:* a, b, c, e are the Walsh functions 1, 2, 4 and 8 (orthogonal columns of -1 and 1) on 128 rows permuted by `np.random.default_rng(0).permutation(128)`. `X = [1e12 + a, 1e12 + a + b/4096, c, c + e/4096]`, `y = b + e`, and the first 21 rows appended once more. Horizon 20, `first_test=77`, `test_size=71`, `min_train_size=10`, `OlsModel`. The last fold has 128 training rows.
- *Result:* rank 2 and a first prediction of -0.000244 incrementally; rank 3 and -0.658 from scratch (-0.895 with the Walsh functions 1, 2, 3 and 4). No row is read again. These numbers are those of the AVX-512 kernel of OpenBLAS (the default on the machine used, as with `OPENBLAS_CORETYPE=SkylakeX`). On the Haswell and Zen kernels both paths give rank 3, but the predictions still differ, by about 19% of their scale; on the Nehalem, Sandybridge and Prescott kernels they differ by about 4%.
- *The default is not right here either, only reproducible.* Fitted from scratch to the same 128 rows in 200 random orders, the rank was 2 in 67 cases and 3 in 133. So reading all rows again is not enough: the rule for the rank must not depend on the basis.

**High 3: penalty selection at the rounding noise floor.** If the validation errors of all candidates are nothing but rounding, the smallest one is arbitrary. The winner is then fitted to all rows, where the penalty does matter.

- *Reproducer:* `rng = np.random.default_rng(3); x = rng.normal(size=128); y = x + rng.normal(size=128); x[-10:] = x[:98].mean(); y[-10:] = y[:98].mean()`, and 21 rows with `x = y = 1` appended. Horizon 20, `first_test=80`, `test_size=68`, `min_train_size=10`, penalties `(0, 100)`, `validation_size=10`.
- *Result:* penalty 100 and a prediction of -0.0031 incrementally; penalty 0 and 0.9645 from scratch. The errors from scratch are about 5.4e-17 and 5.7e-17.
- *Second reproducer:* `x = np.random.default_rng(1).normal(size=50); x = np.r_[x, -x, 0, np.zeros(10), 1, 2]`, `y = x`. Horizon 1, `first_test=61`, `test_size=51`, `min_train_size=20`, penalties `(0, 1)`, `validation_size=10`. Penalty 1 and a last prediction of 1 incrementally; penalty 0 and 2 from scratch.

All three are in the test suite as expected failures of the incremental path, which compare rank, penalty and predictions with a fit from scratch. The marker is not strict, because how the defect shows, in the rank or only in the predictions, depends on the kernel of the linear algebra library, and a strict marker would fail the suite on some kernels. An unexpected pass is therefore not reported; when the hardening lands, these become ordinary tests, which report it. They depend on rounding, so another NumPy or LAPACK may show them with other data.

**Planned hardening**

1. Property tests with Hypothesis (a development dependency) that incremental fits and fits from scratch agree in rank, penalty, weights and predictions.
2. Mutation tests of the update, the cutoffs and the checks that lead to reading all rows again.
3. Targeted cases: degenerate spectra (repeated and nearly repeated singular values, at and near the cutoff) and validation errors at the noise floor.
4. A rule for the rank that does not depend on the basis, and one for penalties whose errors cannot be told apart, for both paths.
5. Once all of these pass: `incremental=True` becomes the default, and the claims marked PENDING in section 1.7 are measured again and confirmed.

**Also deferred**

- *Custom models without weak references* (review: Medium). Instances of classes with `__slots__` but no `__weakref__` are kept until the run ends (section 1.7). If they hold their training data, peak memory is quadratic. Refusing such classes or giving up the check for reused instances would change the contract of `make_model`, which needs a decision.
- *Needless rereads for ridge* (review: Low). The check for weak directions ignores the penalty, so a column that is nearly the sum of others, or one extreme row, can make every incremental ridge fit read all rows again.
- *Rereads are not reported* (review: Low). Their number is internal, so a caller cannot see why an incremental run became slow.

---

## 2. `lob_engine.eval` Contract

### 2.1 Domain types (Checkpoint 1)
The conventions of section 1.1 apply.

| Type | Fields | Rules |
| --- | --- | --- |
| `ReturnSeries` | `returns` f64 (n,); `timestamps_ns` i64 (n,); `periods_per_year` | n >= 1; finite; timestamps strictly increasing; factor finite and > 0 |
| `SharpeStats` | `sharpe`, `std_error`, `t_stat`, `p_value`, `probabilistic_sharpe`, `deflated_sharpe`; `n_obs`, `n_trials` | no infinities; `std_error` >= 0; probabilities in [0, 1]; counts >= 1 |
| `BootstrapCI` | `estimate`, `lower`, `upper`, `confidence_level`; `n_resamples`, `block_length`, `seed` | finite; `lower <= upper`; 0 < level < 1; counts >= 1; `seed` >= 0 |
| `EvalReport` | `name`; `sharpe_stats`; `bootstrap_cis` name -> `BootstrapCI`; `metrics` name -> float | metrics finite; mappings empty by default |
| `Evaluator` (Protocol) | `evaluate(ReturnSeries) -> EvalReport` | |

**NaN means "undefined or not computed"** in every float of `SharpeStats`, including `sharpe`, so a flat or one-period strategy can be reported. `SharpeStats` with NaN in the same places are equal. `sharpe` and `std_error` are annualized. An estimate may lie outside its interval, as happens with skewed statistics.

**`EvalReport` and `Evaluator` are provisional.** They describe strategy returns, while Checkpoint 3 reports on predictions. It may split them into a predictive and a strategy report. Expected additions: coverage counts (rows causal, scored, without label, without prediction), a `provenance` mapping (NumPy version, `source_id`, spec, model name), and `n_undefined` in `BootstrapCI`.

### 2.2 Predictive evidence (Checkpoint 3a, planned: `eval/predictive.py`)
```python
score_predictions(result: WalkForwardResult, dataset: AlphaDataset, *, seed: int) -> PredictiveReport

PredictiveScore:  r2, information_coefficient, hit_rate, n_scored, n_directional
Coverage:         n_causal, n_scored, n_unlabelled, n_no_prediction
PredictiveReport: name, target, horizon_steps, source_id,
                  folds: tuple[PredictiveScore, ...], pooled: PredictiveScore,
                  error_reduction: HacResult, r2_interval, ic_interval: BootstrapResult,
                  fold_coverage: tuple[Coverage, ...], coverage: Coverage, provenance: Mapping[str, str]
```
Before joining labels on `source_indices`, it compares target, horizon, `source_id` and the order of features of `result` and `dataset`, and raises `ValueError` for any difference. If both lack a `source_id`, `provenance` says that the source is unverified.

Per fold and pooled over all folds, on rows with both a prediction and a label:

- **Out-of-sample R^2:** `1 - sum((y - prediction)^2) / sum((y - m)^2)`, where m is the training mean of the row's *own* fold. Pooled, both sums run over all folds. Zero means no better than the mean.
- **Information coefficient** (Pearson) and **hit rate** (equal signs, where neither target nor prediction is 0).
- **Uncertainty:** a HAC test of the mean of `(y - m)^2 - (y - prediction)^2`, the reduction of the squared error; and bootstrap intervals for R^2 and the information coefficient that resample predictions, targets and baselines jointly. All of them get `overlap = horizon_steps`.
- **Coverage:** causal rows, rows scored, without label, and without prediction. Always reported.

Predictions are not returns: nothing here is a `ReturnSeries` or has a Sharpe ratio.

### 2.3 Statistics (Checkpoints 3a and 3b, planned: `eval/stats.py`)
```python
mean_hac(values, *, lags: int | None = None, overlap: int = 1) -> HacResult   # mean, std_error, t_stat, p_value, lags, n_obs
bootstrap_ci(statistic: Literal["mean", "sharpe", "r2", "ic"], *series, overlap: int = 1, confidence_level=0.95,
             n_resamples=10_000, block_length: int | None = None, seed: int, batch_size=256) -> BootstrapResult   # interval | None, n_undefined
probabilistic_sharpe(returns, *, benchmark: float = 0.0) -> float
deflated_sharpe(returns, trials: TrialSet) -> DeflatedSharpe   # probability, benchmark, effective_trials
```
- **HAC (Newey-West).** The estimand is the *mean* of the series, tested against 0, two-sided. Bartlett weights, variance multiplied by `n / (n - 1)`, standard normal reference. Lags default to `max(2 * overlap - 1, floor(4 * (n / 100)^(2/9)))`, at most n - 1.
- **Stationary bootstrap.** Blocks of geometrically distributed length, mean `block_length` (default `max(2 * overlap, ceil(n^(1/3)))`, at most n; an explicit one below `overlap` raises `ValueError`), wrapping around the end. Percentile interval with NumPy's `"linear"` quantiles. The generator is `PCG64(seed)`, and draws are ordered by resample, so `batch_size` limits memory to O(batch_size * n) without changing results. Reproducibility is promised for one NumPy version, which is recorded. The number of resamples with an undefined statistic is always reported; the interval uses the others, and is withheld if more than 1% are undefined.
- **Overlapping labels.** Targets h rows ahead share h - 1 of their steps with the next one, so errors are correlated over h - 1 lags. Bartlett weights shrink the last of these towards 0, so h - 1 lags are not enough, and defaults based on n alone ignore the overlap altogether. *Exploratory observation* (seed 1; 1,500 series of sums over h normal draws; 600 resamples), coverage of nominal 95% intervals for the mean:

  | h, n | HAC: rule on n alone | h - 1 lags | 2h - 1 lags | Bootstrap: block n^(1/3) | h | 2h |
  | --- | --- | --- | --- | --- | --- | --- |
  | 20, 1,000 | 73% | 89% | 92% | 85% | 90% | 90% |
  | 20, 5,000 | 80% | 89% | 92% | 89% | 90% | 91% |
  | 50, 5,000 | 61% | 87% | 91% | 80% | 88% | 90% |

  A reviewer's simulation, also exploratory, prompted these defaults; its figures are not reproduced here. The defaults come close to 95% but stay below it, so results near the threshold should not be read as significant.
- **Spacing.** Lags and blocks count observations. Statistics of a `ReturnSeries` need a regular grid, since `periods_per_year` assumes one; unequal spacing raises `ValueError`. Predictive statistics run on causal grid rows, where missing rows make the distance between neighbours vary. They are statements per observation, not per unit of time, and the report says so.
- **PSR.** `Phi((SR - SR*) * sqrt(n - 1) / sqrt(1 - g3 * SR + (g4 - 1) / 4 * SR^2))`, with *per-period* ratios, skewness g3 and kurtosis g4 (3 for a normal). It assumes independent returns. `SharpeStats.std_error` is the matching standard error, while `t_stat` and `p_value` are those of the HAC test, so `t_stat` is not `sharpe / std_error`.
- **DSR.** PSR against `SR* = max(0, sqrt(V) * ((1 - c) * PhiInv(1 - 1/N) + c * PhiInv(1 - 1/(N e))))`, c = 0.5772 (Euler-Mascheroni). V is the variance of per-period Sharpe ratios *across trials*, and N >= 1 the effective number of trials; a smaller one raises `ValueError`. The clamp matters for N close to 1, where the formula turns negative; for N = 1, SR* is 0. `TrialSet` holds the ratio of every trial and, if known, an effective count with the method behind it; otherwise N is the raw count. Correlated trials distort both N and V, so the raw count is not automatically the cautious choice.
- **Recorded** with PSR and DSR: benchmark, skewness, kurtosis, per-period Sharpe ratio, effective trials, variance across trials. Entries that are not available are left out.
- **Limits of DSR:** it corrects for the trials it is told about. It does not see abandoned ideas, choices made after looking at the data, or leaks, and does not by itself remove selection bias.

PSR and DSR are pure functions in Phase 3, tested against published examples. They get real input only in Checkpoint 4.

### 2.4 Degenerate cases
A series is **constant** if `max - min <= 1e-12 * max(abs(x))`, which includes `max == min`.

| Case | Result |
| --- | --- |
| One observation | every float of `SharpeStats` and `HacResult` but the mean is NaN; no intervals |
| Constant returns, zero or not | the same |
| Constant targets in a fold | its R^2 and information coefficient are NaN; its rows still count in the pooled figures |
| Constant predictions | the information coefficient is NaN; R^2 is defined |
| Trial ratios missing, or only one of N > 1 known | `deflated_sharpe` is NaN |
| No row to score | scores are NaN, counts are reported |

### 2.5 Tearsheets (Checkpoint 3b, planned: `eval/tearsheet.py`)
`render_tearsheet(reports: Mapping[str, PredictiveReport], *, format: Literal["text", "markdown"] = "markdown") -> str`. Reports appear side by side under their names, for example `{"microprice": ..., "midprice": ...}`. Tables only: target and horizon, scores by fold and pooled, uncertainty, and coverage. NaN is printed as "unavailable", never as 0.

---

## 3. Optional Checkpoint 4: `LinearOfiStrategy` Bridge
A Rust `Strategy` that trades fitted coefficients inside `run_backtest`, to show how quickly a signal decays with latency. It starts only if Checkpoint 2 is stable and Checkpoint 3 shows a reason to. Everything about strategy returns belongs here: a tearsheet with Sharpe ratios, and

`returns_from_backtest(result, marks: FeatureResult, *, capital_ticks, periods_per_year) -> ReturnSeries`

from a marked-to-market equity curve on a regular time grid: `equity = capital + cash + position * mark`, in ticks times quantity. The mark is the midprice at the grid point, or the last known one while the book is one-sided. `return[k] = (equity[k] - equity[k-1]) / capital`, with fixed capital, so returns are additive and have no unit.

Open questions:

1. `BacktestResult` is an order log with position and cash, not an equity curve. Either the log is joined with a feature table, which must first settle which clock its timestamps use when latencies are not zero, or Rust gets an additive equity output.
2. One feature kernel shared by `extract_features` and the strategy, or two with a parity test.
3. How `FeatureSpec`, names and coefficients travel through `strategy_params`, which only takes market maker settings today.
4. `run_backtest` does not expose the depth of the strategy's book view, which is fixed at 5.
5. `BacktestResult` has no predictions, which a parity test needs.
6. How the strategy acts on a time grid, given that messages can share a timestamp.

---

## 4. Plain-English Walkthrough

**The problem.** Phase 2 produces a table of what the order book looked like. To learn whether order flow predicts prices, we need pairs of "what we knew" and "what happened next", and an honest test on data the model has not seen. The usual ways to fool oneself are to let the future leak into the inputs, to train on outcomes that overlap the test period, to test only on moments that turned out well-behaved, and to report the best of many tries.

**The design.** Checkpoint 1 provides the tools against the first three before any model exists; Checkpoint 2 has to use them. There are two tables: one with every moment a model could have acted on, and one with the moments whose outcome we later learned. Models learn from the second, but predict from a table that does not contain answers. The splitter trains on the past and tests on the future, with a gap: *purge* removes rows whose outcome was not known before the test began, *embargo* adds distance because neighbouring moments resemble each other. Every row remembers its place in the original table. The fourth trap is reduced, not removed, in Checkpoint 3.

**The tradeoffs.**
1. **Copies instead of views.** Phase 2 hands out views of Rust memory. Selecting rows needs a copy anyway, and a second one into memory that cannot be written means nobody can change the data later. While a dataset is built, the matrix exists twice, and every fold taken from it is a copy. In return, a training set contains nothing of the test set, not even out of sight.
2. **Dropping invalid rows instead of keeping NaN.** A single NaN would spread to every coefficient. In exchange, dataset rows are unevenly spaced, so each carries its source row.
3. **Purge and embargo in rows, not in time.** Rows match how the horizon is defined and are exact. Rows can share a timestamp, though, so by default the splitter also demands that training labels end at a strictly earlier time.
4. **Frozen dataclasses.** Checks run once, at construction, and hold from then on. Changing something means building a new object.
5. **Copies of models in results.** A result keeps its own copy of every model and hands out further copies, so history cannot be rewritten by fitting again. In exchange, custom models must be copyable.
6. **Fitting again instead of updating, for now.** When the training window only grows, the linear models can keep a small summary of the past and add the new rows to it, which makes long runs fast. On some rare data, that still gives another answer than a new fit, so it is an experiment that has to be switched on. By default, every fold is a new fit: slower for long expanding runs, but exactly what the model gives for these rows alone.
7. **Protocols instead of abstract base classes.** Any class with the right methods is a model, and mypy checks the signatures. At run time, `isinstance` only checks that the methods exist.

---

## 5. Review Notes

**First round**
- `predict` takes a `FeatureMatrix`, so the newest rows can be scored and labels cannot leak into predictions.
- Datasets, matrices and signals carry `source_indices`; datasets also carry label ends and a `FeatureSpec`.
- A bare row count needs an explicit purge, and a purge below the horizon is rejected.
- `separate_timestamps` was added in Checkpoint 1 because it is a single search per fold. It required storing `label_end_timestamps_ns`, since the row a label ends at is often not in the dataset.
- Masked arrays and `timedelta64` are refused, and `sharpe` may be NaN.
- The Rust bridge moved to an optional Checkpoint 4.

**Second round**
- Constructors no longer accept the internal storage type, and label times must agree with row times.
- Every column the builders use is checked, and inference does not touch target prices.
- Folds share memory after pickling, and short windows no longer allocate the whole history.
- Specs record sampling interval and `source_id`, and signals carry the spec. Tick size and symbol can be passed, so they do not depend on PyArrow.
- Phase 3 ends with predictive evidence. Strategy returns and their Sharpe ratios moved to Checkpoint 4.
- The runner of Checkpoint 2 schedules on causal rows from the start of the data, instead of reusing the splitter for labelled rows.
- Time grids are the supported path; merging event rows in Python was dropped.

**Third round**
- Source timestamps are checked in full before rows are dropped, and a claimed time grid is verified.
- Feature names must match the selected depth, and tables have at most 256 levels.
- Folds offer slices, and their memory skips the gap between training and test.
- One dataset is one session. Collections of sessions are left for later.
- The walk-forward result binds target, horizon, source and feature order, and scoring compares them. `SignalResult` stays a description of features.
- The runner's guarantee is limited to structure; predicting row by row is the model's obligation, with a test that detects violations.
- Penalty selection has a contract, and HAC lags and block lengths follow the horizon.

**Sign-off**
- The default target is the midprice, because a microprice change contains terms built from the features.
- Timestamps are separated by default for datasets.
- `SignalResult` refuses a spec with a target or horizon.
- `take` always copies. Sharing adjacent rows, as tried in the second round, left held-out rows readable through `.base`.
- Copied folds are checked by their boundaries instead of row by row.

**Checkpoint 2**
- Linear models, penalty selection and the causal runner are implemented as planned. What sections 1.6 and 1.7 had left open is listed there under "Choices made in the implementation".
- The review of the implementation led to these changes: predictions from standardized parameters, a default cutoff that knows the offsets of columns, merged equal columns, and one decomposition for rank and solution; root mean squared validation errors; both cutoffs, rows and time, in the penalty selection; detached models in results; checks that the inputs of a run share one table and grid; predictions and choices that survive numbers out of the range of a float; and incremental fits for expanding windows.
- The last review found data on which incremental fits go wrong. They are therefore experimental and off by default, and their hardening is part of the next checkpoint (section 1.9). Copies of built-in models no longer share a fit, and the storage behind array fields has no public way to write to it.
- `CausalSchedule` replaces `WalkForwardSplit` in the runner, for the reason given in section 1.3. The splitter is unchanged; the two share conventions for windows, not code.

**Kept, with reasons**
- *Expanding runs of custom models are quadratic.* Only the built-in linear models have incremental fits, for now as an experiment; by default, their expanding runs are quadratic too. Section 1.7 states the cost.
- *Default horizon 1.* As specified for this checkpoint; section 1.4 states what it is worth.
- *Intermediate rows stay in the output of event tables.* The builders report the table as it is; later checkpoints use time grids.
- *The purge is conservative where rows were dropped.* An exact one would need the source rows, as the runner of Checkpoint 2 does it.
- *A caller's tick size or symbol overrides the metadata without a warning.* The caller may know better, for example for a tape without a header entry.
- *`source_id` is taken on trust.* A digest of the tape would cost a pass over the file and belongs to Phase 2.
- *Separating timestamps is not silently skipped.* Asking for it with a mere number of rows is an error; only the default adapts to the input.
- *Infinite predictions are refused, NaN is allowed.* A model may abstain; an infinity is an error.
- *Dataclass constructors are annotated with `int` and `float`.* Accepting NumPy scalars there would widen the type of the stored fields too.
- *Normal instead of Student-t reference.* The standard library has no t distribution, and tick data has many observations. For small n, p-values are slightly too small.
