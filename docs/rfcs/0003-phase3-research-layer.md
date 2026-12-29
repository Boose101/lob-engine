# RFC 0003: Phase 3 — Python Research Layer (`lob_engine.alpha` & `lob_engine.eval`)

- **Status:** Draft, pending Jonah's review (uncommitted)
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
| **1. Foundation (this change)** | Contracts, domain types, builders, splitter, unit tests |
| **2. Alpha models (MATH 405)** | OLS / Ridge, causal walk-forward runner |
| **3. Evaluation (STAT 420)** | 3a: predictive scores, HAC, bootstrap. 3b: PSR / DSR functions, predictive tearsheet |
| **4. Rust bridge (optional)** | `LinearOfiStrategy`, returns from backtests, strategy tearsheet, latency sweeps; starts only after 2 and 3 are accepted |

Checkpoints 1 to 3 are the plan. If time runs short, the bridge is cut first, then tearsheet polish, then PSR / DSR. Target dates are agreed with Jonah at each checkpoint review; none are set here. Each checkpoint delivers a short runnable example (section 1.5 has the first).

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
- **Checkpoint 2:** on data with `cond(X) <= 1e4`, QR and SVD coefficients agree within 1e-10 relative, and noise-free data returns the true ones within 1e-10. Collinear and constant columns give the documented solution. Changing `X` and `y` of a test block leaves the coefficients of its fold bit-identical. **Prefix test:** two tables agree up to some row and differ afterwards, including in which later rows are one-sided. For every block that starts in the common part, the start, the training rows and the fitted coefficients are identical. Predictions of common rows agree within 1e-12 relative or 1e-12 ticks absolute, whichever is larger. Block ends are compared only for blocks wholly inside the common part. **Negative test:** a model that centres its predictions on the mean of the block, and so uses later rows, must fail this comparison. All tests of the runner use time-grid tables, one of them made from a Replace-style tape with repeated timestamps.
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
| `AlphaModel` (Protocol) | `fit(AlphaDataset) -> Self`; `predict(FeatureMatrix) -> SignalResult` | `predict` never receives labels |

- **Row identity.** Timestamps repeat, so only `source_indices` identifies a row, and only **within one feature table**. A join across objects must also compare `spec.source_id`, a name for the table that the caller supplies. It is not computed or verified in Checkpoint 1; without it, keeping tables apart is up to the caller.
- **One clock.** Row times and label-end times describe rows of the same table. If a label ends at a row that is in the dataset, both times must be equal; otherwise its time must lie between those of the neighbouring rows in the dataset. Contradictions are refused. An error that fits between the neighbours cannot be detected.
- **`AlphaDataset`** also has `horizon_steps` (from the spec) and `features`, the same rows as a `FeatureMatrix`; it shares the bytes of `X`, times and source rows, which hold exactly these rows and no labels. `take(rows)` on both types selects by slice with a positive step, or by an array of strictly increasing row numbers within bounds; the spec is kept. **`take` copies** the selected rows into bytes of their own, for slices and index arrays alike. Rows left out, such as held-out labels, therefore cannot be read through the `.base` of an array, and the original can be freed. The cost is the size of the selection, about `8 p + 40` bytes per row. A slice needs no more than that; checking an index array takes one byte per entry, and scattered rows one temporary field at a time.
- **None means unknown.** When Checkpoint 2 compares specs, None is compatible with any value. Tick size and symbol are what the caller passes to the builder, or else what the Arrow schema metadata says; an entry is parsed only if it is needed. That needs PyArrow: if `import pyarrow` raises `ImportError`, whether it is missing or broken, they stay None, so pass them explicitly where results must not depend on installed extras. Any error of `to_pyarrow()` itself surfaces.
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

### 1.6 Linear models (Checkpoint 2, planned: `alpha/linear.py`)
```python
OlsModel(*, solver: Literal["qr", "svd"] = "qr", rcond: float | None = None)
RidgeModel(*, penalty: float, rcond: float | None = None)
SelectedRidgeModel(*, penalties: Sequence[float], validation_size: int, embargo: int = 0, rcond=None)
# all are AlphaModels; fitted.result -> LinearFit:
#   intercept, coefficients, penalty, singular_values, rank, feature_names, spec, n_obs
select_penalty(dataset, penalties, *, validation_size, embargo=0, rcond=None) -> PenaltySelection   # penalty, errors
```
**Why not the normal equations.** OFI of neighbouring levels is strongly correlated. Solving with `X'X` squares the condition number: at `cond(X) = 1e8`, all 16 digits of a double are gone. QR and SVD work on `X` itself.

- **Preparation:** columns are centred and divided by their standard deviation, from training rows only. Coefficients are reported in original units.
- **OLS:** `X = QR`, then `R b = Q'y`. The singular values of `R` are those of `X` and **decide the rank**: values at or below `rcond * max(s)` count as zero, with `rcond = eps * max(n, p)` by default. If the rank is deficient, QR falls back to the SVD minimum-norm solution in standardized units.
- **Ridge:** minimises `mean((y - b0 - Zb)^2) + penalty * sum(b^2)` over standardized columns `Z`, with `b0` not penalised. With `Z = U S V'`, `b = V diag(s / (s^2 + n * penalty)) U'y`. The *mean* keeps a penalty comparable between folds of different size. Penalty 0 is minimum-norm OLS; a negative or non-finite one raises `ValueError`.
- **Choosing the penalty:** `SelectedRidgeModel.fit` sees training rows only. The last `validation_size` of them are the validation tail. Each candidate is fitted on the rows whose label ends before the tail starts (`label_end_indices + embargo < s`, with s its first source row) and scored by mean squared error on the tail. The smallest error wins; among errors within 1e-12 relative of it, the *largest* penalty. The winner is then fitted again on all training rows. Candidates must be distinct, finite and >= 0, and there must be at least one; too few rows on either side raise `ValueError`. The grid is the caller's choice and has no default. The chosen penalty is in `LinearFit.penalty` and in the metadata of each fold's signal.
- **Special columns:** a column is constant if `max - min <= 1e-12 * max(abs(x))` on the training rows, which includes `max == min`. It is not scaled and gets coefficient 0. If K = 1, `imbalance_l1` equals `imbalance_lk`; the rank is deficient and the weight is shared equally.
- **Errors:** `RuntimeError` for predict before fit. `ValueError` for feature names that are missing, extra or in another order, for a spec whose depths, tick size, symbol or sample interval contradict those of the training data (None contradicts nothing; `source_id` may differ, since predicting on another table is legitimate), for empty training data, and for `n < p + 1`. Predicting zero rows returns zero predictions.
- **Transactional fitting:** results are assigned after everything has succeeded, so a failed `fit` leaves the previous fit intact.
- **Prefix behaviour:** a prediction depends on its own row and the fit only. Predicting a prefix gives the prefix of the predictions within 1e-12 relative; matrix products need not be bit-identical across sizes.

### 1.7 Causal walk-forward runner (Checkpoint 2, planned: `alpha/walk_forward.py`)
```python
CausalSchedule(*, first_test: int, test_size: int, min_train_size: int, embargo: int = 0,
               mode="expanding", train_size: int | None = None)
run_walk_forward(make_model: Callable[[], AlphaModel], features: FeatureMatrix,
                 dataset: AlphaDataset, schedule: CausalSchedule) -> WalkForwardResult
WalkForwardResult: folds: tuple[FoldResult, ...], target, horizon_steps, source_id, feature_names, spec, schedule
FoldResult: fold, model | None, signal: SignalResult, train_mean: float, n_train: int
```
The runner does what could have been done at the time:

1. **Schedule** on the rows of the causal `FeatureMatrix`, counted from the *start*: tests begin at row `first_test`, then every `test_size` rows; the last block may be shorter. Labels play no part.
2. **Train** on the labelled rows whose label ends before the block starts: `label_end_indices + embargo < s`, with s the source row of the first test row, and `label_end_timestamps_ns` before its timestamp. `rolling` keeps the last `train_size` of them.
3. **Predict** every causal row of the block with a new model. If fewer than `min_train_size` labelled rows are known, the block stays where it is and its predictions are NaN.
4. **Join** labels afterwards by `source_indices`, for scoring only.

`features` and `dataset` must have the same `source_id`, feature names in the same order, and otherwise compatible specs. `target` and `horizon_steps` of the result are those of `dataset.spec`.

**What is guaranteed, and by whom.** The runner enforces the structure: which rows are in a block, which labels were known, inputs without labels, and a new model for each block. `make_model` must return a fresh instance every time; the runner keeps those it has seen and raises `ValueError` if one comes back. It cannot enforce that a model predicts each row from that row and its fit alone, because a model receives a whole block at once. **That is an obligation of the model.** The linear models here meet it; custom models are trusted extensions, and the prefix test of section 0, with its negative test, is how to check them.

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
5. **Protocols instead of abstract base classes.** Any class with the right methods is a model, and mypy checks the signatures. At run time, `isinstance` only checks that the methods exist.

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

**Kept, with reasons**
- *Default horizon 1.* As specified for this checkpoint; section 1.4 states what it is worth.
- *Intermediate rows stay in the output of event tables.* The builders report the table as it is; later checkpoints use time grids.
- *The purge is conservative where rows were dropped.* An exact one would need the source rows, as the runner of Checkpoint 2 does it.
- *A caller's tick size or symbol overrides the metadata without a warning.* The caller may know better, for example for a tape without a header entry.
- *`source_id` is taken on trust.* A digest of the tape would cost a pass over the file and belongs to Phase 2.
- *Separating timestamps is not silently skipped.* Asking for it with a mere number of rows is an error; only the default adapts to the input.
- *Infinite predictions are refused, NaN is allowed.* A model may abstain; an infinity is an error.
- *Dataclass constructors are annotated with `int` and `float`.* Accepting NumPy scalars there would widen the type of the stored fields too.
- *Normal instead of Student-t reference.* The standard library has no t distribution, and tick data has many observations. For small n, p-values are slightly too small.
