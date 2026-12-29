# RFC 0004: Phase 3 Checkpoint 3 — Hardening

- **Status:** Draft, for Jonah's approval. **Date:** 2026-12-29. **Builds on:** RFC 0003 Checkpoint 2 (`45f1fcf`).
- **Detail:** [0004-appendix.md](0004-appendix.md). **Baseline:** the `alpha/` mutation rerun at `45f1fcf` (the Dec 28, 22:57 ET one is void).

## Summary (plain English)

Checkpoint 2 left the faster "incremental" fits off: on some data they disagree with a fit from scratch, whose answer there depends on the row order. This checkpoint adds rank and penalty rules whose fits from scratch are bit-identical in any row order on the named golden and property-test data families, and within the RFC tolerance table for all other inputs, with ambiguous cases forcing a full refit (Done 1). Agreement of incremental fits is deferred out of CP3 (Done 2): `incremental=True` stays opt-in and EXPERIMENTAL, and the default stays the from-scratch path. It also closes mutation-testing gaps, mostly in `linear.py` (95.74% against 98%); Systems does the same for Rust. A gate script pins mutation settings; small CI runs the ordinary tests.

## What's In

1. **Incremental fit hardening:** fix High 2 and High 3 on both paths; make the three xfail reproducers ordinary tests. Flip only after Done 1, 2 and 4, a clean pre-flip mutation run and the benchmark pass.
2. **Property tests:** row-permutation invariance, no future leakage, monotonic rank under `rcond`, `_same_slope` and `_can_be_best` tolerance pinning.
3. **Mutation fixes:** 91 behavioral survivors, the stacklevel artifact, 2 `_split_unequal` timeouts.
4. **Systems' Rust gaps,** then re-baseline both crates and lock the Rust gate.
5. **Gate tooling:** accepted lists keyed without line numbers, message-only classifier, `scripts/gate_mutants.sh`.
6. **N4** (warning on ambiguous decisions) and **N5** (in-place fitting, 548 MB → ~25 MB at 850k × 64).
7. **CI:** small workflow; mutation stays local.

**Milestones.** H1 about 4–5 fix passes; H2 CI half a pass; H3 Rust half a day. Cuts: N5, N4, then defer the default flip. Evaluation moves to Checkpoint 4, the optional bridge to Checkpoint 5.

**Ownership and tiers.** Python/quant owns the Python work, this RFC and the combined gate; Systems the Rust half; each reviews the other. `alpha/` and lob-feed T3; lob-core T2; `scripts/`, `ci/`, `.github/` T1; tests and docs T0.

## What's Out

Mutation in CI; new models, features or evaluation; lob-sim changes; performance work beyond N5; API breaks other than the default flip, the N4 warning and `PenaltySelection.noise_floor`; other §1.9 deferrals.

## Done Criteria

Python raw = killed / (killed + survived + timeout); adjusted = killed / (killed + survived + timeout − message-only − accepted equivalent). Rust = caught / (caught + missed), timeouts separate.

| # | Item | Done when |
| --- | --- | --- |
| 1 | Highs 2 and 3 | Invariance: bit-identical on the named golden and property-test data families, and within the RFC tolerance table for all other inputs, with ambiguous cases forcing a full refit. Reproducers pass without xfail. High 2 cases: **rank 3** in all 200 row orders, both paths. High 3: **100** and **1**, both paths, unambiguous. Golden set unchanged; independent checks pass; six settings. |
| 2 | Incremental agreement | Done 2 is deferred out of CP3; `incremental=True` stays opt-in and EXPERIMENTAL; the default stays the from-scratch path; Layer 2 returns after CP3 as its own RFC. Approved by Jonah 2026-12-29 10:05 ET. This deferral supersedes RFC 0003 line 262 on incremental agreement, so a fold of `incremental=True` is not guaranteed to equal a fit from scratch up to rounding. Criteria for that RFC: every fold agrees within appendix tolerances; inside a band it rereads. Regime matrix: ≥ 50 folds, ≥ 90% incremental per eligible cell; ≥ 20 reread folds per fallback cell. |
| 3 | Default flip | Last step of H1. Pre-flip benchmark, explicit `incremental=True`: time ≤ 2.5×, rows and memory ≤ 2.2× from 200k to 400k, zero prefix-scan rows, clear 20-penalty grid no reread or warning. H1 closes when the flip lands, OR with the old default after a benchmark failure, OR by Jonah's explicitly approved deferral (appendix G5); other failures block it. |
| 4 | Property tests | ≥ 200 accepted examples per regime, ≤ half excluded; derandomized final profile. |
| 5 | Mutation fixes | Each of the 91 killed, removed or accepted with a reason; ≤ 5 of them and ≤ 5 new accepted. |
| 6 | `_split_unequal` | Both fixed; regression test, 10 s child timeout. **Python timeouts 0.** |
| 7 | Python scores | Raw ≥ 85%; adjusted ≥ 98% on dataset and types; **linear.py 95.74% → ≥ 98%**; **walk_forward.py ≥ 98.5%** (now 97.87%). Zero unexplained survivors in `alpha/`. |
| 8 | Rust gaps | All 13 named mutants caught. |
| 9 | Rust scores | lob-core ≥ 92%, lob-feed ≥ 90%; every miss accepted; no unlisted timeout. |
| 10 | Gate | Passes from a clean checkout; reconciles populations against independent inventories; locks at CP3 close. |
| 11 | N4, N5 (if kept) | N4 warns once per ambiguous call or run. N5 bit-identical to the commit before it; peak ≤ 40 MB at 850k × 64. |
| 12 | CI | fmt, clippy, cargo test, build, pytest, mypy, stubtest; Python 3.11, 3.13, 3.11 + NumPy 1.26.4. A green hosted run is required to close. Every push, including the workflow, needs Jonah's explicit approval relayed through the chain, run as direct, logged commands. |
| 13 | Proof of build | Process order below. Passing the stamp gate is not proof by itself: every handoff attaches each final run's raw logs, with stamp ids, and its passing JSON run record. |

## Process and proof of build

1. Finish reviews and fixes, get Jonah's review, commit, freeze, rebuild once per environment, stamp (`--artifact 'python/lob_engine/_core*.so'`).
2. Verify: every final run (tests, Hypothesis, mutmut, cargo-mutants, CI parity) goes through `build_stamp.py run --expect-id`. A wrong imported extension fails its environment manifest. No shared or `/tmp` cargo targets; the gate records the stamp id.
3. Push only after Jonah's explicit approval relayed through the chain, as direct, logged commands; then hosted CI.
4. Every handoff attaches the raw logs with stamp ids and run records.

## Tradeoffs

- **User-visible behavior change on the default path.** The new rank rule and penalty floor apply on the default `incremental=False` path too. On degenerate data, fits can return a different rank, and selections a different penalty, than at `45f1fcf`. This is user-visible, not only a test change.
- `incremental=True` stays opt-in and EXPERIMENTAL, with no agreement guarantee with fits from scratch (Done 2 is deferred); `incremental=False`, the from-scratch path, stays the default.

## Risks

- Numerics depend on the kernel; all requested kernels are checked. The rules are new; one that fails an independent check is revised before the flip. Equivalence is judged by reading; load can turn misses into timeouts.
