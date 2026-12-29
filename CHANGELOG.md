# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- `PenaltySelection.noise_floor`: validation errors up to it are treated as
  indistinguishable from rounding and all tie. They can still have a part that is no
  rounding, for example if a large constant in the targets raises the floor.
  Selections that `select_penalty` returned at `45f1fcf`, where the field did not exist,
  can still be unpickled and get 0.0. Ones that were built by hand can be refused.

### Changed

- **Every fit from scratch can differ from `45f1fcf` in its last digits**, because the
  training rows are now reduced in a canonical order. The committed golden set agrees
  within 1e-10.
- The linear models of `lob_engine.alpha` have new rules for the rank and for ties
  between penalties ([RFC 0004](docs/rfcs/0004-phase3-cp3-hardening.md)). The default
  cutoff for the rank no longer depends on the basis of singular vectors. Penalties
  whose validation errors are all at the rounding floor tie, and the largest one wins;
  an error of exactly 0 has no precedence.
- Invariance to the order of the training rows is "bit-identical on the named golden and
  property-test data families, and within the RFC tolerance table for all other inputs,
  with ambiguous cases forcing a full refit" (RFC 0004, Done 1). Bit-identical means the
  same fit, bit for bit, regardless of the order of the training rows, for fits from
  scratch and `select_penalty`, in the same environment (machine, BLAS kernel, NumPy and
  OpenBLAS version). For `select_penalty` and `SelectedRidgeModel`, the training rows are
  those the candidates are fitted to; the validation tail is the last rows and is not
  reordered. Across environments, results are held to the tolerance table, and exact
  values are pinned only for the rank, the penalty and the flags. The
  [appendix](docs/rfcs/0004-appendix.md) names the families. The full refit is that of
  incremental fits; the others always read all rows.
- The mechanism is the canonical order of fits from scratch and of `select_penalty`. It
  is derived from the values of the training rows, and -0.0 counts as 0.0. Finding it
  takes `O(n log n)` for n rows and a fixed number of features. Walk-forward splits,
  embargo and the order of predictions do not use it.
- **These rules apply on the default path (`incremental=False`) too.** A fit can return
  a different rank, penalty and predictions than at commit `45f1fcf`:
  - with repeated or nearly repeated singular values;
  - with nearly collinear columns next to offsets that are large compared to their
    variation. The part of the cutoff that stands for rounding of the data has grown by
    up to `sqrt(p)`, so directions that used to count can be dropped, also if singular
    values are far apart. p has all columns, constant ones included: adding columns
    without any information can lower the rank;
  - if validation errors are at the rounding floor, or tie but for rounding.

  On the 20 well-conditioned datasets of the committed golden set, ranks and penalties
  are the same, and weights and predictions agree within 1e-10.
- Incremental fits (`incremental=True`) apply the same rules, and reread all rows if
  these flag a case near one of their limits, or if the directions that a cutoff keeps
  and drops are too close to tell apart. Rounding of many updates can still add up to
  more than the rules allow for. With many rows, or next to large offsets, dropping some
  but not all directions is enough for a reread. They reduce rows in time order, so
  another order can change their last digits, and with nearly collinear columns and
  large residuals also the penalty.

### Fixed

- With repeated singular values, the rank of a fit from scratch depended on the order
  of the rows, and at the rounding floor, so did the penalty. The known reproducers of
  both now give the same result on both paths.
- With nearly collinear columns and large residuals, the order of the training rows could
  decide which penalty a selection from scratch chose.
- Features whose values are next to the smallest floats are centred and scaled with all
  digits. Their means and deviations could vanish, which gave wrong coefficients and
  ranks on both paths. `LinearFit` accepts scales that were rounded there.
- Whether values near the largest floats could be fitted depended on the order of the
  rows, because partial sums of a mean could overflow.
- If an incremental fit fails, whether in the first or a later block of rows, the
  selection or the final fit, the state is restored to what it was before that fit.
- Fits, selections and walk-forward runs, on both paths, no longer raise an error for
  tiny numbers that vanish if NumPy is set to raise one on underflow.
- `LinearFit` accepts fits to targets next to the smallest floats whose weight was
  rounded to one of these and whose coefficient was rounded to 0.
- `PenaltySelection` rejects candidate penalties that become the same float, for example
  `2**53` and `2**53 + 1`, with a `ValueError`.

### Notes

- Done 2 is deferred out of CP3; `incremental=True` stays opt-in and EXPERIMENTAL; the
  default stays the from-scratch path; Layer 2 returns after CP3 as its own RFC.
  Approved by Jonah 2026-12-29 10:05 ET. (Done 2 of RFC 0004 is the agreement of
  incremental fits with fits from scratch.) `incremental=True` carries no agreement
  guarantee with fits from scratch.
- `incremental=False` selects fits from scratch, but does not restore the numerics of
  `45f1fcf`, because both paths use the new rules.
