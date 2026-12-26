# Independence audit of the 300 semi-simulated epochs

## 1. What the 300 epochs are

- Arrays: `clean.npy` and `mixed.npy`, each 300 x 2000, float64, 200 Hz
  (10 s per row). They are **derived study inputs**, not the native public
  segmentation.
- Source cited by the project: Klados and Bamidis, *A semi-simulated EEG/EOG
  dataset for the comparison of EOG artifact rejection techniques*,
  Data in Brief 8 (2016) 1004–1006, doi:10.1016/j.dib.2016.06.032. The public
  release (Mendeley Data v4, CC BY 4.0) provides `Pure_Data.mat`,
  `Contaminated_Data.mat`, `VEOG.mat`, `HEOG.mat`; the original collection is
  described as 27 subjects, 19 electrodes, 200 Hz, 54 recordings of 30 s.
- The local 300 x 2000 arrays **lack a verified epoch-to-subject/channel/record
  mapping and a recovered generation script**. The frozen split file records
  this limitation. The exact 300 epochs cannot be reconstructed from this
  repository alone.
- No raw or derived EEG waveforms are redistributed.

## 2. The frozen partition

- `results/source_split.json` contains `internal.train` (150 indices) and
  `internal.validation` (150 indices).
- The partition is a random permutation of the 300 epoch indices with seed
  `20261028`, split 150/150. It is reproducible exactly: after the two
  `shuffle` calls consumed by the public EEG/EOG source splits (sizes 3864 and
  2768), `numpy.random.default_rng(20261028).permutation(300)` yields
  `train` and `validation` identically. `audit_300_epochs.py` verifies this.
- Train and validation are disjoint and their union is 0..299.
- The split file records: "All 300 previously analysed; retrospective
  development only." and "No subject mapping; source-disjoint not
  subject-disjoint", "Does not detect all approximate/overlapping source
  epochs", "Historical internal data used for training and validation, never
  called fresh test."

## 3. Parameter-selection history

- The development half (150 epochs) was used for parameter checks and
  one-at-a-time perturbations.
- The validation half was reserved for the fixed method and its variants.
- The supervised comparator used the validation epochs for checkpoint
  selection and the calibration epochs for training. Neither half is a fully
  pristine holdout for all methods.

## 4. Bidirectional finding: exact overlapping windows across the split

The audit (`experiments/data_split/audit_300_epochs.py`) computes the maximum
normalised cross-correlation between every pair of clean epochs over both
positive and negative lags with at least 0.5 s of overlap (FFT; direct
verification on the overlapping segments). Twenty-three pairs are exact shifted
copies: the maximum absolute difference of the mean-removed overlapping
segments is ~1e-15 (8.7% to 98.3% of the 2,000-sample length).

| pair | lag (ms) | overlap (%) | split |
| --- | ---: | ---: | --- |
| 51–259 | -2025 | 79.8 | validation–train |
| 22–278 | -3000 | 70.0 | validation–train |
| 115–172 | 3080 | 69.2 | train–validation |
| 66–120 | 3580 | 64.2 | train–validation |
| 211–295 | 3655 | 63.5 | train–validation |
| 3–160 | 5000 | 50.0 | validation–train |
| 38–224 | 5345 | 46.6 | train–validation |
| 211–283 | 5435 | 45.7 | train–validation |
| 260–279 | 5520 | 44.8 | train–validation |
| 126–173 | 6800 | 32.0 | train–validation |
| 172–186 | -9030 | 9.7 | validation–train |
| 228–237 | -9135 | 8.7 | train–validation |
| 55–254 | 175 | 98.3 | train–train |
| 283–295 | -1780 | 82.2 | validation–validation |
| 169–265 | 1795 | 82.1 | validation–validation |
| 75–272 | -1925 | 80.8 | train–train |
| 236–247 | -2890 | 71.1 | train–train |
| 116–235 | 4020 | 59.8 | train–train |
| 157–275 | -5495 | 45.1 | train–train |
| 60–135 | 5785 | 42.2 | validation–validation |
| 115–186 | -5950 | 40.5 | train–train |
| 57–189 | -7155 | 28.5 | train–train |
| 59–208 | -8890 | 11.1 | train–train |

Consequences:

- 12 pairs cross between train and validation, involving 11 of 150 validation
  epochs (7.3%): indices 3, 22, 51, 120, 172, 173, 224, 237, 279, 283, 295.
- 8 pairs lie within train and 3 pairs lie within validation, yielding 15 of
  150 validation epochs (10.0%) in any overlap pair (the above plus 60, 135,
  169, 265).

Descriptive per-epoch RMSE of the affected vs unaffected validation epochs
(11 vs 139 epochs, from `results/source_split_audit/summary.json`; no
inference):

| method | affected (n=11) | other (n=139) |
| --- | --- | --- |
| CESS-BLR (Final) | 3.992 uV | 4.217 uV |
| TCN S1 10s | 3.771 uV | 3.680 uV |
| VME-DWT (fixed L4) | 10.530 uV | 10.031 uV |
| Noisy input | 33.729 uV | 31.660 uV |

The direction is not uniform and the affected subset is small; this table is
descriptive only. Excluding the 11 cross-split validation epochs or all 15
overlapping validation epochs at the 80% target keeps the off-blink RRMSE
reduction over TCN at 65.6% and 65.2% (vs. 67.4% on all 150 epochs). The
factual point is that "independent validation" is not supported for this split.

## 5. What remains unknown

- Subject identity, channel, original record and segment offset of every row.
- Whether additional approximate overlaps exist; the audit detects exact
  overlaps at machine precision but does not prove the absence of others.
- Whether the 300 epochs were used for model selection in earlier development.

## 6. Recommended wording

Describe the 150/150 split as a **retrospective epoch-level random split** and
state the verified bidirectional overlap (23 pairs overall; 12 cross-split
pairs involving 11 of 150 validation epochs; 15 validation epochs in any
overlap pair). Do not claim subject-level independence or "unseen recordings".
For sensitivity analysis, exclude the 11 cross-split validation epochs and all
15 overlapping validation epochs and repeat the headline comparison.

## 7. Files

- `results/source_split.json` — frozen partition.
- `results/source_split_audit/overlap_pairs.csv` — 23 verified bidirectional pairs.
- `results/source_split_audit/epoch_membership.csv` — epoch -> split and overlap
  flags.
- `results/source_split_audit/summary.json` — counts, metrics, limitations.
- `experiments/data_split/audit_300_epochs.py` — reproducible bidirectional audit.
