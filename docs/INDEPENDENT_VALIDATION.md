# Independent evaluation for v1.3.0-jsen

This frozen independent evaluation used [PhysioNet EEGMAT v1.0.0 and OpenNeuro
ds003490 v1.1.0](DATA_SOURCES_AND_LICENSES.md). The strict-local estimator
(A0) and AT remained at `4cd07fb`. The [CA rules](CONFIDENCE_ADAPTIVE_SPEC.md)
were fixed before evaluating these cohorts. The package includes summary
tables and figures. A full rerun requires the source recordings and the
separate evaluation harness.

## Cohorts and scoring

| Panel | Inputs and analysis unit | Tables |
| --- | --- | --- |
| I-10s | 36 background–donor pairs, four segments each, 864 mixtures | [80% target](../results/independent_core/i10s_matched80_summary.csv) |
| I-30s | 35 pairs, two segments each, 420 mixtures. The expanded analysis adds two segments from existing pairs | [80% target](../results/independent_core/i30s_matched80_summary.csv) |
| I-Clean | 214 balanced EEGMAT segments before injection. Unchanged means maximum absolute change ≤ 1e−7 | [Controls](../results/independent_core/iclean_summary.csv) |
| I-Nat | Six contiguous 30 s Fp1 blocks per participant. All 36 original participants, 35 with peaks, 34 passing channel QC, 25 controls | [Natural EEG](../results/independent_natural/) |
| I-ERP | Full auditory oddball recordings. Compare high-VEOG averages to disjoint low-VEOG averages within participant, tone and lead (Fz, Pz, Fp1) | [Disjoint and all trials](../results/independent_erp/) |

EEGMAT Fp1 backgrounds were demeaned, resampled from 500 to 200 Hz and
filtered at 0.5–40 Hz. Subject31 supplied only 80 s, so the balanced long
panel has 35 pairs. The original OpenNeuro group comprised 25 controls
(CTL) and 11 participants with Parkinson's disease. Two donors failed
channel QC and were replaced for injection only. EEG used the TP9/TP10
average reference. VEOG supplied injected artifacts and proxy labels.
The cleaner received one EEG channel.

Both injection polarities were balanced. Each segment contributed six SNRs
(−7, −5, −3, −1, +1, +3 dB), weighted equally within participant. Five-fold
calibration used training folds to set a subtraction gain, keeping background
and donor IDs disjoint across folds. All and CTL used separate calibrations.
Paired targets were 80% projection attenuation with 70% and 90% sensitivity
analyses. Natural EEG used 50% peak attenuation. Check achieved attenuation
and status before ranking methods. Insufficient native suppression or a miss
over two percentage points makes a comparison descriptive.

Natural event matching maximized one-to-one matches within ±100 ms, then
minimized latency (±150 ms sensitivity). ERP processing used full 30 s blocks
and an end-anchored block for the remaining suffix. The primary disjoint
target comparison required at least five trials per group (18 participants).
The main paired tests used two-sided Pratt signed ranks with Holm adjustment
within endpoint families. Mean-difference intervals used 10,000 paired
bootstrap draws. ROC and average precision used 2,000 participant resamples.

## What changed with CA

- At 30 s A0 and CA reached 80.03% and 80.07% attenuation. Mean off-blink
  RRMSE fell from 0.0892 to 0.0487 (CA minus A0 −0.0405, 95% CI
  −0.0589 to −0.0234, Holm p = 0.00353; 22/35 pairs lower). Whole-record RRMSE
  was 0.4150 vs. 0.3934 (Holm p = 1.0) and peak-window low-frequency RMSE rose
  by 3.675 µV (35/35 pairs higher). On I-30s at 80%, CA vs. NoP2 off-blink RRMSE
  was non-significant (0.0487 vs. 0.0523, CA lower in 11/35 pairs, Holm p = 1.0;
  see [paired_controller_ablation_tests.csv](../results/independent_core/paired_controller_ablation_tests.csv)),
  whereas NoP2 loses 147 matched natural events and −34.8 pp at K = 12. At 10 s
  CA reached 74.99%, below the 80% target. Because frozen TCN (69.7%) and
  continuous-block STMS (72.8%) missed 80% natively, strictly matched 70%
  results are tabulated in
  [i30s_matched70_90_summary.csv](../results/independent_core/i30s_matched70_90_summary.csv)
  and
  [recent_baselines_2024_2025/i30s_matched70_90_summary.csv](../results/recent_baselines_2024_2025/i30s_matched70_90_summary.csv)
  (CA 0.0426 vs. TCN 0.0791, −46.1%, Holm p = 1.8e-4; vs. STMS 0.3906, −89.1%,
  Holm p = 4.7e-10). See the
  [paired tests](../results/independent_core/i30s_paired_tests.csv).
- At native strength, 194/214 CA controls and 190/214 A0 controls met the
  unchanged criterion. Across all 36 natural recordings at ±100 ms, CA
  produced [73 fewer unmatched and 68 fewer matched events](../results/independent_natural/inat_ca_tradeoff.csv).
  Pooled precision increased from 0.860 to 0.889 and pooled F1 fell from
  0.754 to 0.747. Participant-level tests use separate subject means.
  The [QC subset](../results/independent_natural/inat_ca_roc_summary.csv)
  (n = 34) had AUROC 0.864 (all 36 subjects: AUROC 0.764). Both the 6-bin
  reliability grid ([inat_ca_reliability_bins.csv](../results/independent_natural/inat_ca_reliability_bins.csv),
  strictly monotonic) and the locked controller-decision strata
  ([inat_ca_lock_bins.csv](../results/independent_natural/inat_ca_lock_bins.csv),
  83.3% / 82.8% plateau inside overlapping 95% CIs) are included. VEOG peaks
  are proxy events and the score ranks reliability.
- Disjoint target Fz RMSE was 16.13 µV for input, 10.72 for A0 and 11.21
  for CA. The [ablation tables](../results/stratified_ablation/) separate
  the archived and independent designs by count, shape consistency and
  strength. Each has its own interaction contrasts and Holm families.

## Comparators and limits

The [2023–2025 extension](../results/recent_baselines_2024_2025/) separates
Gao et al.'s original FBLPF-ABOW from a polarity-symmetric sensitivity run.
The STMS implementation uses ten external EEGdenoiseNet EOG templates and
the lowest-RMS 1 s reference. JSEN25-Ref uses a known clean reference and
is an oracle sensitivity only. The main tables distinguish the three-seed
TCN waveform mean, VME-DWT L4, author MATLAB VME-DWT, MCA and FBSE-EWT-LPATV.
The MATLAB routine returned 1,800 of 2,000 samples at 10 s and was excluded
there. Single-core timings apply to the measured implementations and hardware.

The feasibility audit found no exact copy in the new panels, but two short
intervals (0.79 and 0.63 s) correlated strongly with Klados row 87.
Cross-dataset identity independence remains unverified. I-Nat, I-ERP, and
paired ocular donors share 34 of 36 ds003490 recordings (all 36 between I-Nat
and I-ERP, with two low-QC VEOG donors replaced for paired synthesis). BIDS
lists VEOG units as `n/a` and the physical gain is unknown. Interpret VEOG in
nominal EEGLAB units and avoid absolute voltage claims for that channel.

## File integrity

Each results directory has a local `SHA256SUMS.sha256` for the released
subset. Run `sha256sum -c SHA256SUMS.sha256` inside each directory, including
both ablation subdirectories. In `figures/` use `sha256sum -c REVISION.sha256`.
The CSV, JSON and PDF bytes match the source manifests. The extension
Markdown uses repository LF line endings. The original figure audit also
lists private working files excluded from this release.
