# CESS-BLR, CESS-BLR-AT and CESS-BLR-CA

Official code and verified result tables for the submission to *IEEE Sensors
Journal*.

**Support-Restricted Blink Correction in Single-Channel EEG Sensors**

Yuyang Xian and Ke Li  
Department of Biomedical Engineering, Institute of Intelligent Medical
Engineering, School of Control Science and Engineering, Shandong University,
Jinan 250061, China (correspondence: kli@sdu.edu.cn)

---

## What is released

- **CESS-BLR** (`cess_blr.strict_local_clean`): a fixed-parameter,
  training-free single-channel EEG blink estimator. It learns a blink shape
  from the other events in the same recording, fits a 0–12 Hz ridge model,
  predicts the local background from unmasked flanks, and writes only inside an
  explicit support. Samples outside the support are returned bitwise unchanged.
- **CESS-BLR-AT** (`cess_blr_at.strict_local_at_clean`): an adaptive
  half-height write boundary with an opposite-polarity tail gate.
- **CESS-BLR-CA** (`cess_blr_ca.confidence_adaptive_clean`) uses event
  reliability to retain, scale or defer the frozen fit's correction. The
  default Guard policy can only shrink its write mask. The
  [specification](docs/CONFIDENCE_ADAPTIVE_SPEC.md) defines all nine policies.
- **Event-level confidence assessment** (`experiments/confidence_assessment/`):
  a post-estimation ranking score derived from the frozen estimator's event
  diagnostics, with its validated evidence. The score is **not** used inside
  CESS-BLR / CESS-BLR-AT.
- **Matched-attenuation evaluation** (`cess_blr/equal_attenuation.py`): a
  protocol that compares cleaners at a matched blink attenuation instead of at
  their native suppression strength.

**v1.3.0-jsen** adds the optional CA controller and the
[independent evaluation](docs/INDEPENDENT_VALIDATION.md). The submitted
estimator and AT implementation remain frozen at `v1.2.0-jsen` (`4cd07fb`).
The CLI still defaults to `strict-local`.

## Independent evaluation in v1.3.0

On 35 EEGMAT × ds003490 pairs at 30 s and approximately 80% attenuation,
CA reduced mean off-blink RRMSE from 0.0892 to 0.0487 (−45.4%, Holm p = 0.0035)
and 74.1% below polarity-symmetric FBLPF-ABOW (0.1882), while whole-record RRMSE
was 0.4150 vs. 0.3934 (p = 1.0) and LF peak error rose by 3.68 uV. At 10 s CA
attenuated 75.0% natively (missing 80%). Because frozen TCN (69.7%) and
continuous-block STMS (72.8%) missed 80% natively, a strictly matched 70%
comparison on I-30s verified 46.1% lower off-blink RRMSE than TCN (0.0426 vs.
0.0791, Holm p = 1.8e-4) and 89.1% lower than STMS (0.3906, Holm p = 4.7e-10).
On unseen natural ds003490 recordings, the locked score reached AUROC 0.864 on
QC-valid subjects (n = 34; 0.764 across all 36). See the
[protocol and limitations](docs/INDEPENDENT_VALIDATION.md) before comparing
methods or interpreting event matches.

[Core comparisons](figures/Fig_R1_Independent_Core_v2.pdf) ·
[Confidence and correction](figures/Fig_R2_Confidence_Adaptive.pdf) ·
[Stratified ablation](figures/Fig_R3_Stratified_Ablation.pdf)

## Submitted v1.2.0 results at a glance

| Evaluation | CESS-BLR-AT | CESS-BLR | Key reference |
| --- | --- | --- | --- |
| 80% equal-attenuation off-blink RRMSE (Klados–Bamidis, n = 150) | 0.0025 | 0.0211 | TCN 0.0648; VME-DWT 0.0530 |
| Clean controls untouched (150 + 100 + 108) | 356 / 358 (99.4%) | 356 / 358 (99.4%) | TCN / MCA / FBSE: 0 / 358 |
| Controlled mixtures, whole-record RRMSE_t (protocol 1A, n = 100) | 0.1716 | 0.1726 | TCN S1 2-s 0.2057 |
| External pulse transfer, RRMSE_t (EEGMMIDB, n = 109) | 0.3915 | 0.3961 | TCN S1 2-s 0.5735 |
| 3-Hz perturbation boundary jitter, p95 (applied_max_ms) | 150.0 ms | 485.0 ms | Video-IO mean of per-record max jumps 2.23 vs 11.99 uV |
| Video-annotated blink localization (EEG-EyeBlinks, 1,372 natural) | 0.915 | 0.915 | VME-DWT L4 F1 0.847 |
| Event-level score discrimination (natural, ch.1; post-hoc Q) | — | AUROC 0.953, AUPRC 0.991 | — |
| Disjoint Task-P3 Fz target RMSE (22 participants) | 7.16 uV | 7.00 uV | raw 13.59 uV |
| Single-core 30-s @ 256-Hz block (offline) | 23.9 ms | 20.9 ms | TCN S1 123.1 ms |

Values are means over the stated units; curated tables are in `results/`.
The timing values come from two different protocols: 20.86 ms is a 100-call
pinned core run, 23.91 ms is the 105-call interleaved AT run. See
`docs/RUNTIME_AND_LATENCY.md` before quoting a real-time factor.

## Quick start

```bash
pip install -r requirements.txt
pip install -r requirements-analysis.txt   # optional: the confidence figure
# optional editable install: pip install -e .
```

```python
import numpy as np
from cess_blr import (
    CausalSlidingBufferATCleaner,
    confidence_adaptive_clean,
    confidence_adaptive_variants,
    cross_calibrate_equal_attenuation,
    overlap_add_at_clean,
    overlap_add_ca_clean,
    overlap_add_clean,
    streaming_at_clean,
    streaming_ca_clean,
    streaming_clean,
    strict_local_at_clean,
    strict_local_clean,
)

cleaned_at, diag_at = strict_local_at_clean(x, fs=256.0)
cleaned, diag = strict_local_clean(x, fs=256.0)
cleaned_ca, diag_ca = confidence_adaptive_clean(x, fs=256.0)
audit = diag_ca["audit"]  # Includes deferred events, scores, gains and actions
variants = confidence_adaptive_variants(x, fs=256.0)  # A0 through Guard

# Long record: 30-s blocks, 4-s raised-cosine overlap
cleaned_long = overlap_add_at_clean(x_long, fs=200.0, window_s=30.0, overlap_s=4.0)
ca_long = overlap_add_ca_clean(x_long, fs=200.0)

# Causal delayed-commit streaming
cleaned_stream, step_ms = streaming_at_clean(
    x_long, fs=200.0, buffer_s=30.0, hop_s=2.0, lookahead_s=2.0
)
ca_stream, ca_step_ms = streaming_ca_clean(x_long, fs=200.0)
```

Command line and tests:

```bash
python -B -m unittest discover -s tests -p "test_standalone*.py" -v
python -B clean_signal.py input.npy cleaned_at.npy --fs 256 --method strict-local-at
python -B clean_signal.py input.npy cleaned_core.npy --fs 256 --method strict-local
python -B clean_signal.py input.npy cleaned_ca.npy --fs 256 --method confidence-adaptive
python -B clean_signal.py input.npy cleaned_ca_long.npy --fs 200 --method confidence-adaptive-ola
```

For CA, blocks up to 3 s bypass scoring and retain the short-block output.
Inputs shorter than 16 samples pass through unchanged. The optional Klados
regression reads only ten training rows from `CESS_BLR_KLADOS_MIXED` or
`../databasic/blinkeeg/mixed.npy`. It skips when the file is absent.
All synthetic tests run without external data.

Re-analysis of the event-level confidence evidence (no raw EEG required):

```bash
python -B -X utf8 experiments/confidence_assessment/run_confidence_assessment.py
python -B -X utf8 experiments/confidence_assessment/summarize_confidence.py
python -B -X utf8 experiments/confidence_assessment/verify_event_reliability.py
```

## Repository layout

```
cess_blr/            core estimator, equal-attenuation module, experimental CESS variants
cess_blr_at/         adaptive half-height write boundary (CESS-BLR-AT)
cess_blr_ca/         confidence-adaptive controller (CESS-BLR-CA)
clean_signal.py      command-line cleaner
experiments/
  confidence_assessment/   event-level reliability code + re-analysis
  ablation/                targeted ablation A0-A9
  matched_attenuation/     matched-attenuation tables
  external_validation/     external cohort tables
  downstream_erp/          Task-P3 ERP tables
  runtime/                 runtime and streaming tables
  sensitivity/             sensitivity summaries
  data_split/              300-epoch split and overlap audit
configs/             frozen JSON configurations
results/             curated verified result tables
figures/             selected publication figures and the confidence figure
docs/                implementation, confidence, data/licences, runtime
tests/               standalone unit and property tests
```

## Reproduction status

- The estimator package, CLI, standalone tests, confidence re-analysis,
  ablation table recomputation and 300-epoch split audit are reproducible from
  this repository (raw public data and the author's data archive are still
  required for the split audit and a full rerun).
- The multi-cohort evaluation harness used for the archived comparison tables is
  not part of this public release; the curated tables in `results/` are its
  verified outputs.
- The 300 semi-simulated epochs are a **random segment-level 150/150 split**,
  not a subject-level split. A bidirectional audit found 23 exact overlapping
  pairs, 12 of which cross the development/validation boundary (11 of 150
  validation epochs; 15 validation epochs in any overlap pair). Excluding all
  11 cross-split epochs or all 15 overlapping epochs preserves the off-blink
  RRMSE reduction over TCN (65.6% and 65.2%, vs. 67.4% on all 150 epochs).
  See `docs/DATA_SPLIT_AUDIT.md`.
- The [original confidence analysis](docs/CONFIDENCE_ASSESSMENT.md) ranks
  events after fitting. Only the optional CA controller uses this ranking
  to adjust the subtraction. The score is uncalibrated.
- The three-contribution framing (confidence assessment; controlled artifact
  subtraction; matched-attenuation fidelity) is the submitted narrative over the
  same frozen estimator.

## Data and ethics

All data are public and de-identified; no new human data were collected. The
datasets, licenses and citations are listed in
`docs/DATA_SOURCES_AND_LICENSES.md`. Raw and derived EEG waveforms are not
redistributed. The authors should confirm the institutional ethics-exemption
status for secondary analysis of public data; no new approval number or
exemption ID is claimed here.

## License and citation

Code and result tables: MIT License (`LICENSE`). The MIT license does not
override the licenses of the original datasets. Citation metadata is in
`CITATION.cff`.

Repository: `https://github.com/Goodenough886/CESS-BLR`  
Release tag: `v1.3.0-jsen` (prior core submission tag `v1.2.0-jsen` retained in git history)
