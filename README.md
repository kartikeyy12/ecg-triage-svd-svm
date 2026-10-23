# ECG triage report generator (screening and education tool)

Mini-project for a university course on PCA, SVD and SVM. A single-lead ECG (AD8232 + ESP32, 5-30 min) goes in; a
one-page report comes out: heart rate (mean/min/max), HRV (SDNN, RMSSD, pNN50), signal quality, the number of beats
flagged as irregular, and the five most suspicious 10 s strips for a human to look at. Like Holter software it does
not make a medical judgement. It saves a reviewer time and it refuses to judge segments that are too noisy.

**Screening and education tool. Not a medical device. It does not provide medical advice.**

## Status (read this first)

- The AD8232 module had not arrived when this was written. **No result below comes from own hardware.** All
  recordings used for the report and the baseline are SIMULATED from MIT-BIH records (`data/sim/`, labelled
  SIMULATED in every output). The firmware compiles (`make firmware`) but was never flashed or bring-up tested.
- `make own` (validation on simulated own-style recordings, milestone M6c) is **not implemented** and was not run.
- 130 unit tests pass (`make test`).

## Quick start

```bash
source .venv/bin/activate          # Python 3.11 venv (see Makefile: make setup)
make test                           # 130 passed
make report SESSION=data/sim/mitdb100_sim                # reports/mitdb100_sim/{report.html,report.pdf,beats.csv}
make report SESSION=data/sim/mitdb100_sim REPORT_ARGS=--sample   # also copies to docs/sample_report/ (SIMULATED only)
```

`docs/sample_report/` holds one committed SIMULATED example (built from MIT-BIH record 100). `reports/` and
`data/own/` are private and gitignored. `beats.csv` starts with `#` comment lines; read it with
`pandas.read_csv(path, comment='#')`.

Recording your own data: `docs/recording_protocol.md`, `docs/firmware_flash.md`, `docs/usbipd_wsl2.md`
(logger format `t_us,adc,lo_plus,lo_minus` at 360 Hz; `tools/win_serial_logger.py` as a Windows fallback).

## How it works

1. **Preprocessing** (same for MIT-BIH and own data): median removal, 0.5 Hz high-pass, 40 Hz low-pass, 50 Hz notch,
   zero-phase filtering; per-recording amplitude normalisation. R peaks: Pan-Tompkins written from scratch.
2. **Beats**: 234 samples around each R peak plus 5 RR-interval features.
3. **SVD/PCA from scratch** (`src/ecg/svdpca.py`, NumPy SVD) used three times: beat features (2 components + 5 RR),
   the quality gate (reconstruction error against a normal-beat template), and the personal baseline.
4. **SVM** (scikit-learn SVC, RBF, class-balanced, prior-corrected probabilities): N / S / V beats. No deep learning.
   A beat is flagged when corrected P(S) + P(V) > 0.43.
5. **Quality gate**: population SVD gate plus rule checks (leads off, saturation, flatline, implausible RR).
   Artifact beats are excluded from classification and HRV and are never counted as abnormal.
6. **Personal baseline**: an SVD subspace fitted on the good beats of the first 60 s; later beats far from the
   recording's own normal are flagged. Reported as unavailable when there are fewer than 30 good beats.
7. **HRV and triage**: HR and HRV from normal-to-normal intervals only (Task Force 1996 definitions); 10 s segments
   ranked by suspicion; unreadable segments are listed, not judged. Rules: `docs/triage_and_hrv.md`.

All tunables are in `configs/default.yaml`. Splits are inter-patient (de Chazal DS1 train / DS2 test, by record).
Seed 42.

## Results (all produced by code in this repository; details in `results/results.json` and `results/tables/`)

| Item | Result |
| --- | --- |
| R-peak detection, 44 MIT-BIH records, 150 ms tolerance | Pan-Tompkins sensitivity 99.51 %, positive predictivity 98.11 %; XQRS 99.16 % / 99.26 % |
| Beats | DS1 50,555 (N 45,824, S 943, V 3,788); DS2 49,273 (N 44,218, S 1,836, V 3,219) |
| Classifier on DS2 (held-out patients), sensitivity / positive predictivity | N 0.973 / 0.964; S 0.143 / 0.255; V 0.939 / 0.839; macro-F1 0.679 |
| Abnormal-beat flag on DS2 | sensitivity 0.705, positive predictivity 0.715, specificity 0.968; about 129 false flags per hour |
| Same model, DS1 out-of-fold | macro-F1 0.666 (0.677 +- 0.011 over 2 repeats) |
| Quality gate (chosen on DS1 only) | N template, k = 30, threshold 0.633; finds 36.2 % of distorted beats (baseline wander 8 %, electrode motion 19 %, muscle 72 %); false-rejects 5.4 % of real S/V beats |
| Personal baseline (tuned on 4 SIMULATED recordings) | k = 5, n_mahal = 5, margin 3.0; 0.68 % false flags (8 of 1,178 normal beats, 30 per hour); injected-ectopy sensitivity 0.969 |
| Sample report (SIMULATED record 100) | mean HR 74.2 bpm, SDNN 25.5 ms, RMSSD 26.1 ms, pNN50 3.8 %, 350 NN intervals |

DS2 numbers are descriptive: DS2 was looked at twice for the classifier (first run, final model) and once for noise
robustness. No choice was made because it helped DS2. The first run's numbers are kept in `results/results.json`
(`m4_train_first_run`).

## Limitations (also in every report)

- **No real-hardware validation.** Everything here is MIT-BIH data or simulations of it.
- **S (supraventricular) beats are found poorly** (DS2 sensitivity 0.143). One DS2 record (232) holds most of the S
  beats, so S figures are fragile. The flag is mostly driven by V beats.
- **Electrode-motion noise** at moderate levels is not caught per beat (noise test: `results/tables/m5b_noise_robustness.csv`).
- The noise test cuts beats at annotated R positions: **R-peak detection under noise was not tested.**
- Record-level normalisation assumes stable electrode placement for the whole recording.
- The personal baseline was tuned on four short, all-normal SIMULATED recordings with injected V beats (easy
  targets); subtle S-type deviations were not tested. Its numbers are on tuning data and optimistic. The SVM was
  trained on those DS1 records, so any SVM number on DS1 simulations is in-sample.
- **Edge guard**: beats within 2 s of unusable signal (leads off, gaps) are distorted by filter edge effects; their
  baseline flags are ignored (`src/ecg/edge.py`). Seen on three simulated recordings. The first and last seconds of
  a recording are not guarded. The baseline tuning was done without the guard.
- A zero-phase filter can make the beat before an ectopic beat deviate; this was seen on synthetic data and is not
  measured on real data.
- Segment readability has an extra rule (at least 70 % usable samples) beyond the original spec, because beat counts
  alone miss a long leads-off stretch inside a segment.
- The DS1/DS2 split was checked only against the abstract of de Chazal et al. 2004 (two sets of about 50,000 beats
  from 22 recordings each); the record lists were not checked against the paper itself.

## Repository layout

`src/ecg/` library (preprocessing, `qrs.py`, `svdpca.py`, `quality.py`, `baseline.py`, `analysis.py`, `hrv.py`,
`triage.py`, `edge.py`, `report.py`, `modelcard.py`) | `scripts/` one script per experiment | `tests/` | `configs/default.yaml`
| `results/` (`results.json` is written only by `ecg.results.update_results`; `tables/`; `figures/`) | `docs/` |
`firmware/ecg_logger` | `tools/` | `report_assets/report_notes.md` (map of results to the report sections).

Make targets: `setup data features train ablation noise own report test firmware sim rpeaks quality tune quality5 edge5
tunebase`. `make data` downloads PhysioNet data (slow); do not rerun it needlessly.

## Data and licences

MIT-BIH Arrhythmia Database and MIT-BIH Noise Stress Test Database (PhysioNet, ODC Attribution v1.0); see `docs/licences/`
and `docs/data_notes.md`. Cite Moody & Mark 2001 and Goldberger et al. 2000 when using them.
