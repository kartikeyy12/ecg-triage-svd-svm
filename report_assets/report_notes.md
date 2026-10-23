# Report notes: where each result belongs in the 7 report sections

Screening and education tool; every statement below is about MIT-BIH data or SIMULATED recordings, never own hardware.
Numbers were printed from `results/results.json` during development. Numbers marked **[confirm]** come from the project
summary, not from output I saw printed: check them in the named table before they go into the report (list at the end).
File names are by name; open a CSV to check its columns before quoting it.

DS2 discipline (say it in the report): DS2 was evaluated twice for the classifier (first run, final model) and once for
noise robustness. All choices were made on DS1 (grouped cross-validation) or on simulated recordings; DS2 numbers are
descriptive. The first-run numbers are kept (`m4_train_first_run`): macro-F1 0.703, flag sensitivity 0.721 / positive
predictivity 0.613 versus 0.679 and 0.705 / 0.715 for the final model.

## 1. Introduction to PCA, SVD and SVM
- SVD: A = U S V^T. For a centred beat matrix (beats x 234 samples) the right singular vectors are the principal axes;
  explained variance is s_i^2 / (n - 1). Implemented from scratch on NumPy SVD: `src/ecg/svdpca.py` (`SVDPCA`: fit,
  transform, inverse_transform, reconstruction_error; `TruncatedSVDNP` without centring).
- The same tool is used three ways: 2-D beat features (+ 5 RR features), reconstruction error as a quality score,
  and a per-recording subspace (personal baseline).
- SVM: maximum-margin classifier, RBF kernel (C, gamma), class-balanced; probabilities by Platt scaling, then corrected
  for class priors because the training subsample (N 5,500, S 943, V 3,788) is not the real mix (weights N 1.686,
  S 0.2024, V 0.2024).
- Figures: `results/figures/quality_svd_spectrum.png`, `results/figures/quality_reconstruction_examples.png`.

## 2. Problem statement
- Goal: Holter-style triage of a 5-30 min single-lead recording from an AD8232 + ESP32: HR, HRV, quality, flagged beats,
  five suspicious strips, honest refusal on noisy segments. Not a medical device, no medical judgement.
- Constraints: SVD/PCA + SVM only (no deep learning), inter-patient splits, public data for evaluation.
- Data: MIT-BIH Arrhythmia DB (360 Hz, MLII; paced records 102, 104, 107, 217 excluded), de Chazal split DS1 (train, 22
  records) and DS2 (test, 22 records); AAMI classes N / S / V; F and Q dropped and counted (DS1 415 and 8, DS2 388 and
  7). MIT-BIH Noise Stress Test DB (bw, em, ma). Beats: DS1 50,555 (N 45,824, S 943, V 3,788), DS2 49,273 (N 44,218,
  S 1,836, V 3,219).
- Tables: `results/tables/dataset_counts.csv`, `results/tables/mitdb_aami_counts_by_split.csv`, `results/tables/mitdb_records.csv`,
  `results/tables/mitdb_symbol_counts_by_record.csv`, `results/tables/nstdb_records.csv`.

## 3. Implementation details
| Stage | Module | Key points |
| --- | --- | --- |
| Preprocessing | `src/ecg/preprocess.py` | median removal, 0.5 Hz HP, 40 Hz LP, 50 Hz notch, zero-phase `sosfiltfilt`, normalise by median R |
| Front end | `src/ecg/frontend.py` | usable-sample mask; runs shorter than 5 s are not processed |
| R peaks | `src/ecg/qrs.py` | Pan-Tompkins from scratch; checked against annotations |
| Beats, features | `src/ecg/beats.py`, `src/ecg/features.py` | 90 samples before + 144 after R; RR features: rr_prev, rr_next, local_mean, ratio_prev, ratio_next |
| Classifier | `src/ecg/modeling.py`, `src/ecg/tuning.py` | record-median-beat removal, SVD-PCA n = 2 + 5 RR, StandardScaler, SVC RBF C = 4, gamma = 2.0/7, balanced, prior-corrected, threshold 0.43 |
| Quality gate | `src/ecg/quality.py`, `src/ecg/gate_tuning.py` | N template, k = 30, abs score, threshold 0.633, plus rule checks |
| Personal baseline | `src/ecg/baseline.py` | cross-fitted calibration on first 60 s; robust z of reconstruction error and Mahalanobis distance; t_base = max(3.0, 3.0 x 99th percentile) |
| Analysis | `src/ecg/analysis.py` | beat table, flags (SVM and/or baseline), 10 s segments and readability |
| HRV, triage, edge guard | `src/ecg/hrv.py`, `src/ecg/triage.py`, `src/ecg/edge.py` | rules in `docs/triage_and_hrv.md` |
| Report | `src/ecg/report.py`, `src/ecg/modelcard.py`, `scripts/make_report.py` | HTML + PDF + beats.csv; model card read from `results/results.json` |
- Simulated recordings (`scripts/simulate_recording.py`): ADC = 2048 + 124 x mV + noise, timestamp jitter, dropped samples,
  a 400 ms gap at 120 s and 1.5 s leads-off at 200 s. Always labelled SIMULATED.
- Hardware (not yet used): AD8232 3V3/GND, OUTPUT to GPIO34, LO+ to GPIO32, LO- to GPIO33, battery power; firmware
  `firmware/ecg_logger` at 360 Hz (`docs/firmware_flash.md`, `docs/usbipd_wsl2.md`, `docs/recording_protocol.md`).
- Figures: `results/figures/pan_tompkins_stages_100.png`, `results/figures/mitdb100_sim_raw.png`.

## 4. Python programming
- Library in `src/ecg/`, one script per experiment in `scripts/`, everything configurable in `configs/default.yaml`
  (config hash stored in the model bundle `models/ecg_pipeline.joblib`). Seed 42. `results/results.json` has a single
  writer, `ecg.results.update_results`, so every reported number comes from code that ran.
- Leakage control: splits by record (`balanced_group_folds`), model selection on DS1 only; `--quick` modes never touch DS2.
- Tests: 130 passing (`make test`): datasets, SVD-PCA, recording, front end, quality, tuning, final model, gate tuning, noise
  evaluation, baseline, analysis, HRV (exact expected values), triage, edge guard, report, model card.
- Libraries: NumPy 2.4.6, SciPy 1.17.1, pandas 3.0.6, scikit-learn 1.9.1, wfdb 4.3.1, PyWavelets 1.9.0, Matplotlib (Agg).
- Make targets: `setup data features train ablation noise own report test firmware sim rpeaks quality tune quality5 edge5
  tunebase` (`own` is not implemented).

## 5. Results and discussion
**5.1 R-peak detection** (`results/tables/rpeak_validation.csv`, `results/figures/rpeak_validation.png`): 44 records, about
100,700 reference beats, 150 ms tolerance: Pan-Tompkins sensitivity 0.9951, positive predictivity 0.9811, mean absolute
timing error 4.4 ms; XQRS 0.9916 / 0.9926.

**5.2 Feature ablation** (`results/tables/ablation.csv`, `results/tables/ablation_plain.csv`, figures `ablation_macro_f1.png`,
`ablation_macro_f1_plain.png`): 76 configurations, with and without record-median-beat removal. Findings **[confirm]**: removing
the record median beat helps almost everywhere (PCA 2 + RR macro-F1 0.620 to 0.721 on DS1, 0.549 to 0.717 on DS2); RR features add
about 0.18 F1 at 2 components; truncated SVD about equals PCA; wavelet band powers do not help.

**5.3 Classifier** (`results/tables/final_per_class.csv`, `results/tables/confusion_ds1_oof.csv`, `results/tables/confusion_ds2.csv`,
`results/figures/confusion_matrices.png`, per-record tables `per_record_ds1_oof.csv`, `per_record_ds2.csv`):
| Class | DS1 out-of-fold Se / +P | DS2 Se / +P |
| --- | --- | --- |
| N | 0.962 / 0.972 | 0.973 / 0.964 |
| S | 0.256 / 0.247 | 0.143 / 0.255 |
| V | 0.826 / 0.737 | 0.939 / 0.839 |
Macro-F1: DS1 0.666 (0.677 +- 0.011 over 2 repeats), DS2 0.679. Discussion: S is the weak class; one DS2 record (232) holds most S
beats **[confirm: S found 72 of 1,381 with corrected probabilities versus 772 with plain `predict()`]**. Plain `predict()` gives
DS2 macro-F1 0.717 (S 0.600 / 0.294, V 0.950 / 0.702) but trades N sensitivity (0.917) and many more false flags; the prior
correction was kept because the choice was made on DS1. Hyperparameter evidence: `svm_hyperparam_search.csv`, `linear_c_search.csv`,
`tune_ds1_grid_edge.csv`, `tune_ds1_prior_edge.csv`, figures `tune_ds1.png`, `tune_ds1_edge.png`, `train_tuning.png`. DS1-only re-tune winner:
PCA 2 components, C = 4, gamma multiplier 2, criterion average precision on S and V (0.529 +- 0.035).

**5.4 Abnormal-beat flag** (`results/tables/flag_threshold_sweep_ds1_oof.csv`, `results/figures/flag_threshold.png`): threshold 0.43 chosen on
DS1 out-of-fold. DS2: sensitivity 0.705, positive predictivity 0.715, specificity 0.968; true flags 3,562, false flags 1,418
(about 129 per hour over 11.03 h), missed 1,493. DS1 out-of-fold: sensitivity 0.769, positive predictivity 0.654. Mostly V-driven.
False alarms concentrate in a few records **[confirm: 212, 219, 222, 202, 221, 210, 105]** (`per_record_ds2.csv`).

**5.5 Quality gate** (`results/tables/quality_*.csv`, `results/tables/m5_*.csv`, figures `quality_roc_and_rejection.png`,
`m5_distortion_and_gate.png`): first gate (M3, N template k = 20, relative score) was replaced after labelling distortion directly
(tau 0.35, DS1 only): N template, k = 30, abs score, threshold 0.633, clean false-reject budget 2 %. It finds 36.2 % of distorted
beats (baseline wander 7.8 %, electrode motion 18.7 %, muscle 72.1 %) and false-rejects 5.4 % of real S/V beats. Negative result:
an extra window-edge rule raised the objective only from 0.3081 to 0.3092 while raising S/V false rejection to 8.1 %, so it was not
adopted (`m5_edge_rule_search.csv`). The gate was swapped into the bundle without retraining the SVM.

**5.6 Noise robustness** (DS2, 11.033950617283947 h, SNR 24 to -6 dB, noise types bw / em / ma, each with the quality gate off and on;
`results/tables/m5b_noise_robustness.csv`, `results/figures/m5b_noise_robustness.png`). All numbers below are read from that table.
Overall sensitivity counts abnormal beats rejected by the gate as missed.
- Clean data: the gate rejects 1.1 % of beats (N 0.8 %, S 2.2 %, V 4.6 %);
  overall flag sensitivity 0.705 to 0.674 (3,407 of 5,055); false flags 1,418 to 1,393;
  0.9 % of segments unreadable.
- Baseline wander: harmless; at -6 dB the gate rejects 1.9 % of beats and 1.7 % of segments are unreadable;
  false flags without the gate 1,491 versus 1,418 clean.
- Electrode motion: at 12 dB 1,420 false flags without the gate (clean 1,418); at 6 dB 2,101 without the gate (190 per hour, 1.5x clean, positive predictivity 0.633) and 2,003 with it (182 per hour), the gate rejecting 1.8 % of beats with 1.5 % of segments unreadable; at 0 dB 5,455 without the gate (494 per hour, 3.8x clean, positive predictivity 0.409) and 4,461 with it (404 per hour), the gate rejecting 8.7 % of beats with 9.3 % of segments unreadable; at -6 dB 11,847 without the gate (1074 per hour, 8.4x clean, positive predictivity 0.253) and 6,325 with it (573 per hour), the gate rejecting 35.5 % of beats with 51.0 % of segments unreadable.
- Muscle noise: at 6 dB the gate rejects 14.1 % of beats, 16.7 % of segments are unreadable and overall sensitivity is 0.539 (2,726 of 5,055); at 0 dB the gate rejects 38.4 % of beats, 61.2 % of segments are unreadable and overall sensitivity is 0.380 (1,919 of 5,055); at -6 dB the gate rejects 58.4 % of beats, 83.3 % of segments are unreadable and overall sensitivity is 0.248 (1,252 of 5,055).
Weakness: moderate electrode motion is only partly caught per beat: at -6 dB the gate cuts false flags from 11,847 to 6,325
but they remain 4.5x the clean count. Beats were cut at annotated R positions, so R-peak detection under noise was not tested.

**5.7 Personal baseline** (`results/tune_baseline.json`, `results/tables/m6_baseline_tune_grid.csv`): tuned on SIMULATED DS1 records
101, 112, 115, 122 (300 s each), injecting 5 % V beats from other DS1 records, 5 repetitions, 12 parameter sets; rule: highest
sensitivity among sets with self false-flag rate under 1 %. Chosen k = 5, n_mahal = 5, margin 3.0, percentile 99, floor 3.0:
8 false flags in 1,178 normal beats (0.68 %, 30 per hour), sensitivity 0.969 overall (1.0 of the beats the gate let through; 9 of 290
injected beats were gate-rejected and counted as missed). Caveats: four short all-normal recordings, easy V targets, sensitivity
saturates for margin 2 or less so the false-flag budget decided, margin 3.0 is at the grid edge, numbers are on tuning data.
Edge guard finding: beats 0.4 to 1.5 s before a leads-off stretch or a short raw gap (records 100, 112, 122) had deviations 12 to 52
with SVM probability about 0.0002 to 0.0007 and had become the top-ranked strip; flags within 2 s of unusable signal are now ignored
(`docs/triage_and_hrv.md`). Baseline flags: record 100 3 to 1, 112 1 to 0, 122 5 to 3, 101 and 115 unchanged.

**5.8 HRV, triage and the report** (`docs/sample_report/report.html`, `docs/sample_report/report.pdf`, SIMULATED record 100): mean HR 74.2 bpm,
SDNN 25.5 ms, RMSSD 26.1 ms, pNN50 3.8 %, 350 NN intervals of 367 possible; HRV matched an independent loop exactly. Show one report
page as a figure.

**5.9 Not done:** real-hardware recordings and firmware bring-up, `make own` (M6c), R-peak detection under noise, live view, extra
datasets.

## 6. Conclusion
- Delivered a complete pipeline from raw samples to a one-page report, with SVD/PCA used three ways and an SVM classifier, evaluated
  inter-patient: N and V are handled well (DS2 sensitivity 0.973 and 0.939), S is weak (0.143).
- The quality gate and the personal baseline matter as much as accuracy: unreadable segments are refused, not judged. The gate
  is modest (36 % of distorted beats) and electrode motion is its weak point.
- Limits: no own-hardware data, baseline tuned on tiny simulated data, DS2 looked at more than once.
- Future work: record with the AD8232 and validate on real data; improve S detection and per-record calibration; test R-peak
  detection under noise; a larger baseline validation (`make own`).

## 7. References (each checked against a publisher, PubMed, PhysioNet or repository page)
1. J. Pan and W. J. Tompkins, "A real-time QRS detection algorithm," IEEE Trans. Biomed. Eng., vol. BME-32, no. 3, pp. 230-236, 1985, doi:10.1109/TBME.1985.325532.
2. P. de Chazal, M. O'Dwyer and R. B. Reilly, "Automatic classification of heartbeats using ECG morphology and heartbeat interval features," IEEE Trans. Biomed. Eng., vol. 51, no. 7, pp. 1196-1206, 2004.
3. G. B. Moody and R. G. Mark, "The impact of the MIT-BIH Arrhythmia Database," IEEE Eng. Med. Biol. Mag., vol. 20, no. 3, pp. 45-50, 2001, doi:10.1109/51.932724.
4. A. L. Goldberger et al., "PhysioBank, PhysioToolkit, and PhysioNet," Circulation, vol. 101, no. 23, e215 (2000), doi:10.1161/01.CIR.101.23.e215 (page range e215-e220 not verified).
5. Task Force of the European Society of Cardiology and the North American Society of Pacing and Electrophysiology, "Heart rate variability: standards of measurement, physiological interpretation and clinical use," Circulation, vol. 93, no. 5, pp. 1043-1065, 1996, doi:10.1161/01.CIR.93.5.1043.
6. G. B. Moody, W. E. Muldrow and R. G. Mark, "A noise stress test for arrhythmia detectors," Computers in Cardiology, vol. 11, pp. 381-384, 1984 (citation as given by PhysioNet for the MIT-BIH Noise Stress Test Database).
7. J. C. Platt, "Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods," in Advances in Large Margin Classifiers, A. J. Smola et al., Eds., MIT Press, pp. 61-74 (dated 1999 or 2000 depending on the source).
8. H.-T. Lin, C.-J. Lin and R. C. Weng, "A note on Platt's probabilistic outputs for support vector machines," Machine Learning, vol. 68, no. 3, pp. 267-276, 2007, doi:10.1007/s10994-007-5018-6.
9. ANSI/AAMI EC57:1998 (the five beat classes), as cited in reference 2; full title not verified.
10. Data: MIT-BIH Arrhythmia Database and MIT-BIH Noise Stress Test Database, PhysioNet (ODC Attribution v1.0).
Not verified and therefore not cited: the claim that scikit-learn's `SVC(probability=True)` follows reference 8 (check the scikit-learn documentation before saying so).

## Numbers to confirm before submission (from the project summary, not seen printed)
- 5.2: ablation macro-F1 values (0.620 to 0.721; 0.549 to 0.717), RR gain about 0.18 (`ablation.csv`, `ablation_plain.csv`).
- 5.3: record 232 S recall 72 vs 772 of 1,381 (`per_record_ds2.csv`, `per_record_ds2_svc_predict.csv`).
- 5.4: records with most false alarms (`per_record_ds2.csv`).
- 5.5: "false-rejects S/V about 2.5 times as often as clean normal beats" (5.4 % vs 2 %) is arithmetic on printed values.
- 5.6: nothing to confirm; every number in the section is generated from `m5b_noise_robustness.csv`.
- 5.4: that the threshold 0.43 was chosen on DS1 out-of-fold only (`flag_threshold_sweep_ds1_oof.csv`, `tune_ds1_edge.json`).
