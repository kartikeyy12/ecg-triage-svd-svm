# HRV, triage and edge-guard rules

Screening and education tool. Not a medical device. These are the exact rules implemented in `src/ecg/hrv.py`,
`src/ecg/triage.py` and `src/ecg/edge.py`.

## Normal-to-normal (NN) intervals and HRV

An NN interval is the time between two consecutive detected beats (beat index difference 1) when both beats are good
(passed the quality gate), both are classified N by the SVM, neither is flagged (SVM or personal baseline), and the
interval is between 0.25 s and 3.0 s. An excluded beat breaks the chain: intervals touching it are dropped and
successive differences are never computed across the gap. Beats the SVM did not judge (first/last beat, RR spanning
unusable samples) are not used.

Definitions follow the Task Force of the ESC and NASPE (1996):

- mean HR = 60 / mean(NN); SDNN = sample standard deviation of NN (ms)
- RMSSD = square root of the mean squared successive NN differences (ms)
- pNN50 = percentage of successive differences with |d| > 50 ms (a difference of exactly 50 ms does not count)
- fewer than 30 NN intervals: nothing is computed and the report says so

Min/max HR are not single-interval extremes (one missed beat would dominate). NN intervals are grouped into 30 s
windows by start time; a window counts if it holds at least 10 NN intervals; its HR is 60 / mean(NN in window); min and
max are taken over those windows.

Checked against an independent plain-Python loop on a SIMULATED recording (`mitdb100_sim`): n_nn 350, HR 74.193,
SDNN 25.451, RMSSD 26.075, pNN50 3.79 matched exactly. This checks the implementation, not the definitions.

## Triage ranking of 10 s segments

suspicion = (sum over good beats of max(P(S)+P(V), baseline flag) + w x CV(RR)) x quality

- CV(RR): standard deviation / mean of intervals between consecutive good beats in the segment (needs at least 2)
- w = 5.0 (`triage.rr_irregularity_weight`), chosen by rule, not tuned on any data: an RR coefficient of variation of
  0.2 counts like one fully flagged beat (w = 1 / 0.2)
- quality = good-beat fraction x usable-sample coverage of the segment
- unreadable segments (fewer than 3 beats, or under 70 % good beats, or under 70 % usable samples) are never ranked
- segments are fixed 10 s bins, so the top 5 never overlap; the top 5 readable segments are always shown and the
  reason column says "no flagged beats" when nothing was flagged

## Edge guard

Beats within 2.0 s (`baseline.edge_guard_s`) of unusable samples have their personal-baseline flag ignored; the beat
stays in the table with `near_unusable = True`. SVM flags are untouched. Reason: on SIMULATED recordings, normal-looking
beats 0.4 to 1.5 s before a leads-off stretch or a short raw gap had baseline deviations of 12 to 52 while the SVM
probability of abnormal was about 0.0002 to 0.0007, and they became the top-ranked strips (records 100, 112, 122). The
2 s value is physical reasoning (about 6 time constants of the 0.5 Hz high-pass), not tuned on DS2. Not handled: the
first and last seconds of a recording.
