# Vibration Trend Classification and Onset Estimation

[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/emasinves0-commits/vibration-trend-classification/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/emasinves0-commits/vibration-trend-classification/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Single-file Python 3.13 stdlib program (`main.py`, no dependencies) for the
[make.fun bounty](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08):
read an irregularly sampled vibration series, classify its trend
(`sustained_rise` / `step_stable` / `spike_recovery` / `no_change` /
`insufficient_data`) and estimate the onset of any change.

Run: `MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py`.
Each `<id>.in` (one JSON line: `{"timestamps": [...], "values": [...]}`)
produces `<id>.out` (`{"label": ..., "onset_time": ...}`).

Method: exclude low inactive (floor) readings, drop isolated glitches,
fit flat / linear / step / slope-change models by prefix sums and pick by
BIC, detect spikes as sustained elevated runs that later recover, refine
the onset by walking back to the first sustained departure from baseline,
and enforce the brief's confirmation rules (including rule C).

Verified: 8/8 public dev examples pass the kit's reference checker, and
15/15 synthetic stress cases (steps across gaps, two-stage rises, rule C
tails, transients, recurring levels, sparse/noisy series, spikes with
gaps, small steps, floor blocks, step-downs) pass the same checker.
Deterministic: two runs write byte-identical output. A 24k-reading series
classifies in ~0.15 s (cap 1.2 s).
