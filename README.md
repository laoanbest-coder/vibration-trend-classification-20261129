# Vibration Trend Classification and Onset Estimation

`main.py` (Python 3.13, standard library only) reads one JSON line per `.in`
file in `MAKEFUN_INPUT_DIR` (default `/input`) with `timestamps` (elapsed
days) and `values` (vibration amplitudes), and writes
`{"label": ..., "onset_time": ...}` to the matching `.out` file in
`MAKEFUN_OUTPUT_DIR` (default `/output`).

Method (all in log space): split off low inactive-floor readings at the
largest >=5x gap below the median; apply insufficient-data rules A (<15
active readings) and B (active span <14 days); remove isolated glitches;
estimate the baseline as the upper-half median of the early windows (tracks
the high operating level when two levels interleave, median otherwise so a
restart transient cannot inflate it); detect the first window departing by
more than max(0.12, 3*sigma); refine onset with a sliding 5-reading
upper-half-median scan; classify the post-onset shape as sustained rise
(settled windows still climbing), spike with recovery (end level back
toward baseline, multi-day elevated episode), or a stable step. A clear
upward departure only at the very end with 2-5 elevated readings over
<7 days is insufficient data (rule C); a brief transient bump is no change.
Deterministic; a 30,000-point case runs in ~0.2 s.
