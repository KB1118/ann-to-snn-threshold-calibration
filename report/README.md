# Report

This folder holds support material for the project report. The report itself should
be added here when written.

## For the report writer

- **Single source of truth:** `../results/nb4/results.json`. Every number needed
  (targets, T99/T95, spikes, full curves, savings percentages) is in there, already
  computed under both reference conventions. `../results/nb4/t99_summary.csv` is the
  flat version for tables.
- **Figures to use:** `../results/nb4/fig_acc_vs_T.png`,
  `fig_acc_vs_spikes.png` (Pareto front), `fig_spikes_at_t99.png`.
  The NB3 figures are earlier drafts of the same plots.
- **Executed evidence:** PDF printouts of the run notebooks are in `../extra/`.

## Findings summary (verified numbers)

- ANN references (full test): VGG-Small 93.18%, ResNet-20 92.12%; on the 2000-image
  subset: 93.65% / 92.70%.
- T99 (subset convention): VGG max 256, p999 64, lsq 64; ResNet max 256, p999 128,
  lsq 128. Spikes at those points are in `t99_summary.csv`.
- lsq fires 2.1–3.0% fewer spikes per image than p999 at every T on VGG-Small and
  1.3–1.6% fewer on ResNet-20, at equal or slightly better accuracy.
- lsq converges to percentile-like scales (within 1.01–1.14x of p999): the honest
  result is "calibration matches the heuristic on accuracy and edges it on energy",
  not "calibration wins outright".
- max-norm's failure mode is latency: it needs T=256 (4x) for T99, but its spike
  count at matched accuracy is only 1.42x lsq on VGG-Small and ~10% lower than
  p999/lsq on ResNet-20.

## Points the discussion should cover

- Single dataset, two small models, 2000-image evaluation subset.
- Both T99 reference conventions and the knife-edge VGG lsq T=32 point.
- Spike count as an energy proxy: it ignores fan-out and per-spike cost differences.
- The lsq calibration used 1000 images and T_calib=128.
