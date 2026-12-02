# Results

Every number the project produced, one folder per notebook. All values are
deterministic (fixed seeds: 2305642 for training/calibration, 2305643 for the test
subset).

## Where to look first

**`nb4/` is the source of truth for the report.** `nb4/results.json` holds every
final number in structured form (targets, T99/T95 and spikes under both reference
conventions, full curves, and the lsq-vs-p999 spike-savings percentages), and
`nb4/t99_summary.csv` is the same in flat form.

## Reference conventions

T99/T95 targets are computed two ways, and both are in every table:

- `full_test`: 99% (or 95%) of the ANN's **full test set** accuracy (NB1's published number).
- `subset`: 99% (or 95%) of the ANN's accuracy on the **same fixed 2000-image subset**
  the SNNs are evaluated on. Self-consistent and stricter; preferred.

The two can disagree at knife-edge points, e.g. VGG lsq at T=32 scores 92.25 against
a full-test T99 target of 92.25 (passes) but a subset target of 92.71 (fails).

## Files

- `nb1/ann_results.json`: training config (100 epochs, SGD, seed 2305642) and ANN
  full-test accuracies (VGG-Small 93.18%, ResNet-20 92.12%); made by Notebook 1.
- `nb2/scales.json`: per-site scales for the three rules (9 sites VGG, 19 ResNet);
  made by Notebook 2.
- `nb2/splits.json`: fixed index lists for the 1000-image calibration set (train
  images) and the 2000-image evaluation subset (test images); made by Notebook 2.
- `nb2/sanity.json`: conversion diagnostics, calibration logs, and the T=32 preview
  points that NB3 must reproduce exactly; made by Notebook 2.
- `nb3/sweep_*.json`: the 42 sweep points, one entry per {rule, T} with `acc`,
  `spikes_per_img`, and wall-clock `sec`; made by Notebook 3.
- `nb3/summary.json`: per-rule curves plus T99/T95 under the full-test convention.
  Note a labelling quirk: its `ann_ref_subset` field actually holds the **full-test**
  accuracies (93.18 / 92.12). Prefer `nb4/results.json`.
- `nb3/*.png`: quick sweep figures (accuracy vs T, spikes vs T, accuracy vs spikes).
- `nb4/results.json`: final structured results, both conventions; made by Notebook 4.
- `nb4/t99_summary.csv`, `accuracy_vs_T.csv`: flat final tables.
- `nb4/fig_*.png`: report-ready figures (zoomed accuracy curves, Pareto front with
  T annotations, spikes-at-T99 bar chart).
