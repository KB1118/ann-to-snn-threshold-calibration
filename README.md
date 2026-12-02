# ANN-to-SNN Threshold Calibration

Student project studying the conversion of trained ANNs into spiking neural networks (SNNs) on CIFAR-10. Instead of the usual percentile heuristic for choosing conversion thresholds, we frame threshold balancing as a least-squares calibration problem and compare three scaling rules head to head:

| Rule | Idea |
|---|---|
| `max` | classic max-norm scaling: divide each layer by its maximum activation |
| `p999` | 99.9-percentile threshold balancing (the standard heuristic) |
| `lsq` | bounded sequential least-squares calibration of the scales (this project's proposal) |

Models: VGG-Small and ResNet-20, both trained to ~93% / ~92% on CIFAR-10.

## Metrics

- **Accuracy vs timesteps T**: how fast does the SNN approach the ANN as the simulation runs longer?
- **T99**: the smallest T at which the SNN reaches 99% of the ANN's accuracy.
- **Spikes per image at T99**: the number of spikes fired per classified image. On neuromorphic hardware, energy scales with spike count, so we report it alongside T99. Most papers report only T; reporting both is the main contribution here.

## Key results

ANN reference accuracies (full test set): VGG-Small **93.18%**, ResNet-20 **92.12%**. On the fixed 2000-image evaluation subset: 93.65% / 92.70%. T99 is reported under both reference conventions in `results/nb4/t99_summary.csv`; the table below uses the self-consistent **subset** convention.

| Model | Rule | T99 | spikes/img at T99 |
|---|---|---|---|
| VGG-Small | max | 256 | 873,441 |
| VGG-Small | p999 | 64 | 632,647 |
| VGG-Small | lsq | 64 | 613,482 |
| ResNet-20 | max | 256 | 2,421,446 |
| ResNet-20 | p999 | 128 | 2,690,278 |
| ResNet-20 | lsq | 128 | 2,647,853 |

Honest findings:

1. **lsq converges to percentile-like scales.** The calibration lands within 1.01–1.14x of the p999 scales, and the accuracy curves are nearly identical. The bounded least-squares problem does not beat the percentile heuristic on accuracy.
2. **lsq is consistently cheaper on spikes.** At every T, lsq fires 2.1–3.0% fewer spikes per image than p999 on VGG-Small and 1.3–1.6% fewer on ResNet-20, at equal or slightly better accuracy. It weakly Pareto-dominates p999 on the accuracy-vs-spikes plot.
3. **max-norm is a latency problem, not an energy problem.** It needs T=256 to reach T99 (4x the timesteps of lsq on both models). Its spike count at matched accuracy is 1.42x lsq on VGG-Small but ~10% lower on ResNet-20: low firing rates, just far too slow to resolve them.
4. **Knife-edge caveat.** Under the full-test reference, VGG lsq appears to reach T99 at T=32 (it scored 92.25 against a 92.25 target). Under the stricter subset reference it is T=64, tied with p999. Both conventions are reported, and the subset one is preferred.

## Repository layout

```
notebooks/   the four Colab notebooks, executed with outputs visible
src/         snn_lib.py, the verified conversion + simulation library
results/     all JSON/CSV/PNG outputs, one folder per notebook
report/      report support material (see report/README.md)
extra/       PDF printouts of the executed notebooks as evidence
```

Model weights (`.pt`) are deliberately excluded via `.gitignore`; NB1 reproduces them from seed 2305642.

## Reproduce

Run the notebooks in order on a GPU runtime (Colab T4 is enough). Each notebook writes an `nbX_outputs.zip` that the next notebook asks you to upload, so no Drive or shared storage is needed:

1. `notebooks/nb1_train_ann.ipynb` - train the two ANNs, record reference accuracies.
2. `notebooks/nb2_conversion_calibration.ipynb` - conversion, the three scaling rules, calibration, sanity gates.
3. `notebooks/nb3_sweep.ipynb` - the sweep: 2 models x 3 rules x T in {4..256}, checkpointed and resumable.
4. `notebooks/nb4_results.ipynb` - final tables under both reference conventions, figures, `results.json`.

Total compute after training: roughly 25 minutes on a T4.

## Limitations

- One dataset (CIFAR-10) and two small architectures; findings may not transfer.
- SNN accuracy is evaluated on a fixed 2000-image test subset (deterministic, identical across notebooks), not the full 10k test set.
- Spike count is a proxy for energy; it ignores synaptic fan-out and per-spike cost differences between layers and hardware.
- The lsq calibration uses only 1000 calibration images and T_calib=128.
