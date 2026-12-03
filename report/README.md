# Report Guide

## Source of Truth & Consistency Rule

- **Single source of truth:** [`../results/pipeline/results.json`](../results/pipeline/results.json), along with flat tables [`../results/pipeline/t99_summary.csv`](../results/pipeline/t99_summary.csv), [`../results/pipeline/accuracy_vs_T.csv`](../results/pipeline/accuracy_vs_T.csv), and [`../results/pipeline/scales_summary.csv`](../results/pipeline/scales_summary.csv).
- **Strict consistency rule:** Any accuracy, $T_{99}$, or spike-count number quoted in the report abstract or prose **must appear identically** in the results tables. Never mix numbers from [`../results/archive_subset/`](../results/archive_subset/).
- **Figures to embed:**
  - [`../results/pipeline/fig_acc_vs_T.png`](../results/pipeline/fig_acc_vs_T.png) (accuracy vs $T = 4..512$ with ANN and 99% target lines)
  - [`../results/pipeline/fig_acc_vs_spikes.png`](../results/pipeline/fig_acc_vs_spikes.png) (accuracy vs spikes/image Pareto front)
  - [`../results/pipeline/fig_spikes_at_t99.png`](../results/pipeline/fig_spikes_at_t99.png) (spikes/image at matched 99% ANN accuracy)

## Verified Findings Summary

- **Single evaluation convention:** All ANN and SNN accuracies are measured on the full 10,000-image test set per dataset; $T_{99}/T_{95}$ targets are 99% / 95% of each ANN's full-test accuracy:
  - CIFAR-10: `vgg_small` **93.18%** ($T_{99}$ target 92.25%), `resnet20` **92.12%** ($T_{99}$ target 91.20%)
  - CIFAR-100: `vgg_small` **73.69%** ($T_{99}$ target 72.95%), `resnet20` **68.73%** ($T_{99}$ target 68.04%)
- **Baselines:** `max` (`MaxNorm`) and `p999` (99.9-percentile threshold balancing, i.e., `RobustNorm` in SpikingJelly's `ann2snn` converter).
- **Scale ratios (`lsq / p999`):** `0.82x–1.00x` (`vgg_small` CIFAR-10), `0.82x–0.93x` (`resnet20` CIFAR-10), `0.75x–0.94x` (`vgg_small` CIFAR-100), `0.82x–0.88x` (`resnet20` CIFAR-100).
- **Low-latency wins:** `lsq` outperforms `p999` across all four models at $T \le 32$:
  - CIFAR-10 `vgg_small`: +15.20 pp at $T=4$ (45.89% vs 30.69%), +11.97 pp at $T=8$ (73.36% vs 61.39%), cuts $T_{95}$ from 32 to 16 (-41.91% spikes at $T_{95}$), ties at $T_{99}=64$ (727,963 vs 632,998 spikes/img).
  - CIFAR-10 `resnet20`: +11.31 pp at $T=8$ (43.11% vs 31.80%), +10.28 pp at $T=16$ (76.43% vs 66.15%), **cuts $T_{99}$ from 128 to 64** (91.36% vs 91.04% at $T=64$) and **cuts spikes at $T_{99}$ by 43.02%** (1,531,332 vs 2,687,648). Also cuts $T_{95}$ from 64 to 32 (-42.95% spikes).
  - CIFAR-100 `vgg_small`: +5.75 pp at $T=8$ (35.98% vs 30.23%), +2.61 pp at $T=16$ (63.82% vs 61.21%), ties at $T_{99}=64$ (949,909 vs 849,306 spikes/img) and $T_{95}=32$.
  - CIFAR-100 `resnet20`: +7.08 pp at $T=8$ (19.35% vs 12.27%), +7.29 pp at $T=16$ (46.01% vs 38.72%), +2.06 pp at $T=32$ (62.10% vs 60.04%), ties at $T_{95}=64$.
- **Honest high-$T$ trade-off:** Tighter scales raise per-timestep firing rates by 9.04%–15.11% vs `p999`, so `lsq` saves total spikes only when it reduces $T$ to target. On CIFAR-100 `resnet20`, `lsq` reaches 68.02% at $T=128$ (0.02 pp short of the 68.04% $T_{99}$ target) and plateaus at 68.22% ($T_{99}=256$, 6,602,743 spikes/img vs $T_{99}=128$, 2,872,423 spikes/img for `p999`) because aggressive $T_{\text{calib}}=16$ scaling clips extreme activation tails.

## Discussion Points

- Single full-test convention eliminates subset/full-test target ambiguity.
- Quantization-vs-clipping trade-off: why $T_{\text{calib}}=16$ calibration dominates at low latency ($T \le 32$) and cuts CIFAR-10 `resnet20` $T_{99}$ by 2×, while showing slight tail-clipping saturation on 100-class `resnet20` at $T \ge 128$.
- Spike-count caveats as an energy proxy (ignores synaptic fan-out and layer-wise memory/compute cost).
- Calibration scope (1,000 training images, CIFAR-10/100 only).
