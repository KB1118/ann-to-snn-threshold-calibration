# ANN-to-SNN Threshold Calibration

Conversion of trained artificial neural networks (ANNs) into integrate-and-fire spiking neural networks (SNNs) on CIFAR-10 and CIFAR-100, comparing percentile heuristics against explicit sequential least-squares threshold calibration.

## Scaling Rules

All three rules share the exact same converted SNN simulator ([`src/snn_lib.py`](src/snn_lib.py)):

| Rule | Method |
|---|---|
| `max` | Classic max-norm scaling (`MaxNorm` in SpikingJelly's `ann2snn` converter): set each layer's scale $\lambda_l$ to the maximum calibration activation at site $l$. |
| `p999` | 99.9-percentile threshold balancing — the same method SpikingJelly calls `RobustNorm` in its `ann2snn` converter (modes: `MaxNorm`, `RobustNorm` = 99.9%, scaling), taking the 99.9th percentile of positive activations per site. |
| `lsq` | Sequential finite-$T$ least-squares calibration: propagates sequentially against already-converted preceding layers ($T_{\text{calib}} = 16$, candidate grid `[0.45..1.25] * p999` + closed-form LSQ refinement $\lambda_l^* = \sum a_l r_l / \sum r_l^2$ bounded to `[0.40x, 1.30x]` of `p999`). |

## Setup & Metrics

- **Models & Datasets:** `VGGSmall` (9 ReLU sites) and `ResNet20` (19 ReLU sites) on CIFAR-10 and CIFAR-100 (4 ANNs total).
- **Timestep Sweep:** $T \in \{4, 8, 16, 32, 64, 128, 256, 512\}$ evaluated on the **full 10,000-image test set** per dataset (single-pass $T=512$ snapshot; bit-identical to separate runs).
- **Metrics:**
  - **Accuracy vs $T$** across $T = 4..512$.
  - **$T_{99}$ / $T_{95}$:** smallest $T$ reaching 99% / 95% of the ANN's full-test accuracy (single consistent full-test convention).
  - **Spikes per image at matched accuracy ($T_{99}$, $T_{95}$):** total spike count across all spiking sites per classified image, serving as the energy proxy.

## Key Results

ANN full-test reference accuracies ([`results/pipeline/ann_results_cifar10.json`](results/pipeline/ann_results_cifar10.json), [`results/pipeline/ann_results_cifar100.json`](results/pipeline/ann_results_cifar100.json)):
- **CIFAR-10:** `vgg_small` **93.18%** ($T_{99}$ target 92.25%, $T_{95}$ target 88.52%), `resnet20` **92.12%** ($T_{99}$ target 91.20%, $T_{95}$ target 87.51%)
- **CIFAR-100:** `vgg_small` **73.69%** ($T_{99}$ target 72.95%, $T_{95}$ target 70.01%), `resnet20` **68.73%** ($T_{99}$ target 68.04%, $T_{95}$ target 65.29%)

Summary at matched accuracy ([`results/pipeline/results.json`](results/pipeline/results.json), [`results/pipeline/t99_summary.csv`](results/pipeline/t99_summary.csv)):

| Dataset | Model | ANN Acc | Rule | $T_{99}$ | Spikes/img @ $T_{99}$ | $T_{95}$ | Spikes/img @ $T_{95}$ |
|---|---|---:|---|---:|---:|---:|---:|
| CIFAR-10 | `vgg_small` | 93.18% | `max` | 256 | 873,226 | 128 | 438,438 |
| CIFAR-10 | `vgg_small` | 93.18% | `p999` | 64 | 632,998 | 32 | 318,429 |
| CIFAR-10 | `vgg_small` | 93.18% | `lsq` | 64 | 727,963 | 16 | 184,977 |
| CIFAR-10 | `resnet20` | 92.12% | `max` | 256 | 2,418,891 | 128 | 1,213,156 |
| CIFAR-10 | `resnet20` | 92.12% | `p999` | 128 | 2,687,648 | 64 | 1,346,544 |
| CIFAR-10 | `resnet20` | 92.12% | `lsq` | 64 | 1,531,332 | 32 | 768,196 |
| CIFAR-100 | `vgg_small` | 73.69% | `max` | 256 | 1,179,858 | 128 | 592,217 |
| CIFAR-100 | `vgg_small` | 73.69% | `p999` | 64 | 849,306 | 32 | 427,408 |
| CIFAR-100 | `vgg_small` | 73.69% | `lsq` | 64 | 949,909 | 32 | 477,802 |
| CIFAR-100 | `resnet20` | 68.73% | `max` | 256 | 2,854,023 | 128 | 1,431,699 |
| CIFAR-100 | `resnet20` | 68.73% | `p999` | 128 | 2,872,423 | 64 | 1,439,433 |
| CIFAR-100 | `resnet20` | 68.73% | `lsq` | 256 | 6,602,743 | 64 | 1,654,684 |

### Honest Findings

1. **`lsq` consistently improves low-latency accuracy ($T \le 32$).** By choosing tighter per-site thresholds (`0.82x–1.00x` of `p999` on CIFAR-10, `0.75x–0.94x` on CIFAR-100), `lsq` outperforms `p999` across all four models at $T \in \{4, 8, 16, 32\}$: +4.1 to +15.2 pp at $T=4..16$, cutting $T_{95}$ in half on both CIFAR-10 models (`vgg_small`: $32 \to 16$ with 41.91% fewer spikes; `resnet20`: $64 \to 32$ with 42.95% fewer spikes).
2. **`lsq` cuts $T_{99}$ in half on CIFAR-10 ResNet-20 (and cuts $T_{99}$ spikes by 43.02%).** On CIFAR-10 `resnet20`, `lsq` reaches $T_{99}$ at $T=64$ (91.36%) vs $T=128$ for `p999` (91.04% at $T=64$, missing the 91.20% target), reducing matched-accuracy energy from 2,687,648 to 1,531,332 spikes/img.
3. **Tighter scales cost more spikes per timestep.** At equal $T$, `lsq` fires 9.04%–15.11% more spikes per image than `p999`. Consequently, when `lsq` ties `p999` on $T_{99}$ (`vgg_small` on both datasets at $T_{99}=64$), `p999` is 11.85%–15.00% cheaper in total spikes.
4. **High-$T$ clipping trade-off on CIFAR-100 ResNet-20.** On 100-class `resnet20`, `lsq` beats `p999` by +7.08 pp at $T=8$ and +7.29 pp at $T=16$, but tail clipping caps its $T=128$ accuracy at 68.02%—0.02 pp below the 68.04% $T_{99}$ target—pushing its discrete $T_{99}$ to $T=256$ (68.22%) vs $T=128$ (68.64%) for `p999`.
5. **`max`-norm is slow to converge.** `max` requires $T_{99}=256$ across all four model/dataset pairs (2×–4× the latency of `p999`/`lsq`), though its low firing rate yields competitive total spikes at $T_{99}$ on `resnet20`.

## Repository Layout

```text
notebooks/
  nb5_pipeline.ipynb          primary executed pipeline (CIFAR-10 + CIFAR-100, T=4..512, 10k test set)
  dev/                        earlier CIFAR-10 2000-image subset notebooks (nb1..nb4)
src/
  snn_lib.py                  shared ANN definitions, SNN simulator, baselines, and sequential LSQ
results/
  pipeline/                   final JSON/CSV outputs and report figures (single source of truth)
  archive_subset/             earlier subset run outputs (not comparable to pipeline/)
report/                       report writer guide and verified summary
extra/                        PDF printouts from earlier runs
```

## Reproduce

**Environment:** Python 3.12, `PyTorch 2.14.1+cu130`, HuggingFace `datasets 4.8.5` (pinned in [`requirements.txt`](requirements.txt)), executed on **1× NVIDIA Tesla T4 GPU** (15 GB VRAM, Google Colab).

**Random seeds & determinism:** Seed `2305642` initializes ANN training and the 1,000-image calibration split (`2305643` selects the 2,000-image sanity gate split). Given fixed trained weights and splits, both sequential calibration and SNN inference are 100% deterministic; seed variance applies only to ANN training.

**Measured wall-clock runtime (~97 min total on 1× T4):** Data preloading ~40 s; CIFAR-100 ANN training ~80 s (`VGGSmall` + `ResNet20`, reusing CIFAR-10 checkpoints); calibration ~3.3 min (`46–52 s` per model); full-test sweep ($T = 4..512$) ~92.7 min.

**Figure & table command map:**
1. Run [`notebooks/nb5_pipeline.ipynb`](notebooks/nb5_pipeline.ipynb) top-to-bottom on a GPU runtime:
   - **Cell 4** trains/evaluates all 4 ANNs $\to$ `ann_results_{cifar10,cifar100}.json`.
   - **Cell 5** computes `max`, `p999`, and `lsq` scales $\to$ `scales_{cifar10,cifar100}.json`, `sanity_{cifar10,cifar100}.json`.
   - **Cell 6** runs the single-pass full-test sweep $\to$ `sweep_{vgg_small,resnet20}_{cifar10,cifar100}_full.json`.
   - **Cell 7** aggregates Tables I–II $\to$ `results.json`, `t99_summary.csv`, `accuracy_vs_T.csv`, `scales_summary.csv`.
   - **Cell 8** generates Figs. 1–3 (`fig_acc_vs_T.png`, `fig_acc_vs_spikes.png`, `fig_spikes_at_t99.png`).
2. To regenerate the publication-ready PNGs directly from [`results/pipeline/results.json`](results/pipeline/results.json) in ~2 s on CPU:
   ```bash
   pip install -r requirements.txt
   python src/make_figures.py
   ```

## Limitations

- Evaluated on CIFAR-10 and CIFAR-100 with two compact architectures (`VGGSmall`, `ResNet20`); results may differ on larger ImageNet-scale networks or deeper ResNets.
- Total spike count is an energy proxy that ignores synaptic fan-out, memory access, and layer-dependent hardware costs.
- Calibration uses a fixed 1,000-image subset of the training set and single calibration horizon $T_{\text{calib}} = 16$.
