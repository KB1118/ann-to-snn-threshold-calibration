# Notebooks

## Primary Pipeline

- [`nb5_pipeline.ipynb`](nb5_pipeline.ipynb) (executed, outputs visible): complete end-to-end experiment on Google Colab (1× T4 GPU).
  - Preloads CIFAR-10 and CIFAR-100 into RAM tensors (handling `'label'` and `'fine_label'`), reuses existing CIFAR-10 checkpoints if uploaded (`nb1_outputs.zip`) or trains missing ANNs for 100 epochs with GPU batch augmentation + AMP (`seed=2305642`), and evaluates all ANNs in FP32 on the full 10k test set.
  - Computes `max` (`MaxNorm`), `p999` (`RobustNorm` = 99.9% in SpikingJelly's `ann2snn` converter), and sequential finite-$T$ `lsq` scales ($T_{\text{calib}}=16$) on the 1,000-image calibration split.
  - Verifies single-pass `evaluate_snn_multi_T` parity against `evaluate_snn` and runs sanity previews on the 2,000-image gate split.
  - Sweeps $T \in \{4, 8, 16, 32, 64, 128, 256, 512\}$ in a single $T=512$ pass per `(dataset, model, rule)` on the full 10k test set, checkpointing after each run to `outputs/sweep_{arch}_{dataset}_full.json` so interrupted sessions resume automatically.
  - Aggregates `results.json`, CSV tables, and report figures, and packages `pipeline_outputs.zip`.

### Cell-to-Artifact Map
- **Cell 4:** ANN training/evaluation (`ann_results_cifar10.json`, `ann_results_cifar100.json`)
- **Cell 5:** Baseline & sequential LSQ calibration + gates (`scales_*.json`, `sanity_*.json`)
- **Cell 6:** Single-pass `T=4..512` sweep (`sweep_*_full.json`)
- **Cell 7:** Table aggregation (`results.json`, `t99_summary.csv`, `accuracy_vs_T.csv`, `scales_summary.csv`)
- **Cell 8:** Report figures (`fig_acc_vs_T.png`, `fig_acc_vs_spikes.png`, `fig_spikes_at_t99.png`; also regenerable via `python src/make_figures.py`)

## Development History (`dev/`)

The [`dev/`](dev/) folder preserves the earlier 4-notebook development pipeline (`nb1_train_ann.ipynb`–`nb4_results.ipynb`), which ran on CIFAR-10 only, $T \le 256$, and a 2,000-image evaluation subset. Kept as development history; do not delete or mix its numbers with [`../results/pipeline/`](../results/pipeline/).
