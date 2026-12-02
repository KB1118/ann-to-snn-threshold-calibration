# ANN-to-SNN Threshold Calibration

This repository studies conversion of trained CIFAR-10 ANN models into integrate-and-fire SNNs and compares threshold-calibration strategies.

## Key numbers

- VGG-Small ANN accuracy: **93.18%**.
- ResNet-20 ANN accuracy: **92.12%**.
- Evaluated rules: `max`, `p999`, and least-squares (`lsq`).
- VGG-Small: `p999` reaches 99% of full-test ANN accuracy at `T=64`; `lsq` reaches it at `T=32`.
- ResNet-20: `p999` and `lsq` reach 99% of full-test ANN accuracy at `T=64`.

## Reproduce

Run in order:

1. `notebooks/nb1_train_ann.ipynb`
2. `notebooks/nb2_conversion_calibration.ipynb`
3. `notebooks/nb3_sweep.ipynb`
4. `notebooks/nb4_results.ipynb`

The verified implementation is in `src/snn_lib.py`; model weights and archive exports are in `extra/`.
