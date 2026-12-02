# Source API

`snn_lib.py` contains the verified ANN-to-SNN conversion implementation.

## Models

- `VGGSmall`, `ResNet20`: ANN architectures.
- `VGGSNN`, `ResNetSNN`: converted integrate-and-fire SNNs.

## Conversion and calibration

- `get_relu_modules`, `get_ann_site_activations`: identify and sample ReLU sites.
- `fold_bn`: fold BatchNorm parameters into convolution weights.
- `compute_rule_lambdas`: compute per-site scales for `max`, `p999`, or least-squares calibration.
- `calibrate_sequential`: refine calibration scales sequentially.

## Evaluation

- `evaluate_ann`: evaluate ANN accuracy over batches.
- `evaluate_snn`: evaluate an SNN at timestep count `T`.
- `diagnose_snn_rates`: inspect firing-rate and membrane behavior.
