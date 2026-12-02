# Notebooks

Run in this order:

1. `nb1_train_ann.ipynb` — trains VGG-Small and ResNet-20 on CIFAR-10 and records ANN accuracies. Executed, with outputs.
2. `nb2_conversion_calibration.ipynb` — folds BatchNorm, computes calibration scales, and validates conversion behavior.
3. `nb3_sweep.ipynb` — sweeps timestep counts for `max`, `p999`, and `lsq` calibration.
4. `nb4_results.ipynb` — consolidates threshold summaries and final figures.

Runtime is primarily GPU-dependent, with the training and sweep notebooks requiring the longest runs.
