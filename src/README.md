# Source: [`snn_lib.py`](snn_lib.py)

Shared ANN-to-SNN conversion, simulation, baseline scaling, and sequential least-squares calibration module imported by [`../notebooks/nb5_pipeline.ipynb`](../notebooks/nb5_pipeline.ipynb).

## API Summary

- **ANN Architectures:** `VGGSmall(num_classes=10)` (9 ReLU sites) and `ResNet20(num_classes=10, n=3)` (19 ReLU sites; `BasicBlock`), compatible with both CIFAR-10 (`num_classes=10`) and CIFAR-100 (`num_classes=100`).
- **Conversion & Hooks:** `get_relu_modules`, `get_ann_site_activations`, `fold_bn`, `vgg_sites`.
- **Converted SNNs:** `VGGSNN(ann, lambdas)` and `ResNetSNN(ann, lambdas)`, each exposing:
  - `forward(x, T, stop_after=None, warmup=0)`
  - `forward_multi_T(x, T_list)` (single $T_{\max}$ pass returning `(logits, spike_sum)` snapshots at every $T \in T_{\text{list}}$)
  - `forward_site_candidates(x, T, site_idx, cand_lams)` (parallel candidate-scale evaluation at `site_idx`)
- **Baselines (`compute_rule_lambdas`):**
  - `lam_max`: max-norm scaling (`MaxNorm` in SpikingJelly's `ann2snn` converter).
  - `lam_p`: 99.9th percentile of positive activations per site — the same method SpikingJelly calls `RobustNorm` in its `ann2snn` converter (`MaxNorm`, `RobustNorm` = 99.9%, scaling).
- **Sequential Calibration (`calibrate_sequential`):**
  - Propagates sequentially over sites $i = 0 \dots n-1$ against already-calibrated preceding sites $< i$ at $T_{\text{calib}} = 16$ (`sub_batch = 125`).
  - Evaluates candidate scales `[0.45, 0.52, 0.60, 0.68, 0.75, 0.82, 0.88, 0.94, 1.00, 1.06, 1.14, 1.25]` × `p999` anchor to minimize decoded-activation MSE $\sum_j (\lambda_i r_i^{(j)}(\lambda_i, T_{\text{calib}}) - a_i^{(j)})^2$, followed by a closed-form LSQ refinement check $\lambda_i^* = \sum a_i r_i / \sum r_i^2$ clamped to `[0.40x, 1.30x]` of the `p999` anchor.
- **Evaluation & Diagnostics:** `evaluate_ann`, `evaluate_snn`, `evaluate_snn_multi_T`, `diagnose_snn_rates`.

## Simulator Conventions

Identical across all scaling rules:
- Integrate-and-fire neurons with threshold $\theta = 1$, at most one spike per timestep, soft reset ($v \leftarrow v - s$), linear integration ($v \leftarrow v + o$, no membrane zero-clamp), and half-threshold initialization $v_0 = 0.5$.
- Weight scaling $\lambda_{l-1}/\lambda_l$ ($\lambda_{-1} = 1$ for normalized input) and bias scaling $1/\lambda_l$.
- ResNet identity shortcuts add $s \cdot (\lambda_{\text{prev}}/\lambda_l)$ to the membrane before firing; $1\times 1$-conv shortcuts are scaled like convolutions.
- Exact cumulative max-pooling on VGG spike trains (`cur_pool - prev_pool`).
- Final classification linear layer remains analogue over decoded firing rates (`counts / T`).
