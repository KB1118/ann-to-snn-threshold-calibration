# Source: `snn_lib.py`

The single verified implementation of the ANN-to-SNN conversion, the simulation, and
the calibration. NB2–NB4 all import this exact file; the state dicts are compatible
with the NB1-trained weights. Treat it as frozen: the notebooks' gates reproduce
NB2's preview numbers specifically to catch accidental edits.

## Models

- `VGGSmall`, `ResNet20` - the ANN architectures (module-based ReLUs so activation
  sites can be hooked; same parameters and state_dict keys as NB1).
- `VGGSNN`, `ResNetSNN` - the converted integrate-and-fire networks.
  `forward(x, T, stop_after=None, warmup=0)` returns `(logits, spike_counts)`.

## Conversion and calibration

- `get_relu_modules(model)` - list the ReLU activation sites (9 for VGG-Small, 19 for ResNet-20).
- `get_ann_site_activations(model, x, relu_mods)` - record per-site activations via hooks.
- `fold_bn(conv, bn)` - absorb BatchNorm into conv weights (eval-mode running stats).
- `vgg_sites(ann)` - the site layout of VGG-Small.
- `compute_rule_lambdas(ann, chunks, q=0.999)` - per-site scales for `max` and `p999`.
- `calibrate_sequential(...)` - bounded sequential least-squares calibration: init
  from p999, T_calib=128 with 16 discarded warmup steps, regression restricted to
  well-resolved neurons, scales bounded to [0.3x, 3x] of the p999 anchor.

## Evaluation

- `evaluate_ann(model, batches, device)` - ANN accuracy over `(x, y)` batches.
- `evaluate_snn(snn, batches, T, device)` - returns `(accuracy %, spikes per image)`.
- `diagnose_snn_rates(...)` - per-site firing-rate diagnostics.

Note: both evaluators compare against CPU labels; keep images on the device and
labels on CPU when building batches.

## Simulator conventions

All rules share an identical simulator (the comparison would be meaningless otherwise):

- Integrate-and-fire neurons with threshold 1, at most one spike per timestep,
  soft reset (`v -= 1`), no membrane clamping, membrane initialised to 0.5.
- Input injected at every timestep; exact cumulative max-pooling
  (`cur_pool - prev_pool` on spike counts, not logical OR).
- Scaling: weights are multiplied by lambda_{l-1}/lambda_l, biases by 1/lambda_l
  only. ResNet identity shortcuts contribute `s * (lambda_prev / lambda_site)`;
  1x1-conv shortcuts are scaled like convolutions.

Known cosmetic issue: the section-4 header comment still says "clamped membrane",
but membrane clamping was removed during debugging. The code is correct; only the
comment is stale.
