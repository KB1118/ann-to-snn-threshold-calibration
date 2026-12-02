# Notebooks

Run in this order. Each notebook is committed **executed, with outputs visible**, so the
printed numbers in the repo are the experimental evidence. All four ran on a free
Colab T4 runtime.

| # | Notebook | What it does | Outputs | Approx. runtime (T4) |
|---|---|---|---|---|
| 1 | `nb1_train_ann.ipynb` | Trains VGG-Small and ResNet-20 on CIFAR-10 (100 epochs, seed 2305642), records full-test reference accuracies (93.18% / 92.12%). | `nb1_outputs.zip` (weights + `ann_results.json`) | longest stage |
| 2 | `nb2_conversion_calibration.ipynb` | BN folding, ReLU-site activation recording, the three scaling rules, bounded sequential least-squares calibration, simulator sanity gates, and a preview of accuracy at T=32. | `nb2_outputs.zip` (`snn_lib.py`, `scales.json`, `splits.json`, `sanity.json`) | ~15 min |
| 3 | `nb3_sweep.ipynb` | The main experiment: 2 models x 3 rules x T in {4, 8, 16, 32, 64, 128, 256}, recording accuracy and spikes per image at every point. | `nb3_outputs.zip` (`sweep_*.json`, `summary.json`, figures) | ~15–20 min |
| 4 | `nb4_results.ipynb` | Aggregation only: rebuilds the T99/T95 tables under both reference conventions, saves `results.json` + CSVs + final figures. | `nb4_outputs.zip` | ~5 min |

## How notebooks pass data

There is no Google Drive or shared storage. Each notebook zips its outputs and the
next notebook prompts you to upload that zip (and re-extracts any missing file).
The zips themselves are gitignored; the JSON/CSV/PNG contents live in `../results/`.

## Safety features worth knowing

- **Gates.** NB3 first re-evaluates the ANNs and re-runs NB2's preview point and
  requires exact reproduction (within 0.3pp) before spending compute on the sweep.
  NB4 asserts the ANN subset accuracies match NB1 within 1.5pp. A failed gate means
  a stale `snn_lib.py` / `scales.json` / `splits.json`, and the notebook stops early.
- **Checkpointing.** The NB3 sweep saves after every single point and skips points
  already on disk, so a Colab disconnect costs nothing: re-upload and re-run.

## Environment notes

- CIFAR-10 comes from HuggingFace `datasets` (`uoft-cs/cifar10`); the torchvision
  downloader was unreliable on Colab.
- NB4 deliberately avoids importing torchvision: on Colab's Python 3.13 image,
  `torchvision.transforms` pulls in an old sympy that crashes with `RecursionError`
  against the installed numpy. The two transforms needed are reimplemented in pure
  torch inside the notebook and are bit-identical (the NB4 gates verify this).
- `snn_lib.py` is the single verified implementation shared by NB2–NB4. Do not edit
  it between notebooks; the gates exist to catch exactly that.
