# SPSTF: adaptive weighted sparse coding with edge-aware transform filtering for low-dose CT denoising

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24670009.svg)](https://doi.org/10.5281/zenodo.24670009) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Code for the paper *Adaptive weighted sparse coding with edge-aware transform filtering for low-dose CT denoising* (Scientific Reports, under revision).

SPSTF is a training-free denoiser for low-dose CT (LDCT) slices. It needs no paired training data, no network weights and no GPU, and it never uses the normal-dose image. The method has three stages:

1. **Blind noise estimation.** The noise level is the most frequent 7 × 7 local standard deviation in soft tissue, a global noise index after Christianson et al., AJR 2015.
2. **Weighted sparse coding.** Similar patches are grouped and each group gets its own SVD basis. The singular values are shrunk, the codes are soft-thresholded with adaptive weights, and the estimate is refined by iterative regularization.
3. **Edge-aware filtering.** A domain-transform recursive filter is applied once at the end.

This repository reproduces **every number, table and figure in the revised manuscript**: the data split, SPSTF, all comparison methods, the metrics, the statistical tests, the ablation, the runtime benchmark and the figures. The result files the manuscript was written from are included in `results/`.

The code of the first submission is kept under the git tag `r1-original`.

---

## Quick use

```python
import numpy as np
from spstf_improved import denoise_improved

# ldct: one slice, HU clipped to [-1024, 3072] and mapped linearly to [0, 1]
out = denoise_improved(ldct)                 # parallel, all CPU cores
out = denoise_improved(ldct, n_threads=1)    # serial reference code (identical output)
```

## Installation

```bash
pip install -r requirements.txt
```

SPSTF itself needs only NumPy, SciPy and PyWavelets. The other packages are for data preparation, the comparison methods, evaluation and figures. PyTorch is needed only for RED-CNN, CNCL, CTformer and F2N.

Tested with Python 3.13, PyTorch 2.6 (CUDA 12.4), Windows 11, an Intel Core i7-13650HX CPU (14 cores, 20 threads, 24 GB RAM) and an NVIDIA GeForce RTX 4060 Laptop GPU (8 GB).

## Data

The CT data cannot be redistributed and must be downloaded from the original sources.

| Dataset | Use | Source |
|---|---|---|
| Mayo-2016: 2016 AAPM Low Dose CT Grand Challenge, 10 patients, quarter dose, 3 mm, B30 | training (5), validation (1), test (4) | AAPM / TCIA |
| Mayo-2020: LDCT-and-Projection-data, C002, C016, C021 (chest, 10% dose, B50f, 1.5 mm) and L014, L019, L075 (abdomen, 25% dose, B30f, 5 mm) | external test only | TCIA, doi:10.7937/9npb-2637 (`download_mayo2020.py` downloads it from the NCI Imaging Data Commons, no login) |

**Patient split (fixed, by patient):**
- Train: L096, L109, L192, L286, L310
- Validation: L506 (checkpoint selection of the supervised networks only)
- Test: L067, L143, L291, L333

No test patient and no Mayo-2020 image is used to train, tune or select any method.

## Reproducing the paper

Run all commands from the repository folder. Each step writes to `data/`, `outputs/`, `results/` or `figures/`.

### 1. Prepare the data

```bash
python prepare_split.py --root "<folder with quarter_3mm/ and full_3mm/>"
python download_mayo2020.py --n_per_type 3 --out D:\Mayo2020
python prepare_mayo2020.py --src D:\Mayo2020
```

`prepare_split.py` pairs slices by position and checks with pixel hashes that no test slice appears in the training or validation data. `prepare_mayo2020.py` also writes `data/mayo2020/acquisition.csv` (scanner, kernel, slice thickness, kVp, mAs).

### 2. SPSTF, BM3D and NLM (CPU)

Three test sets are used: the first 20 slices of each Mayo-2016 test patient, 20 slices spread evenly through each Mayo-2016 test scan, and 20 spread slices of each Mayo-2020 patient. The slice indices are saved once in `outputs/<dataset>/slices.json` and reused by every method.

```bash
python run_methods.py --methods spstf bm3d nlm
python run_methods.py --methods spstf bm3d nlm --dataset mayo2016_spread --spread
python run_methods.py --methods spstf bm3d nlm --dataset mayo2020 --data_dir data/mayo2020 --patients C002 C016 C021 L014 L019 L075 --spread
```

### 3. Comparison methods that use PyTorch

The network code of the comparison methods is **not included**. Download it from the authors' repositories and point the scripts to it, either with `--repo` or by editing the path constant at the top of each script:

| Method | Script | Path constant | Official code |
|---|---|---|---|
| RED-CNN | `redcnn_split.py` | `networks.py` of RED-CNN | RED-CNN PyTorch implementation (`networks.py`, class `RED_CNN`) |
| CNCL | `cncl_split.py` | `--repo` / `DEFAULT_REPO` | https://github.com/gengmufeng/CNCL-denoising |
| CTformer | `ctformer_split.py` | `METHODS_PATH` | official CTformer code |
| F2N | `run_f2n.py` | `--f2n_dir` / `DEFAULT_F2N_DIR` | official Filter2Noise code (`filter2noise.py`) |

The three supervised networks are trained on the five training patients, with the checkpoint chosen on L506. The test sets are then denoised once:

```bash
python redcnn_split.py train
python cncl_split.py train
python ctformer_split.py train
# export each trained model to each test set, for example:
python redcnn_split.py export
python redcnn_split.py export --dataset mayo2016_spread
python redcnn_split.py export --dataset mayo2020 --data_dir data/mayo2020
```

F2N is zero-shot: it is fitted to each test slice separately. Its edge-loss weight was chosen on the training patients only, from 15 values between 0 and 500. λ = 200 gave the highest mean full-range PSNR (`summarize_calibration.py calib_f2n_0 ... calib_f2n_500`).

```bash
python run_f2n.py --lam 200
python run_f2n.py --lam 200 --dataset mayo2016_spread --spread
python run_f2n.py --lam 200 --dataset mayo2020 --data_dir data/mayo2020 --patients C002 C016 C021 L014 L019 L075 --spread
```

### 4. Metrics and statistical tests

```bash
python evaluate.py
python evaluate.py --dataset mayo2016_spread
python evaluate.py --dataset mayo2020 --data_dir data/mayo2020
```

Every number is computed from the saved outputs. `evaluate.py` writes the following for each dataset in `results/<dataset>/`:
- `per_slice.csv`: all metrics, one row per method, patient and slice.
- `table.csv`, `table_full.md`, `table_window.md`: the mean ± std tables in the manuscript.
- `ttest.csv`: paired t-test and Wilcoxon test of SPSTF against each method, with Holm-adjusted p-values.

Metrics are computed in two ways:
- **Full range:** PSNR and SSIM on [0, 1] images (HU [−1024, 3072], data range 1), and RMSE in HU.
- **Soft-tissue window:** the same metrics after clipping to [−160, 240] HU.

### 5. Ablation, convergence, runtime

```bash
python ablation.py && python evaluate.py --dataset ablation16 --all
python convergence_fig.py                    # training patient L096, 10 slices, T = 1..6
python benchmark.py                          # each method alone, idle machine, one warm-up run
```

### 6. Figures

```bash
python make_figures.py                       # all figures, from saved outputs and results only
```

## Design scripts (training patients only)

The settings of SPSTF were selected on the training patients before any test image was processed. These scripts record that process:

| Script | Purpose |
|---|---|
| `sweep_spstf.py` | one-at-a-time sensitivity sweep of the earlier defaults |
| `tf_sweep.py` | number of outer iterations and transform-filter scales (σs = 1 px, σr = 2σ) |
| `summarize_calibration.py` | summary of calibration runs (also used for the F2N λ) |

They use two evenly spaced slices from each training patient.

## Files

| File | Content |
|---|---|
| `spstf_improved.py` | SPSTF (final version): noise estimate, WSC reference implementation, transform filter, Table 1 parameters |
| `spstf_parallel.py` | batched, multi-threaded WSC with output identical to the reference code |
| `noise_estimators.py` | global noise index (used), wavelet MAD (ablation only), reference noise (validation only) |
| `run_methods.py` | SPSTF, BM3D, NLM on the test slices |
| `redcnn_split.py`, `cncl_split.py`, `ctformer_split.py`, `run_f2n.py` | comparison methods |
| `evaluate.py` | all metrics and statistical tests |
| `ablation.py`, `convergence_fig.py`, `benchmark.py` | ablation, outer-iteration behaviour, runtime |
| `make_figures.py` | all figures |
| `results/` | result files used in the manuscript |

## Citation

If you use this code, please cite:

```bibtex
@article{lepcha2026spstf,
  title={Adaptive weighted sparse coding with edge-aware transform filtering
         for low-dose CT denoising},
  author={Lepcha, Dawa Chyophel and Goyal, Bhawna and Dogra, Ayush and
          Patel, Vikram V. and Ali, Aaliya and Abdul, Shabbir Syed and
          Garg, Piyush and Kumar, Sachin and U, Siddaraj},
  journal={Scientific Reports},
  year={2026}
}
```

To cite the code and results specifically (archived on Zenodo; this DOI always resolves to the latest version, v2.0.1 is [10.5281/zenodo.24670012](https://doi.org/10.5281/zenodo.24670012)):

```bibtex
@software{spstf_code_2026,
  title     = {SPSTF: code and results for adaptive weighted sparse coding with
               edge-aware transform filtering for low-dose CT denoising},
  author    = {Lepcha, Dawa Chyophel and Goyal, Bhawna and Dogra, Ayush and
               Patel, Vikram V. and Ali, Aaliya and Syed-Abdul, Shabbir and
               Garg, Piyush and Kumar, Sachin and U, Siddaraj},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24670009}
}
```

## License

MIT, see `LICENSE`. The comparison methods keep the licenses of their original repositories.
