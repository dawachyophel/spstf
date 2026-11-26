"""
run_methods.py
--------------
Runs training-free denoisers on a fixed set of test slices and SAVES every
denoised slice, so that all metrics, t-tests, runtimes and figures are
computed from real outputs by evaluate.py.

Methods (no training required):
  spstf   proposed method, BLIND noise estimate (the NDCT image is never used)
  bm3d    BM3D (pip install bm3d), sigma from the same blind estimator
  nlm     non-local means (scikit-image), sigma from the same blind estimator

Blind noise estimate (identical for all three methods):
  global noise index, 7x7 window (noise_estimators.gni_sigma), multiplied by
  --nsig_scale (default 1.0). The NDCT image is never used.

Learned methods (RED-CNN, CTformer, ASCON, CoreDiff, Noise2Sim) are run in
their own repositories and write their outputs into the same folder layout,
using the slice indices saved here (slices.json).

Output layout:
  outputs/<dataset>/slices.json                 slice indices per patient
  outputs/<dataset>/<method>/<patient>.npy      (n_slices, 512, 512) float32 in [0, 1]
  outputs/<dataset>/<method>/<patient>_meta.json  per-slice runtime (s) and noise estimate

Usage:
  python run_methods.py --methods spstf bm3d nlm
  python run_methods.py --methods spstf --patients L067      (one patient)
  python run_methods.py --methods nlm --n_slices 3           (quick test)
  python run_methods.py --dataset mayo2020 --data_dir data\\mayo2020 --patients C001 C002 ...

Runs resume automatically: a patient whose output already exists is skipped
unless --overwrite is given.
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from noise_estimators import gni_sigma

DEFAULT_PATIENTS = ['L067', 'L143', 'L291', 'L333']


# ── Shared blind noise estimate (identical for all training-free methods) ──
NSIG_SCALE = 1.0


def blind_sigma(img):
    """Global noise index (7x7) in [0,1] units, times the fixed NSIG_SCALE."""
    return gni_sigma(img, win=7) * NSIG_SCALE


# ── Methods ────────────────────────────────────────────────────────────────
N_THREADS = None      # None = all CPU cores


def run_spstf(ld):
    # Final SPSTF (spstf_improved v5): blind GNI noise estimate, WSC with
    # Table 1 parameters (parallel, bit-identical), transform filter
    # sigma_s = 1 px, sigma_r = 2 * sigma. The NDCT image is never used.
    # NSIG_SCALE is not applied: SPSTF uses the unscaled blind estimate (scale 1.0).
    from spstf_improved import denoise_improved
    return denoise_improved(ld, n_threads=N_THREADS)


def run_bm3d(ld):
    import bm3d
    return bm3d.bm3d(ld, sigma_psd=blind_sigma(ld))


def run_nlm(ld):
    from skimage.restoration import denoise_nl_means
    s = blind_sigma(ld)
    return denoise_nl_means(ld, h=0.8 * s, sigma=s, fast_mode=True,
                            patch_size=7, patch_distance=11)


METHODS = {'spstf': run_spstf, 'bm3d': run_bm3d, 'nlm': run_nlm}


# ── Slice selection (fixed once, reused by every method) ───────────────────
def get_slices(out_root, data_dir, patients, n_slices, spread=False):
    path = out_root / 'slices.json'
    sel = json.loads(path.read_text()) if path.exists() else {}
    changed = False
    for p in patients:
        if p not in sel:
            n_total = np.load(data_dir / f'{p}_ldct.npy', mmap_mode='r').shape[0]
            if spread:   # evenly spaced through the volume
                sel[p] = sorted(set(np.linspace(0, n_total - 1, n_slices).astype(int).tolist()))
            else:        # original convention: first n slices
                sel[p] = list(range(min(n_slices, n_total)))
            changed = True
    if changed:
        out_root.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(sel, indent=2))
    return sel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--methods', nargs='+', required=True, choices=list(METHODS))
    ap.add_argument('--dataset', default='mayo2016')
    ap.add_argument('--data_dir', default=str(Path('data') / 'patients'))
    ap.add_argument('--patients', nargs='+', default=DEFAULT_PATIENTS)
    ap.add_argument('--n_slices', type=int, default=20)
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--spread', action='store_true',
                    help='evenly spaced slices instead of the first n')
    ap.add_argument('--nsig_scale', type=float, default=1.0,
                    help='fixed factor applied to the blind noise estimate')
    ap.add_argument('--threads', type=int, default=None,
                    help='CPU threads for SPSTF (default: all cores)')
    args = ap.parse_args()
    global NSIG_SCALE, N_THREADS
    NSIG_SCALE = args.nsig_scale
    N_THREADS = args.threads

    data_dir = Path(args.data_dir)
    out_root = Path('outputs') / args.dataset
    sel = get_slices(out_root, data_dir, args.patients, args.n_slices, args.spread)

    for method in args.methods:
        fn = METHODS[method]
        mdir = out_root / method
        mdir.mkdir(parents=True, exist_ok=True)
        for p in args.patients:
            out_path = mdir / f'{p}.npy'
            if out_path.exists() and not args.overwrite:
                print(f'[{method}] {p}: exists, skipped')
                continue
            idx = sel[p]
            ld_all = np.load(data_dir / f'{p}_ldct.npy', mmap_mode='r')
            outs, times, sigmas = [], [], []
            for k, i in enumerate(idx):
                ld = np.asarray(ld_all[i], dtype=np.float64)
                t0 = time.perf_counter()
                out = fn(ld)
                times.append(time.perf_counter() - t0)
                sigmas.append(blind_sigma(ld) * 255)
                outs.append(np.clip(out, 0, 1).astype(np.float32))
                print(f'[{method}] {p} slice {k+1}/{len(idx)}  '
                      f'{times[-1]:.1f}s  blind nSig={sigmas[-1]:.2f}')
            np.save(out_path, np.stack(outs))
            meta = {'method': method, 'patient': p, 'slice_indices': idx,
                    'runtime_s': times, 'blind_nSig': sigmas,
                    'hardware': 'CPU', 'uses_ndct': False,
                    'noise_estimator': 'GNI 7x7',
                    'nsig_scale': 1.0 if method == 'spstf' else NSIG_SCALE,
                    'spstf_version': 'v5 (2 iter for nSig<=5, TF 1px / 2 sigma)' if method == 'spstf' else None,
                    'cpu_threads': N_THREADS or os.cpu_count()}
            (mdir / f'{p}_meta.json').write_text(json.dumps(meta, indent=2))
            print(f'[{method}] {p}: saved {out_path}  '
                  f'mean {np.mean(times):.1f}s/slice')


if __name__ == '__main__':
    main()
