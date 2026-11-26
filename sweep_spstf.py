"""
sweep_spstf.py
--------------
One-at-a-time sensitivity sweep of SPSTF settings on the TRAINING patients only
(L096, L109, L192, L286, L310; 2 evenly spaced slices each, the same slices
as the calib_* runs). Test patients and Mayo-2020 are never used.

Each configuration changes ONE setting from the current defaults:
  lam2_lo / lam2_hi : lambda2 x 0.95 / x 1.05 (cap 1.0), ranges nSig <= 5 only
  iter3   / iter6   : outerIter 3 / 6,                    ranges nSig <= 5 only
  ss_lo   / ss_hi   : transform-filter sigma_s 0.05 / 0.2 (default 0.1)
  sr_lo   / sr_hi   : transform-filter sigma_r 2 / 8      (default 4)
  no_tf             : transform filter switched off (ablation only)
The baseline is the existing calib_s100 run (identical settings and slices).

Decision rule (fixed in advance): a setting is adopted only if its mean PSNR
on these slices exceeds the baseline by at least 0.05 dB.

Outputs go to outputs/sweep_<config>/spstf/, so evaluate.py and
summarize_calibration.py work unchanged.

Usage:
  python sweep_spstf.py                    (all configs)
  python sweep_spstf.py --configs ss_lo sr_hi
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from noise_estimators import gni_sigma
from spstf_improved import get_params, transform_filter
from spstf_parallel import wsc_parallel

TRAIN = ['L096', 'L109', 'L192', 'L286', 'L310']
DEFAULT_TF = dict(sigma_s=0.1, sigma_r=4.0)

CONFIGS = {
    'lam2_lo': dict(lam2_mult=0.95),
    'lam2_hi': dict(lam2_mult=1.05),
    'iter3':   dict(outer_iter=3),
    'iter6':   dict(outer_iter=6),
    'ss_lo':   dict(sigma_s=0.05),
    'ss_hi':   dict(sigma_s=0.2),
    'sr_lo':   dict(sigma_r=2.0),
    'sr_hi':   dict(sigma_r=8.0),
    'no_tf':   dict(no_tf=True),
}


def denoise(ld, cfg, n_threads):
    nsig = float(np.clip(gni_sigma(ld, win=7) * 255, 0.5, 79.0))   # scale 1.0
    par = get_params(nsig)
    if nsig <= 5:                                    # ranges seen in training data
        if 'lam2_mult' in cfg:
            par['lambda2'] = min(1.0, par['lambda2'] * cfg['lam2_mult'])
        if 'outer_iter' in cfg:
            par['outerIter'] = cfg['outer_iter']
    im = wsc_parallel(ld.copy(), nsig, par, n_threads=n_threads)
    if not cfg.get('no_tf'):
        im = transform_filter(im, cfg.get('sigma_s', DEFAULT_TF['sigma_s']),
                              cfg.get('sigma_r', DEFAULT_TF['sigma_r']), nsig)
    return np.clip(im, 0, 1), nsig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--configs', nargs='+', default=list(CONFIGS), choices=list(CONFIGS))
    ap.add_argument('--threads', type=int, default=None)
    args = ap.parse_args()

    data_dir = Path('data') / 'patients'
    base_sel = Path('outputs') / 'calib_s100' / 'slices.json'
    if not base_sel.exists():
        raise SystemExit('outputs/calib_s100/slices.json not found (run the calibration first)')
    sel = json.loads(base_sel.read_text())

    for name in args.configs:
        cfg = CONFIGS[name]
        out_root = Path('outputs') / f'sweep_{name}'
        mdir = out_root / 'spstf'
        mdir.mkdir(parents=True, exist_ok=True)
        (out_root / 'slices.json').write_text(json.dumps({p: sel[p] for p in TRAIN}, indent=2))
        print(f'\n=== {name}: {cfg}')
        for p in TRAIN:
            out_path = mdir / f'{p}.npy'
            if out_path.exists():
                print(f'  {p}: exists, skipped')
                continue
            ld_all = np.load(data_dir / f'{p}_ldct.npy', mmap_mode='r')
            outs, times, nsigs = [], [], []
            for i in sel[p]:
                t0 = time.perf_counter()
                out, nsig = denoise(np.asarray(ld_all[i], dtype=np.float64), cfg, args.threads)
                times.append(time.perf_counter() - t0)
                outs.append(out.astype(np.float32))
                nsigs.append(nsig)
            np.save(out_path, np.stack(outs))
            (mdir / f'{p}_meta.json').write_text(json.dumps(
                {'config': name, 'settings': cfg, 'patient': p, 'slice_indices': sel[p],
                 'runtime_s': times, 'blind_nSig': nsigs, 'hardware': 'CPU',
                 'cpu_threads': args.threads or os.cpu_count(), 'uses_ndct': False}, indent=2))
            print(f'  {p}: saved  mean {np.mean(times):.0f}s/slice')


if __name__ == '__main__':
    main()
