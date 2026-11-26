"""
ablation.py
-----------
Component ablation of the final SPSTF on the Mayo-2016 test slices
(outputs/mayo2016/slices.json). Analysis only: nothing is selected from it.

  spstf       full method (copied from outputs/mayo2016/spstf, not recomputed)
  no_w2       per-patch noise levels (W2) not updated: SigmaCol = sigma throughout
  no_w3       no weighted soft-thresholding of the sparse codes (W3)
  no_tf       transform filter switched off (WSC output only)
  mad_noise   wavelet-MAD blind noise estimate instead of GNI

W1 = (1/sigma) I is a global normalisation constant; removing it does not change
the output, so it is not ablated.

Outputs: outputs/ablation16/<config>/<patient>.npy  -> score with
  python evaluate.py --dataset ablation16
(table + paired tests of each variant against the full method)

Usage:
  python ablation.py
  python ablation.py --configs no_tf mad_noise
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np

from noise_estimators import mad_sigma
from spstf_improved import TF_SIGMA_R_C, TF_SIGMA_S_PX, estimate_nsig, get_params, transform_filter
from spstf_parallel import wsc_parallel

CONFIGS = ['no_w2', 'no_w3', 'no_tf', 'mad_noise']


def run(ld, cfg):
    if cfg == 'mad_noise':
        nsig = float(np.clip(mad_sigma(ld) * 255, 0.5, 79.0))
    else:
        nsig = estimate_nsig(ld)
    par = get_params(nsig)
    im = wsc_parallel(ld.copy(), nsig, par, no_w2=(cfg == 'no_w2'), no_w3=(cfg == 'no_w3'))
    if cfg != 'no_tf':
        im = transform_filter(im, TF_SIGMA_S_PX, TF_SIGMA_R_C * nsig / 255.0)
    return np.clip(im, 0, 1), nsig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--configs', nargs='+', default=CONFIGS, choices=CONFIGS)
    args = ap.parse_args()

    src = Path('outputs') / 'mayo2016'
    dst = Path('outputs') / 'ablation16'
    (dst / 'spstf').mkdir(parents=True, exist_ok=True)
    shutil.copy(src / 'slices.json', dst / 'slices.json')
    for f in (src / 'spstf').glob('*'):
        shutil.copy(f, dst / 'spstf' / f.name)
    sel = json.loads((dst / 'slices.json').read_text())

    for cfg in args.configs:
        (dst / cfg).mkdir(exist_ok=True)
        for p, idx in sel.items():
            out_path = dst / cfg / f'{p}.npy'
            if out_path.exists():
                print(f'[{cfg}] {p}: exists, skipped')
                continue
            ld_all = np.load(Path('data') / 'patients' / f'{p}_ldct.npy', mmap_mode='r')
            outs, times, nsigs = [], [], []
            for i in idx:
                t0 = time.perf_counter()
                o, ns = run(np.asarray(ld_all[i], dtype=np.float64), cfg)
                times.append(time.perf_counter() - t0)
                outs.append(o.astype(np.float32)); nsigs.append(ns)
            np.save(out_path, np.stack(outs))
            (dst / cfg / f'{p}_meta.json').write_text(json.dumps(
                {'config': cfg, 'patient': p, 'slice_indices': idx, 'runtime_s': times,
                 'nsig': nsigs, 'hardware': 'CPU', 'uses_ndct': False}, indent=2))
            print(f'[{cfg}] {p}: saved, mean {np.mean(times):.0f}s/slice, mean nSig {np.mean(nsigs):.2f}')


if __name__ == '__main__':
    main()
