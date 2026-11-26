"""
tf_sweep.py
-----------
Training-patient sweep for (a) the number of WSC outer iterations (2 vs 3) and
(b) the edge-aware transform filter with physically meaningful parameters.

Background: in spstf_improved.transform_filter, sigma_s was ~0.1 pixel (clipped
to <= 0.4 px), which makes the domain-transform recursive filter an identity
operation. Here sigma_s is in PIXELS and sigma_r is tied to the blind noise
estimate: sigma_r = c * sigma_noise (intensity units, images in [0, 1]).

Grid (fixed in advance):
  outer iterations : 2, 3   (nSig <= 5 ranges only; higher ranges unchanged)
  sigma_s (pixels) : 1, 2, 4, 8
  c                : 1, 2, 4
  plus "no filter" for each iteration setting.

Decision rule (fixed in advance): a filter setting is adopted only if its mean
PSNR on these slices beats "no filter" by >= 0.05 dB. Iterations: 2 is adopted
over 3 only if it is >= 0.05 dB better.

Uses the same 10 training slices as calib_* / sweep_* (L096, L109, L192, L286,
L310). WSC outputs are cached in outputs/tf_cache/ so the filter grid is fast.

Usage:
  python tf_sweep.py
  python tf_sweep.py --iters 2 --sigma_s 0.5 0.75 1 --c 1 2 4     (extension of the grid)
Output:
  results/tf_sweep.csv  (one row per setting: mean PSNR, SSIM, RMSE)
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from noise_estimators import gni_sigma
from spstf_improved import _tf_h, get_params
from spstf_parallel import wsc_parallel

TRAIN = ['L096', 'L109', 'L192', 'L286', 'L310']
ITERS = [2, 3]
SIGMA_S = [1, 2, 4, 8]
C_R = [1, 2, 4]


def transform_filter_px(img, sigma_s_px, sigma_r, n_iter=3):
    """Domain-transform recursive filter (Gastal & Oliveira 2011),
    sigma_s in pixels, sigma_r in image-intensity units. No clipping."""
    I = img.astype(np.float64)[:, :, None]
    dIdx = np.zeros(img.shape); dIdy = np.zeros(img.shape)
    dIdx[:, 1:] = np.abs(np.diff(I[:, :, 0], axis=1))
    dIdy[1:, :] = np.abs(np.diff(I[:, :, 0], axis=0))
    dHdx = 1.0 + (sigma_s_px / sigma_r) * dIdx
    dVdy = (1.0 + (sigma_s_px / sigma_r) * dIdy).T
    F = I.copy()
    for i in range(n_iter):
        s = sigma_s_px * np.sqrt(3.0) * (2 ** (n_iter - i - 1)) / np.sqrt(4 ** n_iter - 1)
        F = _tf_h(F, dHdx, s)
        F = F.transpose(1, 0, 2).copy()
        F = _tf_h(F, dVdy, s)
        F = F.transpose(1, 0, 2).copy()
    return np.clip(F[:, :, 0], 0, 1)


def metrics(pred, ref):
    return (peak_signal_noise_ratio(ref, pred, data_range=1.0),
            structural_similarity(ref, pred, data_range=1.0),
            float(np.sqrt(np.mean((pred * 255 - ref * 255) ** 2))))


def main():
    global ITERS, SIGMA_S, C_R
    ap = argparse.ArgumentParser()
    ap.add_argument('--iters', type=int, nargs='+', default=ITERS)
    ap.add_argument('--sigma_s', type=float, nargs='+', default=SIGMA_S)
    ap.add_argument('--c', type=float, nargs='+', default=C_R)
    ap.add_argument('--out', default='tf_sweep.csv')
    a = ap.parse_args()
    ITERS, SIGMA_S, C_R = a.iters, a.sigma_s, a.c
    sel = json.loads((Path('outputs') / 'calib_s100' / 'slices.json').read_text())
    data = Path('data') / 'patients'
    cache = Path('outputs') / 'tf_cache'
    cache.mkdir(parents=True, exist_ok=True)

    slices = []                         # (pid, idx, ld, nd, nsig)
    for p in TRAIN:
        ld_all = np.load(data / f'{p}_ldct.npy', mmap_mode='r')
        nd_all = np.load(data / f'{p}_ndct.npy', mmap_mode='r')
        for i in sel[p]:
            ld = np.asarray(ld_all[i], dtype=np.float64)
            nsig = float(np.clip(gni_sigma(ld, win=7) * 255, 0.5, 79.0))
            slices.append((p, i, ld, np.asarray(nd_all[i], dtype=np.float64), nsig))

    # 1. WSC outputs (cached)
    wsc_out = {}
    for it in ITERS:
        for p, i, ld, _, nsig in slices:
            f = cache / f'wsc_iter{it}_{p}_{i}.npy'
            if not f.exists():
                par = get_params(nsig)
                if nsig <= 5:
                    par['outerIter'] = it
                t0 = time.perf_counter()
                np.save(f, wsc_parallel(ld.copy(), nsig, par))
                print(f'  WSC iter{it} {p} slice {i}: {time.perf_counter() - t0:.0f}s')
            wsc_out[(it, p, i)] = np.load(f)

    # 2. Filter grid
    rows = []
    for it in ITERS:
        settings = [('none', None, None)] + [(f'ss{s:g}_c{c:g}', s, c) for s in SIGMA_S for c in C_R]
        for name, s, c in settings:
            vals = []
            for p, i, _, nd, nsig in slices:
                im = wsc_out[(it, p, i)]
                if s is not None:
                    im = transform_filter_px(im, s, c * nsig / 255.0)
                vals.append(metrics(np.clip(im, 0, 1), nd))
            v = np.array(vals)
            rows.append(dict(iters=it, filter=name, sigma_s_px=s, c=c,
                             psnr=v[:, 0].mean(), ssim=v[:, 1].mean(), rmse=v[:, 2].mean()))

    out = Path('results') / a.out
    out.parent.mkdir(exist_ok=True)
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    for it in ITERS:
        sub = [r for r in rows if r['iters'] == it]
        base = next(r for r in sub if r['filter'] == 'none')
        print(f'\nOuter iterations = {it}   (no filter: {base["psnr"]:.3f} dB / {base["ssim"]:.4f})')
        print(f'  {"":9s}' + ''.join(f'   c={c:<12g}' for c in C_R))
        for s in SIGMA_S:
            cells = [next(r for r in sub if r['sigma_s_px'] == s and r['c'] == c) for c in C_R]
            print(f'  ss={s:<6g}' + ''.join(f'  {r["psnr"]:.3f}/{r["ssim"]:.4f}' for r in cells))
        best = max(sub, key=lambda r: r['psnr'])
        print(f'  best: {best["filter"]}  {best["psnr"]:.3f} dB  ({best["psnr"] - base["psnr"]:+.3f} vs no filter)')
    print(f'\nAll settings: {out}')


if __name__ == '__main__':
    main()
