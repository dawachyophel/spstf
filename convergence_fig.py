"""
convergence_fig.py
------------------
Fig. 2: behaviour of the SPSTF outer iterations on a TRAINING patient
(never a test patient). For each slice, SPSTF is run once with T_max outer
iterations, the estimate after every iteration is captured, the transform
filter is applied to each, and PSNR against NDCT plus the change between
successive WSC estimates are recorded.

Usage:
  python convergence_fig.py                       # L096, 10 slices, T_max = 6
  python convergence_fig.py --patient L109 --n 10 --tmax 8
Outputs:
  results/convergence_<ID>.csv
  figures/fig2_convergence_<ID>.png / .pdf
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr

import spstf_parallel
from spstf_improved import TF_SIGMA_R_C, TF_SIGMA_S_PX, estimate_nsig, get_params, transform_filter

TRUNC_MIN, TRUNC_MAX = -160.0, 240.0


def to_window(x):
    hu = x * 4096.0 - 1024.0
    return np.clip((np.clip(hu, TRUNC_MIN, TRUNC_MAX) - TRUNC_MIN) / (TRUNC_MAX - TRUNC_MIN), 0, 1)


def run_slice(ld, nd, tmax):
    nsig = estimate_nsig(ld)
    par = get_params(nsig)
    par['outerIter'] = tmax
    captured = []
    orig = spstf_parallel.pgs2image_fast

    def capture(*a, **k):
        im = orig(*a, **k)
        captured.append(im.copy())
        return im

    spstf_parallel.pgs2image_fast = capture
    try:
        spstf_parallel.wsc_parallel(ld.copy(), nsig, par)
    finally:
        spstf_parallel.pgs2image_fast = orig
    assert len(captured) == tmax, (len(captured), tmax)
    rows, prev = [], ld
    for t, wsc_im in enumerate(captured, 1):
        out = np.clip(transform_filter(wsc_im, TF_SIGMA_S_PX, TF_SIGMA_R_C * nsig / 255.0), 0, 1)
        rows.append(dict(t=t, nsig=nsig,
                         change=float(np.linalg.norm(wsc_im - prev)),
                         psnr=float(psnr(nd, out, data_range=1.0)),
                         psnr_w=float(psnr(to_window(nd), to_window(out), data_range=1.0))))
        prev = wsc_im
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--patient', default='L096')
    ap.add_argument('--n', type=int, default=10)
    ap.add_argument('--tmax', type=int, default=6)
    args = ap.parse_args()

    manifest = json.loads((Path('data') / 'split' / 'split_manifest.json').read_text())
    if args.patient not in manifest['train']:
        raise SystemExit(f'{args.patient} is not a training patient {manifest["train"]}. Fig. 2 must use training data.')
    pdir = Path('data') / 'patients'
    ld_all = np.load(pdir / f'{args.patient}_ldct.npy', mmap_mode='r')
    nd_all = np.load(pdir / f'{args.patient}_ndct.npy', mmap_mode='r')
    idx = np.linspace(0, len(ld_all) - 1, args.n + 2).astype(int)[1:-1]

    allrows = []
    for k, i in enumerate(idx, 1):
        rows = run_slice(np.asarray(ld_all[i], np.float64), np.asarray(nd_all[i], np.float64), args.tmax)
        for r in rows:
            r['slice'] = int(i)
        allrows += rows
        print(f'slice {k}/{len(idx)} (#{i}, nSig {rows[0]["nsig"]:.2f}): '
              + ' '.join(f'T{r["t"]}={r["psnr"]:.2f}' for r in rows), flush=True)

    Path('results').mkdir(exist_ok=True)
    out_csv = Path('results') / f'convergence_{args.patient}.csv'
    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['slice', 't', 'nsig', 'change', 'psnr', 'psnr_w'])
        w.writeheader(); w.writerows(allrows)

    T = np.arange(1, args.tmax + 1)
    m = {key: np.array([np.mean([r[key] for r in allrows if r['t'] == t]) for t in T])
         for key in ('change', 'psnr', 'psnr_w')}
    sd = {key: np.array([np.std([r[key] for r in allrows if r['t'] == t]) for t in T])
          for key in ('psnr', 'psnr_w')}
    print('\nT  change     PSNR full   PSNR window')
    for t in T:
        print(f'{t}  {m["change"][t-1]:.4f}   {m["psnr"][t-1]:.3f}      {m["psnr_w"][t-1]:.3f}')
    print(f'Best full-range PSNR at T = {T[np.argmax(m["psnr"])]}, window PSNR at T = {T[np.argmax(m["psnr_w"])]}')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].semilogy(T, m['change'], 'o-', color='#1f4e79')
    ax[0].set_xlabel('Outer iteration t'); ax[0].set_ylabel(r'$\|\hat{x}^{(t)}-\hat{x}^{(t-1)}\|_F$')
    ax[0].set_title('Change between successive estimates', fontsize=10)
    ax[1].errorbar(T, m['psnr'], yerr=sd['psnr'], fmt='o-', color='#1f4e79', capsize=3, label='Full range')
    ax2 = ax[1].twinx()
    ax2.errorbar(T, m['psnr_w'], yerr=sd['psnr_w'], fmt='s--', color='#c55a11', capsize=3, label='Soft-tissue window')
    ax[1].set_xlabel('Outer iterations T'); ax[1].set_ylabel('PSNR, full range (dB)', color='#1f4e79')
    ax2.set_ylabel('PSNR, window (dB)', color='#c55a11')
    ax[1].set_title(f'PSNR vs NDCT ({args.patient}, {len(idx)} slices)', fontsize=10)
    for a in (ax[0], ax[1]):
        a.set_xticks(T); a.grid(alpha=0.3)
    fig.tight_layout()
    Path('figures').mkdir(exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(Path('figures') / f'fig2_convergence_{args.patient}.{ext}', dpi=300)
    print(f'Saved {out_csv} and figures/fig2_convergence_{args.patient}.png/.pdf')


if __name__ == '__main__':
    main()
