"""
evaluate.py
-----------
Computes every reported number from SAVED outputs only.

For each method folder in outputs/<dataset>/ it loads the denoised slices,
compares them with the NDCT slices at the indices in slices.json, and writes:

  results/<dataset>/per_slice.csv     one row per method x patient x slice, all metrics
  results/<dataset>/table.csv         mean and std per method x patient, all metrics
  results/<dataset>/table_full.md     PSNR / SSIM / RMSE(HU), full HU range
  results/<dataset>/table_window.md   PSNR / SSIM / RMSE(HU), [-160, 240] HU window
  results/<dataset>/ttest.csv         paired tests of SPSTF vs each method, pooled over
                                      all test slices, with Holm-adjusted p-values
  results/<dataset>/runtime.csv       mean and std runtime per slice

LDCT (no denoising) is added automatically as a reference row.
Two metric conventions:
  full    images normalised from HU [-1024, 3072] to [0, 1]; PSNR and SSIM with
          data_range = 1 (as in the original evaluation)
  window  images clipped to the soft-tissue window [-160, 240] HU and mapped to
          [0, 1] (convention of CTformer, CoreDiff and others)
RMSE is reported in HU for both. rmse (0-255 scale, old convention) is kept in
per_slice.csv for continuity.

Usage:
  python evaluate.py
  python evaluate.py --dataset mayo2020 --data_dir data\\mayo2020
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import stats
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

REF = 'spstf'
# Final comparison set, in table order (folder name -> name printed in the tables)
ORDER = ['ldct', 'bm3d', 'nlm', 'redcnn', 'cncl', 'ctformer', 'f2n', 'spstf']
DISPLAY = {'ldct': 'LDCT', 'bm3d': 'BM3D', 'nlm': 'NLM', 'redcnn': 'RED-CNN', 'todnet': 'TOD-Net', 'cncl': 'CNCL',
           'ctformer': 'CTformer', 'f2n': 'F2N', 'spstf': 'SPSTF'}
HU_MIN, HU_RANGE = -1024.0, 4096.0
WIN = (-160.0, 240.0)
KEYS = ['psnr', 'ssim', 'rmse_hu', 'psnr_w', 'ssim_w', 'rmse_w_hu']


def to_window(x):
    hu = x * HU_RANGE + HU_MIN
    return (np.clip(hu, *WIN) - WIN[0]) / (WIN[1] - WIN[0])


def metrics(pred, ref):
    pred = np.clip(pred.astype(np.float64), 0, 1)
    ref = ref.astype(np.float64)
    pw, rw = to_window(pred), to_window(ref)
    return dict(
        psnr=peak_signal_noise_ratio(ref, pred, data_range=1.0),
        ssim=structural_similarity(ref, pred, data_range=1.0),
        rmse=float(np.sqrt(np.mean((pred * 255 - ref * 255) ** 2))),
        rmse_hu=float(np.sqrt(np.mean((pred - ref) ** 2)) * HU_RANGE),
        psnr_w=peak_signal_noise_ratio(rw, pw, data_range=1.0),
        ssim_w=structural_similarity(rw, pw, data_range=1.0),
        rmse_w_hu=float(np.sqrt(np.mean((pw - rw) ** 2)) * (WIN[1] - WIN[0])))


def holm(pvals):
    order = np.argsort(pvals)
    adj = np.empty(len(pvals))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='mayo2016')
    ap.add_argument('--data_dir', default=str(Path('data') / 'patients'))
    ap.add_argument('--all', action='store_true', help='also score folders outside the final method list')
    args = ap.parse_args()

    out_root = Path('outputs') / args.dataset
    res_dir = Path('results') / args.dataset
    res_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)

    sel = json.loads((out_root / 'slices.json').read_text())
    patients = list(sel)
    present = {d.name for d in out_root.iterdir() if d.is_dir()}
    if args.all:
        methods = ['ldct'] + [m for m in ORDER[1:] if m in present] + sorted(present - set(ORDER))
    else:
        methods = ['ldct'] + [m for m in ORDER[1:] if m in present]
        missing = [m for m in ORDER[1:] if m not in present]
        if missing:
            print(f'  not yet available: {missing}')
        extra = sorted(present - set(ORDER))
        if extra:
            print(f'  ignored folders (not in the final method list; use --all): {extra}')

    rows, runtime_rows = [], []
    for p in patients:
        idx = sel[p]
        ld_all = np.load(data_dir / f'{p}_ldct.npy', mmap_mode='r')
        nd_all = np.load(data_dir / f'{p}_ndct.npy', mmap_mode='r')
        for m in methods:
            if m == 'ldct':
                preds = np.stack([ld_all[i] for i in idx])
            else:
                f = out_root / m / f'{p}.npy'
                if not f.exists():
                    print(f'  missing: {m}/{p}')
                    continue
                preds = np.load(f)
                if preds.shape[0] != len(idx):
                    raise RuntimeError(f'{m}/{p}: {preds.shape[0]} slices, expected {len(idx)}')
                meta_f = out_root / m / f'{p}_meta.json'
                if meta_f.exists():
                    meta = json.loads(meta_f.read_text())
                    for t in meta.get('runtime_s', []):
                        runtime_rows.append((m, p, t, meta.get('hardware', '')))
            for k, i in enumerate(idx):
                rows.append(dict(method=m, patient=p, slice=i, **metrics(preds[k], nd_all[i])))

    # per-slice
    with open(res_dir / 'per_slice.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # summary table
    def vals(m, p, key):
        return np.array([r[key] for r in rows if r['method'] == m and r['patient'] == p])

    table = []
    for m in methods:
        rec = {'method': m}
        for p in patients:
            for key in KEYS:
                v = vals(m, p, key)
                rec[f'{p}_{key}_mean'] = float(v.mean()) if v.size else np.nan
                rec[f'{p}_{key}_std'] = float(v.std(ddof=1)) if v.size > 1 else np.nan
        for key in KEYS:
            allv = np.array([r[key] for r in rows if r['method'] == m])
            rec[f'all_{key}_mean'] = float(allv.mean()) if allv.size else np.nan
            rec[f'all_{key}_std'] = float(allv.std(ddof=1)) if allv.size > 1 else np.nan
        table.append(rec)
    with open(res_dir / 'table.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)

    def write_md(fname, kp, ks, kr, title):
        with open(res_dir / fname, 'w', encoding='utf-8') as f:
            f.write(f'{title}\n\n')
            cols = patients + ['all']
            f.write('| Method | ' + ' | '.join(f'{c} PSNR | {c} SSIM | {c} RMSE (HU)' for c in cols) + ' |\n')
            f.write('|' + '---|' * (1 + 3 * len(cols)) + '\n')
            for rec in table:
                cells = []
                for c in cols:
                    cells += [f"{rec[f'{c}_{kp}_mean']:.2f}±{rec[f'{c}_{kp}_std']:.2f}",
                              f"{rec[f'{c}_{ks}_mean']:.4f}±{rec[f'{c}_{ks}_std']:.4f}",
                              f"{rec[f'{c}_{kr}_mean']:.2f}±{rec[f'{c}_{kr}_std']:.2f}"]
                f.write(f"| {DISPLAY.get(rec['method'], rec['method'])} | " + ' | '.join(cells) + ' |\n')

    write_md('table_full.md', 'psnr', 'ssim', 'rmse_hu', 'Full HU range [-1024, 3072]')
    write_md('table_window.md', 'psnr_w', 'ssim_w', 'rmse_w_hu', 'Soft-tissue window [-160, 240] HU')

    # paired tests vs SPSTF, pooled over all slices (pairs matched by patient and slice)
    if REF in methods:
        key = lambda r: (r['patient'], r['slice'])
        tt = []
        for metric in ('psnr', 'ssim', 'psnr_w', 'ssim_w'):
            ref = {key(r): r[metric] for r in rows if r['method'] == REF}
            block = []
            for m in methods:
                if m == REF:
                    continue
                other = {key(r): r[metric] for r in rows if r['method'] == m}
                common = sorted(set(ref) & set(other))
                a = np.array([ref[k] for k in common])
                b = np.array([other[k] for k in common])
                t, p_t = stats.ttest_rel(a, b)
                try:
                    _, p_w = stats.wilcoxon(a, b)
                except ValueError:
                    p_w = np.nan
                block.append(dict(metric=metric, method=m, n_pairs=len(common),
                                  mean_diff=float((a - b).mean()), t_stat=float(t),
                                  p_ttest=float(p_t), p_wilcoxon=float(p_w)))
            adj = holm(np.array([r['p_ttest'] for r in block]))
            for r, pa in zip(block, adj):
                r['p_ttest_holm'] = float(pa)
            tt += block
        with open(res_dir / 'ttest.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(tt[0]))
            w.writeheader()
            w.writerows(tt)

    # runtime
    with open(res_dir / 'runtime.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['method', 'hardware', 'mean_s_per_slice', 'std_s', 'n_slices'])
        for m in [m for m in methods if m in {r[0] for r in runtime_rows}]:
            t = np.array([r[2] for r in runtime_rows if r[0] == m])
            hw = next(r[3] for r in runtime_rows if r[0] == m)
            w.writerow([m, hw, f'{t.mean():.3f}', f'{t.std(ddof=1):.3f}', t.size])

    print(open(res_dir / 'table_full.md', encoding='utf-8').read())
    print(open(res_dir / 'table_window.md', encoding='utf-8').read())
    if (res_dir / 'ttest.csv').exists():
        print(open(res_dir / 'ttest.csv').read())
    print(open(res_dir / 'runtime.csv').read())
    print(f'All results written to {res_dir}')


if __name__ == '__main__':
    main()
