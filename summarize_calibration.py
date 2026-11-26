"""
summarize_calibration.py
------------------------
Compares calibration runs (training patients only) and reports, for each
method, the setting with the highest mean PSNR. Reads results/<dataset>/per_slice.csv
written by evaluate.py.

Usage:
  python summarize_calibration.py calib_s100 calib_s074
  python summarize_calibration.py calib_f2n_200 calib_f2n_233 ... calib_f2n_500
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def main():
    datasets = sys.argv[1:]
    if not datasets:
        sys.exit(__doc__)
    scores = defaultdict(dict)          # method -> dataset -> (psnr, ssim, n)
    for d in datasets:
        f = Path('results') / d / 'per_slice.csv'
        if not f.exists():
            print(f'missing {f} (run evaluate.py --dataset {d})')
            continue
        rows = list(csv.DictReader(open(f)))
        for m in sorted({r['method'] for r in rows}):
            ps = np.array([float(r['psnr']) for r in rows if r['method'] == m])
            ss = np.array([float(r['ssim']) for r in rows if r['method'] == m])
            scores[m][d] = (ps.mean(), ss.mean(), ps.size)

    print(f'{"method":8s} ' + ' '.join(f'{d:>16s}' for d in datasets) + '   best')
    for m, per in scores.items():
        if m == 'ldct':
            continue
        cells = [f'{per[d][0]:7.3f}/{per[d][1]:.4f}' if d in per else f'{"-":>16s}' for d in datasets]
        best = max(per, key=lambda d: per[d][0])
        print(f'{m:8s} ' + ' '.join(f'{c:>16s}' for c in cells) + f'   {best}')
    if 'ldct' in scores:
        d0 = next(iter(scores['ldct']))
        print(f'(LDCT input: {scores["ldct"][d0][0]:.3f} dB / {scores["ldct"][d0][1]:.4f})')
    print('Cells: mean PSNR (dB) / mean SSIM over all calibration slices.')


if __name__ == '__main__':
    main()
