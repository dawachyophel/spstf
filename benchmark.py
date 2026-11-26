"""
benchmark.py
------------
Clean runtime benchmark: every method is timed alone, on the same slices, on an
otherwise idle machine. Only timing is measured here (no metrics).

Slices: the first listed slice of each Mayo-2016 test patient (4) plus one
Mayo-2020 chest (C002) and one abdomen (L014) slice, taken from slices.json.
Each method gets one untimed warm-up run first.

  spstf          SPSTF, parallel (all CPU cores)
  spstf_serial   SPSTF, serial reference code (Mayo-2016 slices only) -> speed-up
  bm3d, nlm      CPU
  f2n            GPU, includes the per-image self-supervised training (500 iterations)
  ctformer       GPU, inference only (training time is reported separately)

Usage (close other heavy programs first):
  python benchmark.py
  python benchmark.py --methods spstf spstf_serial nlm bm3d     (CPU only)
Output:
  results/benchmark.csv, results/benchmark_hardware.json
"""

import argparse
import csv
import json
import os
import platform
import time
from pathlib import Path

import numpy as np

ALL = ['spstf', 'spstf_serial', 'bm3d', 'nlm', 'redcnn', 'cncl', 'f2n', 'ctformer']


def load_slices():
    sel16 = json.loads(Path('outputs/mayo2016/slices.json').read_text())
    sel20 = json.loads(Path('outputs/mayo2020/slices.json').read_text())
    out = []
    for p in ['L067', 'L143', 'L291', 'L333']:
        out.append(('mayo2016', p, sel16[p][0],
                    np.load(f'data/patients/{p}_ldct.npy', mmap_mode='r')[sel16[p][0]]))
    for p in ['C002', 'L014']:
        i = sel20[p][len(sel20[p]) // 2]
        out.append(('mayo2020', p, i, np.load(f'data/mayo2020/{p}_ldct.npy', mmap_mode='r')[i]))
    return [(d, p, i, np.asarray(x, dtype=np.float64)) for d, p, i, x in out]


def hardware():
    info = {'cpu': platform.processor(), 'logical_cpus': os.cpu_count(),
            'os': platform.platform(), 'python': platform.python_version()}
    try:
        import psutil
        info['ram_gb'] = round(psutil.virtual_memory().total / 1e9, 1)
        info['physical_cores'] = psutil.cpu_count(logical=False)
    except Exception:
        pass
    try:
        import torch
        info['torch'] = torch.__version__
        if torch.cuda.is_available():
            info['gpu'] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return info


def make_runner(method):
    if method in ('spstf', 'spstf_serial'):
        from spstf_improved import denoise_improved
        nt = 1 if method == 'spstf_serial' else None
        return (lambda x: denoise_improved(x, n_threads=nt)), None
    if method in ('bm3d', 'nlm'):
        import run_methods as R
        R.NSIG_SCALE = 1.0 if method == 'bm3d' else 0.74      # calibrated settings
        return (R.run_bm3d if method == 'bm3d' else R.run_nlm), None
    import torch
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    sync = (lambda: torch.cuda.synchronize()) if dev.type == 'cuda' else None
    if method == 'f2n':
        import run_f2n
        f2n = run_f2n.load_f2n(run_f2n.DEFAULT_F2N_DIR)
        f2n.setup_logger(); f2n.logger.remove()
        return (lambda x: run_f2n.denoise_slice(f2n, x.astype(np.float32), dev, 200.0, 500, 77)), sync
    if method == 'ctformer':
        import ctformer_split as C
        model = C.load_ctformer().to(dev)
        model.load_state_dict(torch.load(C.CKPT_DIR / 'ctformer_split_best.pth', map_location=dev))
        model.eval()
        return (lambda x: C.infer_full(model, x.astype(np.float32), dev)), sync
    if method == 'redcnn':
        import redcnn_split as R
        model = R.load_model().to(dev)
        model.load_state_dict(torch.load(R.CKPT_DIR / 'redcnn_split_best.pth', map_location=dev))
        model.eval()
        return (lambda x: R.infer_full(model, x.astype(np.float32), dev)), sync
    if method == 'cncl':
        import cncl_split as N
        mod, _ = N.load_official(N.DEFAULT_REPO)
        G = mod.GeneratorUNet().to(dev)
        G.load_state_dict(torch.load(N.CKPT_DIR / 'cncl_split_best.pth', map_location=dev))
        G.eval()
        return (lambda x: N.infer_slice(G, x, dev, 'std', True)), sync
    raise ValueError(method)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--methods', nargs='+', default=ALL, choices=ALL)
    ap.add_argument('--append', action='store_true',
                    help='merge with the existing results/benchmark.csv instead of replacing it')
    args = ap.parse_args()

    hw = hardware()
    print('Hardware:', json.dumps(hw))
    slices = load_slices()
    rows = []
    for m in args.methods:
        run, sync = make_runner(m)
        todo = [s for s in slices if not (m == 'spstf_serial' and s[0] != 'mayo2016')]
        run(todo[0][3].copy())                              # warm-up, not timed
        for d, p, i, x in todo:
            if sync: sync()
            t0 = time.perf_counter()
            run(x.copy())
            if sync: sync()
            dt = time.perf_counter() - t0
            rows.append(dict(method=m, dataset=d, patient=p, slice=i, seconds=dt))
            print(f'  {m:12s} {d} {p} slice {i}: {dt:8.2f} s')

    Path('results').mkdir(exist_ok=True)
    old = Path('results/benchmark.csv')
    if args.append and old.exists():                # keep earlier rows of methods not re-run
        with open(old, newline='') as f:
            kept = [r for r in csv.DictReader(f) if r['method'] not in args.methods]
        rows = kept + rows
        print(f'Appended to existing benchmark ({len(kept)} earlier rows kept)')
    with open('results/benchmark.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    Path('results/benchmark_hardware.json').write_text(json.dumps(hw, indent=2))

    print(f'\n{"method":13s} {"Mayo-2016 s/slice":>20s} {"Mayo-2020 s/slice":>20s}')
    for m in args.methods:
        cells = []
        for d in ('mayo2016', 'mayo2020'):
            t = np.array([r['seconds'] for r in rows if r['method'] == m and r['dataset'] == d])
            cells.append(f'{t.mean():8.2f} ± {t.std(ddof=1) if t.size > 1 else 0:5.2f}' if t.size else '-')
        print(f'{m:13s} {cells[0]:>20s} {cells[1]:>20s}')
    if {'spstf', 'spstf_serial'} <= set(args.methods):
        a = np.mean([r['seconds'] for r in rows if r['method'] == 'spstf_serial'])
        b = np.mean([r['seconds'] for r in rows if r['method'] == 'spstf' and r['dataset'] == 'mayo2016'])
        print(f'\nSPSTF parallel speed-up on Mayo-2016: {a / b:.1f}x ({hw.get("logical_cpus")} logical CPUs)')
    print('Saved results/benchmark.csv and results/benchmark_hardware.json')


if __name__ == '__main__':
    main()
