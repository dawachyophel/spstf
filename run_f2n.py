"""
run_f2n.py
----------
Runs Filter2Noise (F2N; Sun et al., J. Med. Imaging 13(2):024004, 2026,
doi:10.1117/1.JMI.13.2.024004) on the shared test slices and saves the outputs
in the same layout as run_methods.py, so evaluate.py scores it identically.

F2N is zero-shot: for EACH slice a new two-stage model (F2N-S2, ~3.6k
parameters) is trained with the self-supervised loss on that slice alone, and
then applied to it. The NDCT image is never used.

Settings follow the authors' code (filter2noise.py, main()):
  DenoisingPipeline(num_stages=2, patch_size=8), AdamW(lr=1e-3, wd=0.01),
  OneCycleLR(max_lr=1e-3), 500 iterations, seed 77.
lambda (edge-loss weight) was chosen on the TRAINING patients only: 15 values
between 0 and 500 on two slices per training patient (10 slices), scored with
evaluate.py and summarize_calibration.py. lambda = 200 gave the highest mean
full-range PSNR (47.59 dB) and was then fixed for every test set.

Usage:
  python run_f2n.py --lam 200 --dataset calib_f2n_200 --patients L096 L109 L192 L286 L310 --n_slices 2 --spread
  python run_f2n.py --lam 200                                  (test patients, first 20 slices)
  python run_f2n.py --lam 200 --dataset mayo2016_spread --spread
  python run_f2n.py --lam 200 --dataset mayo2020 --data_dir data\\mayo2020 --patients C002 C016 C021 L014 L019 L075 --spread
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import OneCycleLR

DEFAULT_F2N_DIR = r'D:\LDCT_Research\methods\10_Filter2Noise'
DEFAULT_PATIENTS = ['L067', 'L143', 'L291', 'L333']


def load_f2n(repo):
    sys.path.insert(0, str(repo))
    import filter2noise as f2n
    return f2n


def denoise_slice(f2n, img, device, lam, epochs, seed):
    f2n.setup_environment(seed)
    noisy = f2n.prepare_image(img.astype(np.float32), device)
    model = f2n.DenoisingPipeline(num_stages=2, patch_size=8).to(device)
    with torch.no_grad():
        model(noisy)                      # initialise the lazy layers
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    scheduler = OneCycleLR(optimizer, max_lr=0.001, epochs=epochs, steps_per_epoch=1)
    loss_fn = f2n.LossFunction(device, lambda_=lam)
    f2n.train_model(model, noisy, loss_fn, optimizer, scheduler, epochs=epochs)
    model.eval()
    with torch.no_grad():
        out = f2n.restore_image(model(noisy))
    return np.clip(out, 0, 1).astype(np.float32)


def get_slices(out_root, data_dir, patients, n_slices, spread):
    path = out_root / 'slices.json'
    sel = json.loads(path.read_text()) if path.exists() else {}
    changed = False
    for p in patients:
        if p not in sel:
            n_total = np.load(data_dir / f'{p}_ldct.npy', mmap_mode='r').shape[0]
            if spread:
                sel[p] = sorted(set(np.linspace(0, n_total - 1, n_slices).astype(int).tolist()))
            else:
                sel[p] = list(range(min(n_slices, n_total)))
            changed = True
    if changed:
        out_root.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(sel, indent=2))
    return sel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lam', type=float, required=True, help='edge-loss weight (200 in the paper)')
    ap.add_argument('--dataset', default='mayo2016')
    ap.add_argument('--data_dir', default=str(Path('data') / 'patients'))
    ap.add_argument('--patients', nargs='+', default=DEFAULT_PATIENTS)
    ap.add_argument('--n_slices', type=int, default=20)
    ap.add_argument('--spread', action='store_true')
    ap.add_argument('--epochs', type=int, default=500)
    ap.add_argument('--seed', type=int, default=77)
    ap.add_argument('--f2n_dir', default=DEFAULT_F2N_DIR)
    ap.add_argument('--method_name', default='f2n')
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args()

    f2n = load_f2n(args.f2n_dir)
    f2n.setup_logger()
    f2n.logger.remove()                   # silence per-epoch logging
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    hw = torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'
    print(f'F2N on {hw}, lambda={args.lam}, epochs={args.epochs}')

    data_dir = Path(args.data_dir)
    out_root = Path('outputs') / args.dataset
    sel = get_slices(out_root, data_dir, args.patients, args.n_slices, args.spread)
    mdir = out_root / args.method_name
    mdir.mkdir(parents=True, exist_ok=True)

    for p in args.patients:
        out_path = mdir / f'{p}.npy'
        if out_path.exists() and not args.overwrite:
            print(f'[f2n] {p}: exists, skipped')
            continue
        ld_all = np.load(data_dir / f'{p}_ldct.npy', mmap_mode='r')
        outs, times = [], []
        for k, i in enumerate(sel[p]):
            ld = np.asarray(ld_all[i], dtype=np.float32)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            outs.append(denoise_slice(f2n, ld, device, args.lam, args.epochs, args.seed))
            if device.type == 'cuda':
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
            print(f'[f2n] {p} slice {k + 1}/{len(sel[p])}  {times[-1]:.1f}s')
        np.save(out_path, np.stack(outs))
        meta = {'method': 'Filter2Noise (F2N-S2)', 'patient': p, 'slice_indices': sel[p],
                'runtime_s': times, 'hardware': hw, 'uses_ndct': False,
                'lambda': args.lam, 'epochs': args.epochs, 'seed': args.seed,
                'note': 'runtime includes per-image self-supervised training'}
        (mdir / f'{p}_meta.json').write_text(json.dumps(meta, indent=2))
        print(f'[f2n] {p}: saved {out_path}  mean {np.mean(times):.1f}s/slice')


if __name__ == '__main__':
    main()
