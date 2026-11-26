"""
ctformer_split.py
-----------------
Retrains CTformer (Wang et al., 2023) on the leakage-free patient split and
exports its outputs in the shared outputs/<dataset>/<method>/ format.

Training recipe copied from D:\\LDCT_Research\\scripts\\train_comparison_methods.py:
  CTformer(img_size=64, tokens_type='performer', embed_dim=64, depth=1,
           num_heads=8, kernel=8, stride=4, mlp_ratio=2., token_dim=64)
  64x64 random patches, 8 per slice, batch 16, Adam(lr=1e-4, wd=1e-5), MSE,
  grad-clip 1.0, ReduceLROnPlateau(max, 0.5, patience=8, min 1e-6), 150 epochs,
  validation every 5 epochs (PSNR in the [-160, 240] HU window, 20 slices).
Only the data differ:
  train : data\\split\\train_*.npy   (L096, L109, L192, L286, L310)
  val   : data\\split\\val_*.npy     (L506)  -> checkpoint selection only
  test  : never used during training; denoised once by `export`.

Usage:
  python ctformer_split.py train
  python ctformer_split.py export                                   (Mayo-2016 test slices)
  python ctformer_split.py export --dataset mayo2020 --data_dir data\\mayo2020
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from skimage.metrics import peak_signal_noise_ratio as psnr
from torch.utils.data import DataLoader, Dataset

METHODS_PATH = r'D:\LDCT_Research\methods'
CKPT_DIR = Path('checkpoints') / 'ctformer_split'
TRUNC_MIN, TRUNC_MAX = -160.0, 240.0
NORM_MIN, NORM_MAX = -1024.0, 3072.0


def to_metric(x):
    hu = x * (NORM_MAX - NORM_MIN) + NORM_MIN
    return np.clip((np.clip(hu, TRUNC_MIN, TRUNC_MAX) - TRUNC_MIN) / (TRUNC_MAX - TRUNC_MIN), 0, 1)


def load_ctformer():
    sys.path.insert(0, os.path.join(METHODS_PATH, '06_CTformer'))
    from CTformer import CTformer
    return CTformer(img_size=64, tokens_type='performer', embed_dim=64, depth=1,
                    num_heads=8, kernel=8, stride=4, mlp_ratio=2., token_dim=64)


def ctformer_split(arr, patch_size=64, stride=32):
    arr = nn.functional.pad(arr, (16, 16, 16, 16), 'constant', 0)
    _, _, h, w = arr.shape
    num = h // stride - 1
    arrs = torch.zeros(num * num, 1, patch_size, patch_size, device=arr.device)
    for i in range(num):
        for j in range(num):
            arrs[i * num + j, 0] = arr[0, 0, i * stride:i * stride + patch_size,
                                       j * stride:j * stride + patch_size]
    return arrs


def ctformer_agg(arrs, size=512, stride=32):
    arr = torch.zeros(size, size, device=arrs.device)
    num = size // stride
    for i in range(num):
        for j in range(num):
            arr[i * stride:(i + 1) * stride, j * stride:(j + 1) * stride] = arrs[i * num + j, :, 16:48, 16:48]
    return arr.unsqueeze(0).unsqueeze(1)


@torch.no_grad()
def infer_full(model, img, device):
    x = torch.tensor(img).float().unsqueeze(0).unsqueeze(0).to(device)
    arrs = ctformer_split(x)
    for s in range(0, arrs.shape[0], 64):
        arrs[s:s + 64] = model(arrs[s:s + 64])
    return np.clip(ctformer_agg(arrs, x.shape[-1], 32).squeeze().cpu().numpy(), 0, 1)


class PatchDataset(Dataset):
    def __init__(self, ldct, ndct, patch_size=64, patches_per_slice=8):
        self.ldct, self.ndct, self.p, self.pps = ldct, ndct, patch_size, patches_per_slice

    def __len__(self):
        return len(self.ldct) * self.pps

    def __getitem__(self, idx):
        sl, p = idx // self.pps, self.p
        H, W = self.ldct.shape[1:]
        r, c = np.random.randint(0, H - p), np.random.randint(0, W - p)
        return (torch.tensor(self.ldct[sl, r:r + p, c:c + p]).unsqueeze(0).float(),
                torch.tensor(self.ndct[sl, r:r + p, c:c + p]).unsqueeze(0).float())


def train(args):
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    split = Path('data') / 'split'
    tr_l, tr_n = np.load(split / 'train_ldct.npy'), np.load(split / 'train_ndct.npy')
    va_l, va_n = np.load(split / 'val_ldct.npy'), np.load(split / 'val_ndct.npy')
    manifest = json.loads((split / 'split_manifest.json').read_text())
    print(f'Train {tr_l.shape} from {manifest["train"]} | Val {va_l.shape} from {manifest["val"]} | {device}')

    model = load_ctformer().to(device)
    print(f'Parameters: {sum(p.numel() for p in model.parameters()):,}')
    opt = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    sched = optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', factor=0.5, patience=8, min_lr=1e-6)
    loader = DataLoader(PatchDataset(tr_l, tr_n), batch_size=16, shuffle=True,
                        num_workers=0, pin_memory=True)
    crit = nn.MSELoss()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    best, best_ep, log = 0.0, 0, []
    val_idx = np.linspace(0, len(va_l) - 1, 20).astype(int)

    for ep in range(1, args.epochs + 1):
        model.train(); tot = 0.0; t0 = time.time()
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); tot += loss.item()
        msg = f'Epoch {ep:3d}/{args.epochs} | loss {tot / len(loader):.6f} | {time.time() - t0:.0f}s'
        if ep % 5 == 0:
            model.eval()
            v = float(np.mean([psnr(to_metric(va_n[i]), to_metric(infer_full(model, va_l[i], device)),
                                    data_range=1.0) for i in val_idx]))
            sched.step(v)
            msg += f' | val PSNR {v:.2f} dB | lr {opt.param_groups[0]["lr"]:.1e}'
            if v > best:
                best, best_ep = v, ep
                torch.save(model.state_dict(), CKPT_DIR / 'ctformer_split_best.pth')
                msg += '  (best saved)'
            log.append({'epoch': ep, 'loss': tot / len(loader), 'val_psnr': v})
        print(msg)
        torch.save(model.state_dict(), CKPT_DIR / 'ctformer_split_last.pth')
    (CKPT_DIR / 'train_log.json').write_text(json.dumps(
        {'best_val_psnr': best, 'best_epoch': best_ep, 'train_patients': manifest['train'],
         'val_patients': manifest['val'], 'seed': args.seed, 'log': log}, indent=2))
    print(f'Done. Best val PSNR {best:.2f} dB at epoch {best_ep}')


def export(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    hw = torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'
    model = load_ctformer().to(device)
    model.load_state_dict(torch.load(CKPT_DIR / 'ctformer_split_best.pth', map_location=device))
    model.eval()
    out_root = Path('outputs') / args.dataset
    sel = json.loads((out_root / 'slices.json').read_text())
    mdir = out_root / 'ctformer'
    mdir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)
    for p, idx in sel.items():
        ld_all = np.load(data_dir / f'{p}_ldct.npy', mmap_mode='r')
        outs, times = [], []
        for i in idx:
            if device.type == 'cuda':
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            outs.append(infer_full(model, np.asarray(ld_all[i], dtype=np.float32), device).astype(np.float32))
            if device.type == 'cuda':
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        np.save(mdir / f'{p}.npy', np.stack(outs))
        (mdir / f'{p}_meta.json').write_text(json.dumps(
            {'method': 'CTformer (retrained, patient-wise split)', 'patient': p, 'slice_indices': idx,
             'runtime_s': times, 'hardware': hw, 'uses_ndct': False,
             'checkpoint': str(CKPT_DIR / 'ctformer_split_best.pth')}, indent=2))
        print(f'[ctformer] {p}: {len(idx)} slices, mean {np.mean(times):.2f}s/slice')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['train', 'export'])
    ap.add_argument('--epochs', type=int, default=150)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--dataset', default='mayo2016')
    ap.add_argument('--data_dir', default=str(Path('data') / 'patients'))
    args = ap.parse_args()
    train(args) if args.mode == 'train' else export(args)


if __name__ == '__main__':
    main()
