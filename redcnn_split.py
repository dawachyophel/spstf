"""
redcnn_split.py
---------------
Retrains RED-CNN (Chen et al., IEEE TMI 36(12):2524-2535, 2017) on the leakage-free
patient split and exports its outputs in the shared outputs/<dataset>/<method>/ format.

Network: RED_CNN from D:\\LDCT_Research\\methods\\02_RED-CNN\\networks.py (unchanged).
Training recipe copied from train_redcnn_mayo.py:
  64x64 random patches, 10 per slice, batch 16, Adam(lr=1e-4), MSE,
  StepLR(step 30, gamma 0.5), 100 epochs.
Only the data and the checkpoint rule differ from that script:
  train : data\\split\\train_*.npy   (L096, L109, L192, L286, L310)
  val   : data\\split\\val_*.npy     (L506) -> checkpoint selection every 5 epochs,
          windowed PSNR on 20 slices (the old script trained on L506 and kept the
          lowest training loss)
  test  : never used during training; denoised once by `export`.

Usage:
  python redcnn_split.py train
  python redcnn_split.py export
  python redcnn_split.py export --dataset mayo2016_spread
  python redcnn_split.py export --dataset mayo2020 --data_dir data\\mayo2020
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

REDCNN_DIR = r'D:\LDCT_Research\methods\02_RED-CNN'
CKPT_DIR = Path('checkpoints') / 'redcnn_split'
TRUNC_MIN, TRUNC_MAX = -160.0, 240.0
NORM_MIN, NORM_MAX = -1024.0, 3072.0


def to_metric(x):
    hu = x * (NORM_MAX - NORM_MIN) + NORM_MIN
    return np.clip((np.clip(hu, TRUNC_MIN, TRUNC_MAX) - TRUNC_MIN) / (TRUNC_MAX - TRUNC_MIN), 0, 1)


def load_model():
    sys.path.insert(0, REDCNN_DIR)
    from networks import RED_CNN
    return RED_CNN()


@torch.no_grad()
def infer_full(model, img, device):
    x = torch.tensor(np.asarray(img, dtype=np.float32)).unsqueeze(0).unsqueeze(0).to(device)
    return np.clip(model(x).squeeze().cpu().numpy(), 0, 1)


class PatchDataset(Dataset):
    def __init__(self, ldct, ndct, patch_size=64, patches_per_slice=10):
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

    model = load_model().to(device)
    print(f'Parameters: {sum(p.numel() for p in model.parameters()):,}')
    opt = optim.Adam(model.parameters(), lr=1e-4)
    sched = optim.lr_scheduler.StepLR(opt, step_size=30, gamma=0.5)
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
            opt.step(); tot += loss.item()
        sched.step()
        msg = f'Epoch {ep:3d}/{args.epochs} | loss {tot / len(loader):.6f} | {time.time() - t0:.0f}s'
        if ep % 5 == 0:
            model.eval()
            v = float(np.mean([psnr(to_metric(va_n[i]), to_metric(infer_full(model, va_l[i], device)),
                                    data_range=1.0) for i in val_idx]))
            msg += f' | val PSNR {v:.2f} dB | lr {opt.param_groups[0]["lr"]:.1e}'
            if v > best:
                best, best_ep = v, ep
                torch.save(model.state_dict(), CKPT_DIR / 'redcnn_split_best.pth')
                msg += '  (best saved)'
            log.append({'epoch': ep, 'loss': tot / len(loader), 'val_psnr': v})
        print(msg)
        torch.save(model.state_dict(), CKPT_DIR / 'redcnn_split_last.pth')
    (CKPT_DIR / 'train_log.json').write_text(json.dumps(
        {'best_val_psnr': best, 'best_epoch': best_ep, 'train_patients': manifest['train'],
         'val_patients': manifest['val'], 'seed': args.seed, 'log': log}, indent=2))
    print(f'Done. Best val PSNR {best:.2f} dB at epoch {best_ep}')


def export(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    hw = torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'
    model = load_model().to(device)
    model.load_state_dict(torch.load(CKPT_DIR / 'redcnn_split_best.pth', map_location=device))
    model.eval()
    out_root = Path('outputs') / args.dataset
    sel = json.loads((out_root / 'slices.json').read_text())
    mdir = out_root / 'redcnn'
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
            {'method': 'RED-CNN (Chen et al. 2017), retrained on the patient-wise split', 'patient': p, 'slice_indices': idx,
             'runtime_s': times, 'hardware': hw, 'uses_ndct': False,
             'checkpoint': str(CKPT_DIR / 'redcnn_split_best.pth')}, indent=2))
        print(f'[redcnn] {p}: {len(idx)} slices, mean {np.mean(times):.2f}s/slice')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['train', 'export'])
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--dataset', default='mayo2016')
    ap.add_argument('--data_dir', default=str(Path('data') / 'patients'))
    args = ap.parse_args()
    train(args) if args.mode == 'train' else export(args)


if __name__ == '__main__':
    main()
