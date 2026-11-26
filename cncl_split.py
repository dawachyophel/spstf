"""
cncl_split.py
-------------
CNCL (Content-Noise Complementary Learning; Geng et al., IEEE TMI 41(2):407-419, 2022)
trained on the leakage-free patient split and exported in the shared
outputs/<dataset>/<method>/ format.

Official code: https://github.com/gengmufeng/CNCL-denoising
The network (GeneratorUNet = content U-Net + noise U-Net + 1x1 fusion, PatchGAN
Discriminator) is imported unchanged from the official code/model.py.

Official recipe kept:
  loss_G = LSGAN(PatchGAN) + 100 * L1([content, noise] , [clean, noisy - clean])
  loss_D = 0.5 * (LSGAN(real) + LSGAN(fake)), discriminator conditioned on the input
  Adam(lr=2e-5, betas=(0.5, 0.999)), weights_init_normal, per-image normalisation
  using the statistics of the noisy slice (the same statistics de-normalise the output).
Adaptations (reported in the manuscript):
  * the released loader divides by the variance; we divide by the standard deviation
    (--norm var restores the original). With our [0, 1] intensities the variance is
    about 0.02, so variance scaling inflates values about 7-fold beyond z-scoring.
  * random 256x256 crops (statistics still taken from the full slice), batch 2,
    mixed precision, to fit an 8 GB GPU (official: full 512x512 slices, batch 2).
  * 100 epochs with checkpoint selection on the validation patient (official: 300
    epochs, the last checkpoint is used; no validation set is described).
Data:
  train : data\\patients\\<ID>_*.npy for the train patients in split_manifest.json
  val   : the validation patient (L506), 20 evenly spaced slices, windowed PSNR
  test  : never used during training; denoised once by `export`.

Usage:
  python cncl_split.py train --repo D:\\LDCT_Research\\methods\\CNCL
  python cncl_split.py export --repo ...
  python cncl_split.py export --repo ... --dataset mayo2020 --data_dir data\\mayo2020
"""

import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio as psnr
from torch.utils.data import DataLoader, Dataset

DEFAULT_REPO = r'D:\LDCT_Research\methods\CNCL'
CKPT_DIR = Path('checkpoints') / 'cncl_split'
TRUNC_MIN, TRUNC_MAX = -160.0, 240.0
NORM_MIN, NORM_MAX = -1024.0, 3072.0


def to_metric(x):
    hu = x * (NORM_MAX - NORM_MIN) + NORM_MIN
    return np.clip((np.clip(hu, TRUNC_MIN, TRUNC_MAX) - TRUNC_MIN) / (TRUNC_MAX - TRUNC_MIN), 0, 1)


def find_model_py(repo):
    repo = Path(repo)
    hits = [p for p in repo.rglob('model.py') if 'GeneratorUNet' in p.read_text(errors='ignore')]
    if not hits:
        raise SystemExit(f'No model.py with GeneratorUNet under {repo}. Unzip the CNCL repo there or pass --repo.')
    return hits[0]


def load_official(repo):
    path = find_model_py(repo)
    spec = importlib.util.spec_from_file_location('cncl_official_model', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, path


def stats(img, norm):
    m = float(img.mean())
    s = float(img.var()) if norm == 'var' else float(img.std())
    return m, max(s, 1e-8)


class SliceDataset(Dataset):
    """Random crops; normalisation statistics come from the full noisy slice (official)."""

    def __init__(self, ldct, ndct, crop, norm):
        self.ldct, self.ndct, self.crop, self.norm = ldct, ndct, crop, norm
        self.st = [stats(np.asarray(s, dtype=np.float32), norm) for s in ldct]

    def __len__(self):
        return len(self.ldct)

    def __getitem__(self, i):
        m, s = self.st[i]
        H, W = self.ldct.shape[1:]
        c = self.crop
        r = np.random.randint(0, H - c + 1); q = np.random.randint(0, W - c + 1)
        x = (np.asarray(self.ldct[i, r:r + c, q:q + c], dtype=np.float32) - m) / s
        y = (np.asarray(self.ndct[i, r:r + c, q:q + c], dtype=np.float32) - m) / s
        if np.random.rand() < 0.5:
            x, y = x[:, ::-1], y[:, ::-1]
        x, y = np.ascontiguousarray(x), np.ascontiguousarray(y)
        target = np.stack([y, x - y])          # [content, noise]
        return torch.from_numpy(x[None]), torch.from_numpy(target)


@torch.no_grad()
def infer_slice(G, img, device, norm, amp):
    img = np.asarray(img, dtype=np.float32)
    m, s = stats(img, norm)
    x = torch.from_numpy((img - m) / s)[None, None].to(device)
    with torch.autocast(device.type, enabled=amp and device.type == 'cuda'):
        out = G(x)
    return np.clip(out[0, 0].float().cpu().numpy() * s + m, 0, 1).astype(np.float32)


def load_patients(pids, data_dir):
    ld = np.concatenate([np.load(data_dir / f'{p}_ldct.npy') for p in pids]).astype(np.float32)
    nd = np.concatenate([np.load(data_dir / f'{p}_ndct.npy') for p in pids]).astype(np.float32)
    return ld, nd


def train(args):
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.benchmark = True
    mod, path = load_official(args.repo)
    print(f'Official model: {path}')
    manifest = json.loads((Path('data') / 'split' / 'split_manifest.json').read_text())
    pdir = Path('data') / 'patients'
    tr_l, tr_n = load_patients(manifest['train'], pdir)
    va_l, va_n = load_patients(manifest['val'], pdir)
    print(f'Train {tr_l.shape} from {manifest["train"]} | Val {va_l.shape} from {manifest["val"]} | {device}')

    G, D = mod.GeneratorUNet().to(device), mod.Discriminator().to(device)
    G.apply(mod.weights_init_normal); D.apply(mod.weights_init_normal)
    print(f'Generator parameters: {sum(p.numel() for p in G.parameters()):,}')
    optG = torch.optim.Adam(G.parameters(), lr=args.lr, betas=(0.5, 0.999))
    optD = torch.optim.Adam(D.parameters(), lr=args.lr, betas=(0.5, 0.999))
    mse, l1 = torch.nn.MSELoss(), torch.nn.L1Loss()
    amp = args.amp and device.type == 'cuda'
    scG = torch.amp.GradScaler('cuda', enabled=amp); scD = torch.amp.GradScaler('cuda', enabled=amp)
    loader = DataLoader(SliceDataset(tr_l, tr_n, args.crop, args.norm), batch_size=args.bs,
                        shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    val_idx = np.linspace(0, len(va_l) - 1, 20).astype(int)
    best, best_ep, log, start = -1.0, 0, [], 1

    if args.resume and (CKPT_DIR / 'last.pth').exists():
        ck = torch.load(CKPT_DIR / 'last.pth', map_location=device)
        G.load_state_dict(ck['G']); D.load_state_dict(ck['D'])
        optG.load_state_dict(ck['optG']); optD.load_state_dict(ck['optD'])
        best, best_ep, log, start = ck['best'], ck['best_ep'], ck['log'], ck['epoch'] + 1
        print(f'Resumed at epoch {start}, best {best:.2f} dB (epoch {best_ep})')

    for ep in range(start, args.epochs + 1):
        G.train(); D.train(); t0 = time.time(); sg = sp = sd = 0.0
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            # generator
            optG.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=amp):
                fake = G(x)
                pf = D(fake, x)
                l_gan = mse(pf.float(), torch.ones_like(pf, dtype=torch.float32))
                l_pix = l1(fake.float(), y)
                lG = l_gan + args.lambda_pixel * l_pix
            scG.scale(lG).backward(); scG.step(optG); scG.update()
            # discriminator
            optD.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=amp):
                pr = D(y, x); pf = D(fake.detach(), x)
                lD = 0.5 * (mse(pr.float(), torch.ones_like(pr, dtype=torch.float32)) +
                            mse(pf.float(), torch.zeros_like(pf, dtype=torch.float32)))
            scD.scale(lD).backward(); scD.step(optD); scD.update()
            sg += lG.item(); sp += l_pix.item(); sd += lD.item()
        n = len(loader)
        msg = f'Epoch {ep:3d}/{args.epochs} | G {sg / n:.4f} (L1 {sp / n:.4f}) | D {sd / n:.4f} | {time.time() - t0:.0f}s'
        if ep % args.val_every == 0:
            G.eval()
            v = float(np.mean([psnr(to_metric(va_n[i]), to_metric(infer_slice(G, va_l[i], device, args.norm, amp)),
                                    data_range=1.0) for i in val_idx]))
            msg += f' | val PSNR {v:.2f} dB'
            if v > best:
                best, best_ep = v, ep
                torch.save(G.state_dict(), CKPT_DIR / 'cncl_split_best.pth')
                msg += '  (best saved)'
            log.append({'epoch': ep, 'loss_G': sg / n, 'l1': sp / n, 'loss_D': sd / n, 'val_psnr': v})
        print(msg, flush=True)
        torch.save({'G': G.state_dict(), 'D': D.state_dict(), 'optG': optG.state_dict(), 'optD': optD.state_dict(),
                    'epoch': ep, 'best': best, 'best_ep': best_ep, 'log': log}, CKPT_DIR / 'last.pth')
    (CKPT_DIR / 'train_log.json').write_text(json.dumps(
        {'best_val_psnr': best, 'best_epoch': best_ep, 'train_patients': manifest['train'],
         'val_patients': manifest['val'], 'seed': args.seed, 'crop': args.crop, 'batch': args.bs,
         'norm': args.norm, 'amp': amp, 'lr': args.lr, 'lambda_pixel': args.lambda_pixel,
         'official_model_py': str(path), 'log': log}, indent=2))
    print(f'Done. Best val PSNR {best:.2f} dB at epoch {best_ep}')


def export(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    hw = torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'
    mod, _ = load_official(args.repo)
    G = mod.GeneratorUNet().to(device)
    G.load_state_dict(torch.load(CKPT_DIR / 'cncl_split_best.pth', map_location=device))
    G.eval()
    amp = args.amp and device.type == 'cuda'
    out_root = Path('outputs') / args.dataset
    sel = json.loads((out_root / 'slices.json').read_text())
    mdir = out_root / 'cncl'; mdir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)
    infer_slice(G, np.load(data_dir / f'{next(iter(sel))}_ldct.npy', mmap_mode='r')[0], device, args.norm, amp)  # warm-up
    for p, idx in sel.items():
        ld_all = np.load(data_dir / f'{p}_ldct.npy', mmap_mode='r')
        outs, times = [], []
        for i in idx:
            if device.type == 'cuda': torch.cuda.synchronize()
            t0 = time.perf_counter()
            outs.append(infer_slice(G, ld_all[i], device, args.norm, amp))
            if device.type == 'cuda': torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        np.save(mdir / f'{p}.npy', np.stack(outs))
        (mdir / f'{p}_meta.json').write_text(json.dumps(
            {'method': 'CNCL (Geng et al. 2022), retrained on the patient-wise split', 'patient': p,
             'slice_indices': idx, 'runtime_s': times, 'hardware': hw, 'uses_ndct': False,
             'checkpoint': str(CKPT_DIR / 'cncl_split_best.pth'), 'norm': args.norm}, indent=2))
        print(f'[cncl] {p}: {len(idx)} slices, mean {np.mean(times):.3f}s/slice')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['train', 'export'])
    ap.add_argument('--repo', default=DEFAULT_REPO)
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--val_every', type=int, default=5)
    ap.add_argument('--bs', type=int, default=2)
    ap.add_argument('--crop', type=int, default=256)
    ap.add_argument('--lr', type=float, default=2e-5)
    ap.add_argument('--lambda_pixel', type=float, default=100.0)
    ap.add_argument('--norm', choices=['std', 'var'], default='std')
    ap.add_argument('--no_amp', dest='amp', action='store_false')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--dataset', default='mayo2016')
    ap.add_argument('--data_dir', default=str(Path('data') / 'patients'))
    args = ap.parse_args()
    train(args) if args.mode == 'train' else export(args)


if __name__ == '__main__':
    main()
