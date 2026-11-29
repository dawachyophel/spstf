"""
make_figures.py
---------------
Every manuscript figure, drawn from SAVED outputs and result files only
(no denoising is re-run, nothing is typed in by hand).

  fig1   pipeline diagram (with thumbnails of a real input and SPSTF output)
  fig2   outer-iteration behaviour on a TRAINING patient (results/convergence_<ID>.csv)
  fig3   visual comparison, Mayo-2016 test patients
  fig4   visual comparison, Mayo-2020 external patients
  fig5   PSNR gain over LDCT versus blind noise level, every test slice
  fig6   intensity profile through the ROI
  fig7   accuracy versus runtime (results/benchmark.csv)
  fig8   ablation (results/ablation16/per_slice.csv)
  figS1  per-patient PSNR, all three test sets (supplementary)

Fixed rules (decided before plotting, stated in the captions):
  slice : the middle entry (position 10 of 20) of outputs/<dataset>/slices.json
  window: [-160, 240] HU for display, the same as the windowed metrics
  ROI   : 128 x 128 pixels, centres of the paper figures are set in main() (--roi overrides)

Usage (from D:\\spstf_python, in VS Code or a terminal):
  python make_figures.py                      # all figures
  python make_figures.py fig3 fig4            # selected figures
  python make_figures.py preview              # NDCT slices with a coordinate grid, to choose ROIs
  python make_figures.py fig3 --roi L067=300,250 --roi L291=260,180
Output: figures/<name>.png (300 dpi) and figures/<name>.pdf
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

OUT = Path('figures')
HU_MIN, HU_RANGE = -1024.0, 4096.0
WIN = (-160.0, 240.0)
ROI = 128

DATASETS = {                       # name -> (data dir, label)
    'mayo2016': (Path('data') / 'patients', 'Mayo-2016 (first 20 slices)'),
    'mayo2016_spread': (Path('data') / 'patients', 'Mayo-2016 (evenly spaced)'),
    'mayo2020': (Path('data') / 'mayo2020', 'Mayo-2020 (external)'),
}
METHODS = ['bm3d', 'nlm', 'redcnn', 'cncl', 'ctformer', 'f2n', 'spstf']   # table order
LABEL = {'ndct': 'NDCT', 'ldct': 'LDCT', 'bm3d': 'BM3D', 'nlm': 'NLM', 'redcnn': 'RED-CNN',
         'cncl': 'CNCL', 'ctformer': 'CTformer', 'f2n': 'F2N', 'spstf': 'SPSTF (ours)'}
# fixed categorical order (validated: CVD-safe adjacent pairs on a white surface)
COLOR = {'bm3d': '#257de0', 'nlm': '#f47230', 'redcnn': '#00b894', 'cncl': '#f2a600',
         'ctformer': '#ee7fac', 'f2n': '#008a17', 'spstf': '#6a4ce2',
         'ldct': '#9e9e9e', 'ndct': '#191919'}
MARKER = {'bm3d': 'o', 'nlm': 's', 'redcnn': '^', 'cncl': 'v', 'ctformer': 'D', 'f2n': 'P', 'spstf': '*'}
GPU = {'redcnn', 'cncl', 'ctformer', 'f2n'}
# training wall time on the RTX 4060 Laptop GPU, read from the training logs (minutes)
TRAIN_MIN = {'redcnn': 65, 'cncl': 86, 'ctformer': 174}
TEXT, TEXT2 = '#191919', '#666666'
plt.rcParams.update({'font.size': 8, 'font.family': 'DejaVu Sans', 'axes.linewidth': 0.6,
                     'axes.edgecolor': TEXT2, 'axes.labelcolor': TEXT, 'xtick.color': TEXT2,
                     'ytick.color': TEXT2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'legend.frameon': False, 'lines.linewidth': 2.0})


# ── helpers ──────────────────────────────────────────────────────────────

def to_hu(x):
    return np.asarray(x, np.float64) * HU_RANGE + HU_MIN


def win01(x):
    return np.clip((to_hu(x) - WIN[0]) / (WIN[1] - WIN[0]), 0, 1)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f'{name}.png', dpi=300, bbox_inches='tight')
    fig.savefig(OUT / f'{name}.pdf', bbox_inches='tight')
    plt.close(fig)
    print(f'  saved {OUT / name}.png and .pdf')


def read_csv(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def per_slice(dataset):
    """{(method, patient, slice): row} from results/<dataset>/per_slice.csv"""
    p = Path('results') / dataset / 'per_slice.csv'
    if not p.exists():
        raise SystemExit(f'{p} not found. Run: python evaluate.py --dataset {dataset} ...')
    return {(r['method'], r['patient'], int(r['slice'])): r for r in read_csv(p)}


def psnr(a, b, rng=1.0):
    mse = np.mean((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2)
    return 10 * np.log10(rng ** 2 / max(mse, 1e-20))


def load_case(dataset, patient, pos=None):
    data_dir = DATASETS[dataset][0]
    sel = json.loads((Path('outputs') / dataset / 'slices.json').read_text())
    pos = len(sel[patient]) // 2 if pos is None else pos
    idx = sel[patient][pos]
    imgs = {'ndct': np.load(data_dir / f'{patient}_ndct.npy', mmap_mode='r')[idx].astype(np.float64),
            'ldct': np.load(data_dir / f'{patient}_ldct.npy', mmap_mode='r')[idx].astype(np.float64)}
    for m in METHODS:
        f = Path('outputs') / dataset / m / f'{patient}.npy'
        if f.exists():
            imgs[m] = np.load(f, mmap_mode='r')[pos].astype(np.float64)
    return imgs, idx, pos


def roi_box(shape, centre):
    h, w = shape
    r, c = centre if centre else (h // 2, w // 2)
    r0 = int(np.clip(r - ROI // 2, 0, h - ROI)); c0 = int(np.clip(c - ROI // 2, 0, w - ROI))
    return r0, c0


def label_panel(ax, text, loc='lower left'):
    x, ha = (0.03, 'left') if 'left' in loc else (0.97, 'right')
    y, va = (0.03, 'bottom') if 'lower' in loc else (0.97, 'top')
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=6.5, color='white',
            bbox=dict(boxstyle='round,pad=0.2', fc='black', ec='none', alpha=0.6))


def clean(a):
    a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values():
        s.set_visible(False)


# ── fig1: pipeline on a real slice ───────────────────────────────────────

def _fig1_data(case, roi_c):
    """Intermediate results of SPSTF on one real slice. The full WSC run (~30 s) is cached."""
    from scipy.ndimage import gaussian_filter, uniform_filter, gaussian_filter1d
    from spstf_improved import (TF_SIGMA_R_C, TF_SIGMA_S_PX, estimate_nsig, get_params,
                                image2patch_fast, search_neighbor_index_fast, soft_threshold, transform_filter)
    ds, pid = case.split(':')
    imgs, idx, _ = load_case(ds, pid)
    ld, nd = imgs['ldct'], imgs['ndct']
    H, W = ld.shape
    nsig = estimate_nsig(ld); sigma = nsig / 255.0; par = get_params(nsig)
    p, M, win = par['ps'], par['nlsp'], par['win']

    # 1. noise level: local standard deviation (7x7, HU) in soft tissue
    hu = to_hu(ld)
    mu = uniform_filter(hu, 7); sd = np.sqrt(np.maximum(uniform_filter(hu * hu, 7) - mu * mu, 0) * 49 / 48)
    tissue = (mu >= 0) & (mu <= 100)
    vals = sd[tissue]; vals = vals[vals < np.percentile(vals, 99)]
    hist, edges = np.histogram(vals, bins=200); hs = gaussian_filter1d(hist.astype(float), 2)
    mode_hu = 0.5 * (edges[np.argmax(hs)] + edges[np.argmax(hs) + 1])

    # 2. reference patch: strongest local structure in the central part of the ROI (LDCT only)
    r0, c0 = roi_box(ld.shape, roi_c)
    g = gaussian_filter(ld, 1.5); gm = np.hypot(*np.gradient(g))
    sub = gm[r0 + 40:r0 + 88, c0 + 40:c0 + 88]
    rr, cc = np.unravel_index(np.argmax(sub), sub.shape); rr += r0 + 40 - p // 2; cc += c0 + 40 - p // 2

    # 3. block matching around the reference patch on the LDCT (first iteration)
    cand = [(r, c) for r in range(max(rr - win, 0), min(rr + win, H - p) + 1)
            for c in range(max(cc - win, 0), min(cc + win, W - p) + 1)]
    ref = ld[rr:rr + p, cc:cc + p].ravel()
    P = np.stack([ld[r:r + p, c:c + p].ravel() for r, c in cand], 1)
    d = ((P - ref[:, None]) ** 2).mean(0)
    order = np.argsort(d)[:M]
    pos = [cand[k] for k in order]
    Y = P[:, order]

    # 4. SVD basis, shrinkage, weighted soft-thresholding (first-iteration weights)
    mean = Y.mean(1, keepdims=True); Yc = Y - mean
    U, s, _ = np.linalg.svd(Yc, full_matrices=False)
    s_sh = np.sqrt(np.maximum(s ** 2 - M * sigma ** 2, 0))
    W3 = sigma ** 2 / (s_sh[:, None] + 1e-12)
    C = soft_threshold(U.T @ Yc, W3) * (s_sh / (s + 1e-12))[:, None]
    Yd = U @ C + mean

    # 5. full method on the slice (cached)
    cache = Path('results') / f'fig1_cache_{ds}_{pid}_{idx}.npz'
    if cache.exists():
        wsc_out = np.load(cache)['wsc']
    else:
        from spstf_parallel import wsc_parallel
        print('  running SPSTF on the slice for Fig. 1 (cached afterwards)...')
        wsc_out = wsc_parallel(ld.copy(), nsig, par)
        cache.parent.mkdir(exist_ok=True); np.savez_compressed(cache, wsc=wsc_out)
    final = np.clip(transform_filter(wsc_out, TF_SIGMA_S_PX, TF_SIGMA_R_C * sigma), 0, 1)
    return dict(pid=pid, idx=idx, ld=ld, nd=nd, sd=sd, tissue=tissue, vals=vals, mode_hu=mode_hu, roi=(r0, c0),
                ref=(rr, cc), pos=pos, p=p, M=M, win=win, U=U, s=s, s_sh=s_sh, sigma=sigma, Y=Y, Yd=Yd,
                wsc=wsc_out, final=final, n_tissue=int(tissue.sum()))


def _mosaic(Y, p, ncol=10, gap=1):
    n = Y.shape[1]; nrow = int(np.ceil(n / ncol))
    out = np.full((nrow * (p + gap) - gap, ncol * (p + gap) - gap), np.nan)
    for k in range(n):
        r, c = divmod(k, ncol)
        out[r * (p + gap):r * (p + gap) + p, c * (p + gap):c * (p + gap) + p] = Y[:, k].reshape(p, p)
    return out


def fig1(args):
    from matplotlib.patches import ConnectionPatch
    D = _fig1_data(args.fig1_case, args.rois.get(args.fig1_case.split(':')[1]))
    r0, c0 = D['roi']; p = D['p']; rr, cc = D['ref']
    crop = lambda im: im[r0:r0 + ROI, c0:c0 + ROI]
    orange, violet, aqua, blue = '#f47230', '#6a4ce2', '#00b894', '#257de0'
    gray = matplotlib.colormaps['gray'].copy(); gray.set_bad('white')

    fig = plt.figure(figsize=(7.2, 4.6))
    gs = fig.add_gridspec(2, 5, wspace=0.28, hspace=0.5, left=0.03, right=0.98, top=0.95, bottom=0.08)
    A = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(5)]

    for a in A:
        a.set_anchor('N')        # align every panel to the top of its cell so the titles line up

    def title(a, n, t, color=TEXT):
        a.set_title(f'{n}  {t}', fontsize=7, color=color, loc='left', weight='bold', pad=3)

    # 1 input
    a = A[0]; a.imshow(win01(D['ld']), cmap='gray', vmin=0, vmax=1); clean(a)
    a.add_patch(Rectangle((c0, r0), ROI, ROI, fill=False, ec='#f2a600', lw=0.8))
    title(a, '1', 'Low-dose input')
    a.text(0.5, -0.06, f'Mayo-2016 {D["pid"]}, quarter dose', transform=a.transAxes, ha='center', va='top',
           fontsize=6, color=TEXT2)

    # 2 noise level
    a = A[1]
    m = np.where(D['tissue'], D['sd'], np.nan)
    a.imshow(win01(D['ld']), cmap='gray', vmin=0, vmax=1, alpha=0.35)
    im = a.imshow(m, cmap='magma', vmin=0, vmax=np.percentile(D['vals'], 98)); clean(a)
    title(a, '2', 'Noise level', orange)
    ia = a.inset_axes([0.55, 0.04, 0.42, 0.28])
    hi = np.percentile(D['vals'], 97)
    ia.hist(D['vals'], bins=40, range=(0, hi), color=orange); ia.axvline(D['mode_hu'], color=TEXT, lw=0.8)
    ia.set_xlim(0, hi); ia.set_yticks([]); ia.set_xticks([0, round(D['mode_hu'])])
    ia.set_xticklabels(['0', f'{D["mode_hu"]:.0f} HU'])
    ia.tick_params(labelsize=4.5, length=1.5, pad=1); ia.patch.set_alpha(0.85)
    for sp in ('top', 'right', 'left'): ia.spines[sp].set_visible(False)
    a.text(0.5, -0.06, f'local noise in soft tissue\nmost frequent value {D["mode_hu"]:.0f} HU',
           transform=a.transAxes, ha='center', va='top', fontsize=6, color=TEXT2)

    # 3 grouping (crop around the reference patch)
    a = A[2]; h = D['win'] + 8
    y0, x0 = max(rr - h, 0), max(cc - h, 0)
    a.imshow(win01(D['ld'][y0:rr + h + p, x0:cc + h + p]), cmap='gray', vmin=0, vmax=1); clean(a)
    a.add_patch(Rectangle((cc - D['win'] - x0 - 0.5, rr - D['win'] - y0 - 0.5), 2 * D['win'] + p, 2 * D['win'] + p,
                          fill=False, ec=TEXT2, lw=0.6, ls='--'))
    for (r, c) in D['pos'][1:]:
        a.add_patch(Rectangle((c - x0 - 0.5, r - y0 - 0.5), p, p, fill=False, ec=blue, lw=0.5))
    a.add_patch(Rectangle((cc - x0 - 0.5, rr - y0 - 0.5), p, p, fill=False, ec=orange, lw=1.2))
    title(a, '3', 'Similar patches', blue)
    a.text(0.5, -0.06, f'reference (orange), {D["M"] - 1} matches\n(blue) in the search window',
           transform=a.transAxes, ha='center', va='top', fontsize=6, color=TEXT2)

    # 4 noisy group mosaic
    a = A[3]; a.imshow(win01(_mosaic(D['Y'], p)), cmap=gray, vmin=0, vmax=1); clean(a)
    title(a, '4', 'Patch group', blue)
    a.text(0.5, -0.06, f'{D["M"]} patches of {p}×{p} pixels', transform=a.transAxes, ha='center', va='top',
           fontsize=6, color=TEXT2)

    # 5 basis patterns
    a = A[4]; k = 8
    atoms = D['U'][:, :k]; atoms = (atoms - atoms.min(0)) / (np.ptp(atoms, 0) + 1e-12)
    a.imshow(_mosaic(atoms, p, ncol=4, gap=1), cmap=gray, vmin=0, vmax=1); clean(a)
    title(a, '5', 'Group basis', violet)
    a.text(0.5, -0.06, f'{k} strongest of {D["U"].shape[1]} SVD patterns,\nlearned from this group only',
           transform=a.transAxes, ha='center', va='top', fontsize=6, color=TEXT2)

    # 6 shrinkage (single axis, log scale)
    a = A[5]; n = len(D['s']); x = np.arange(1, n + 1); a.set_box_aspect(1)
    a.bar(x, D['s'], color='#c9c9c9', width=0.9, label='before')
    a.bar(x, np.maximum(D['s_sh'], 1e-6), color=violet, width=0.9, label='after')
    a.axhline(np.sqrt(D['M']) * D['sigma'], color=orange, lw=0.9, ls='--', label='noise level')
    a.set_yscale('log'); a.set_xlim(0, n + 1); a.set_ylim(np.sqrt(D['M']) * D['sigma'] / 8, D['s'][0] * 1.5)
    a.tick_params(labelsize=5, length=2); a.set_xlabel('component', fontsize=6, labelpad=1)
    a.set_ylabel('strength', fontsize=6, labelpad=1); a.set_yticks([])
    a.legend(fontsize=5.2, loc='upper right', handlelength=1.2, borderaxespad=0.2)
    kept = int((D['s_sh'] > 0).sum())
    title(a, '6', 'Shrink and weight', violet)
    a.text(0.5, -0.3, f'{kept} of {n} components kept,\nweak ones thresholded harder',
           transform=a.transAxes, ha='center', va='top', fontsize=6, color=TEXT2)

    # 7 denoised group mosaic
    a = A[6]; a.imshow(win01(_mosaic(D['Yd'], p)), cmap=gray, vmin=0, vmax=1); clean(a)
    title(a, '7', 'Denoised group', violet)
    a.text(0.5, -0.06, 'patches rebuilt from the\nkept components', transform=a.transAxes, ha='center',
           va='top', fontsize=6, color=TEXT2)

    # 8-10 region of interest: sparse coding, filter, reference
    for a, im, n_, t, sub, col in ((A[7], D['wsc'], '8', 'Groups combined', 'after all groups and\n2 outer iterations', violet),
                                   (A[8], D['final'], '9', 'Edge-aware filter', 'region of interest\nafter filtering', aqua)):
        a.imshow(win01(crop(im)), cmap='gray', vmin=0, vmax=1); clean(a)
        title(a, n_, t, col)
        a.text(0.5, -0.06, sub, transform=a.transAxes, ha='center', va='top', fontsize=6, color=TEXT2)
    a = A[9]; a.imshow(win01(D['final']), cmap='gray', vmin=0, vmax=1); clean(a)
    a.add_patch(Rectangle((c0, r0), ROI, ROI, fill=False, ec='#f2a600', lw=0.8))
    title(a, '10', 'Denoised output', aqua)
    a.text(0.5, -0.06, 'full slice', transform=a.transAxes, ha='center', va='top', fontsize=6, color=TEXT2)

    # flow arrows: horizontal within each row at the centre height of the image panels
    fig.canvas.draw()
    P = [a.get_position() for a in A]

    def harrow(k, y):
        fig.add_artist(FancyArrowPatch((P[k].x1 + 0.006, y), (P[k + 1].x0 - 0.006, y), transform=fig.transFigure,
                                       arrowstyle='-|>', mutation_scale=7, lw=0.8, color=TEXT2))
    y1 = P[0].y0 + P[0].height / 2; y2 = P[7].y0 + P[7].height / 2
    for k in range(4):
        harrow(k, y1)
    for k in range(5, 9):
        harrow(k, y2)
    # elbow connector from below panel 5 to above panel 6
    xa, xb = P[4].x0 + P[4].width / 2, P[5].x0 + P[5].width / 2
    ytop = P[4].y0 - 0.075; ymid = 0.5 * (P[4].y0 + P[5].y1) - 0.02
    fig.add_artist(plt.Line2D([xa, xa, xb], [ytop, ymid, ymid], transform=fig.transFigure, color=TEXT2, lw=0.8))
    fig.add_artist(FancyArrowPatch((xb, ymid), (xb, P[5].y1 + 0.04), transform=fig.transFigure, arrowstyle='-|>',
                                   mutation_scale=7, lw=0.8, color=TEXT2))
    save(fig, 'fig1_pipeline')


# ── fig2: outer iterations (training patient) ────────────────────────────

def fig2(args):
    files = sorted(Path('results').glob('convergence_*.csv'))
    if not files:
        raise SystemExit('No results/convergence_<ID>.csv. Run convergence_fig.py first.')
    f = files[0]; pid = f.stem.split('_', 1)[1]
    rows = read_csv(f)
    T = sorted({int(r['t']) for r in rows})
    by = defaultdict(dict)
    for r in rows:
        by[r['slice']][int(r['t'])] = r
    sl = sorted(by); n = len(sl)
    ch = np.array([np.mean([float(by[s][t]['change']) for s in sl]) for t in T])
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.3))
    ax[0].semilogy(T, ch, 'o-', color=COLOR['spstf'], ms=4)
    ax[0].set_ylabel('Change between estimates'); ax[0].set_title('(a) ‖x̂⁽ᵗ⁾ − x̂⁽ᵗ⁻¹⁾‖', fontsize=8, loc='left')
    for a, key, t in ((ax[1], 'psnr', '(b) PSNR, full HU range'), (ax[2], 'psnr_w', '(c) PSNR, soft-tissue window')):
        d = np.array([[float(by[s][t][key]) - float(by[s][T[0]][key]) for s in sl] for t in T])   # paired, per slice
        absm = np.array([np.mean([float(by[s][t][key]) for s in sl]) for t in T])
        m, sd = d.mean(1), d.std(1)
        a.axhline(0, color=TEXT2, lw=0.6)
        a.errorbar(T, m, yerr=sd, fmt='o-', color=COLOR['spstf'], ms=4, capsize=2, elinewidth=0.8)
        k = int(np.argmax(m))
        a.annotate(f'best: T = {T[k]}\n{absm[k]:.2f} dB mean', (T[k], m[k] + sd[k]), xytext=(6, 6),
                   textcoords='offset points', ha='left', va='bottom', fontsize=6.3, color=TEXT)
        a.set_ylabel(f'PSNR change from T = {T[0]} (dB)'); a.set_title(t, fontsize=8, loc='left')
        lo, hi = a.get_ylim(); a.set_ylim(lo, hi + 0.25 * (hi - lo))
    for a in ax:
        a.set_xlabel('Outer iterations T'); a.set_xticks(T); a.grid(axis='y', alpha=0.25, lw=0.5)
    fig.suptitle(f'Training patient {pid}, {n} slices (b, c: mean ± SD of the per-slice change)',
                 fontsize=7, color=TEXT2, y=1.02)
    fig.tight_layout()
    save(fig, 'fig2_convergence')


# ── fig3 / fig4: visual comparison ───────────────────────────────────────

def visual(dataset, patients, name, rois, errors=True):
    keys = ['ndct', 'ldct'] + METHODS
    nr = 3 if errors else 2
    fig, ax = plt.subplots(nr * len(patients), len(keys), figsize=(1.0 * len(keys), 1.05 * nr * len(patients)),
                           gridspec_kw=dict(wspace=0.03, hspace=0.03), squeeze=False)
    for a in ax.ravel():
        clean(a)
    for pi, pid in enumerate(patients):
        imgs, idx, _ = load_case(dataset, pid)
        nd = imgs['ndct']; r0, c0 = roi_box(nd.shape, rois.get(pid))
        # error colour scale per patient: 95th percentile of the LDCT error in the ROI, rounded up to 10 HU
        e_ld = np.abs(to_hu(imgs['ldct']) - to_hu(nd))[r0:r0 + ROI, c0:c0 + ROI]
        vmax = float(np.ceil(np.percentile(e_ld, 95) / 10) * 10)
        for j, k in enumerate(keys):
            col = ax[nr * pi:nr * pi + nr, j]
            if k not in imgs:
                for a in col: a.axis('off')
                continue
            im = imgs[k]
            col[0].imshow(win01(im), cmap='gray', vmin=0, vmax=1)
            col[0].add_patch(Rectangle((c0, r0), ROI, ROI, fill=False, ec='#f2a600', lw=0.6))
            col[1].imshow(win01(im[r0:r0 + ROI, c0:c0 + ROI]), cmap='gray', vmin=0, vmax=1)
            if k != 'ndct':
                label_panel(col[1], f'{psnr(win01(nd), win01(im)):.2f} dB')
            if errors:
                if k == 'ndct':
                    col[2].axis('off')
                else:
                    e = np.abs(to_hu(im) - to_hu(nd))[r0:r0 + ROI, c0:c0 + ROI]
                    col[2].imshow(e, cmap='magma', vmin=0, vmax=vmax)
                    label_panel(col[2], f'{e.mean():.1f} HU')
            if pi == 0:
                col[0].set_title(LABEL[k], fontsize=7, color=COLOR['spstf'] if k == 'spstf' else TEXT,
                                 weight='bold' if k == 'spstf' else 'normal')
            if j == 0:
                col[0].set_ylabel(f'{pid}, slice {idx}', fontsize=7)
                col[1].set_ylabel('ROI', fontsize=7)
        if errors:      # row label and colour bar for this patient's error row
            ax[nr * pi + 2, 0].axis('on'); clean(ax[nr * pi + 2, 0])
            ax[nr * pi + 2, 0].set_ylabel('|error| in ROI', fontsize=7)
            sm = plt.cm.ScalarMappable(cmap='magma', norm=plt.Normalize(0, vmax))
            cb = fig.colorbar(sm, ax=ax[nr * pi + 2, :], fraction=0.012, pad=0.01, aspect=8)
            cb.set_label('HU', fontsize=6); cb.ax.tick_params(labelsize=5.5)
    save(fig, name)


def fig3(args):
    visual('mayo2016', args.p2016, 'fig3_visual_mayo2016', args.rois, not args.no_errors)


def fig4(args):
    visual('mayo2020', args.p2020, 'fig4_visual_mayo2020', args.rois, not args.no_errors)


# ── fig5: PSNR gain versus noise level ───────────────────────────────────

def fig5(args):
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), sharex=True)
    pts = defaultdict(list)
    for ds in DATASETS:
        try:
            ps = per_slice(ds)
        except SystemExit:
            print(f'  skip {ds}'); continue
        sel = json.loads((Path('outputs') / ds / 'slices.json').read_text())
        for pid, idx in sel.items():
            meta = Path('outputs') / ds / 'spstf' / f'{pid}_meta.json'
            if not meta.exists():
                continue
            nsig = json.loads(meta.read_text())['blind_nSig']
            for m in METHODS:
                for k, i in enumerate(idx):
                    r, r0 = ps.get((m, pid, i)), ps.get(('ldct', pid, i))
                    if r is None or r0 is None:
                        continue
                    for a, key in ((ax[0], 'psnr'), (ax[1], 'psnr_w')):
                        g = float(r[key]) - float(r0[key])
                        pts[(key, m)].append((nsig[k], g))
                        a.scatter(nsig[k], g, s=10 if m == 'spstf' else 6, marker=MARKER[m], color=COLOR[m],
                                  alpha=0.22, lw=0, zorder=1)
    # median gain per method in log-spaced noise bins (bins with fewer than 5 slices skipped)
    edges = np.geomspace(0.7, 25, 13)
    for (key, m), v in pts.items():
        v = np.array(v); a = ax[0] if key == 'psnr' else ax[1]
        xs, ys = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = (v[:, 0] >= lo) & (v[:, 0] < hi)
            if sel.sum() >= 5:
                xs.append(np.sqrt(lo * hi)); ys.append(np.median(v[sel, 1]))
            elif xs:
                a.plot(xs, ys, '-', color=COLOR[m], lw=1.6 if m == 'spstf' else 1.1, zorder=3)
                a.plot(xs, ys, MARKER[m], color=COLOR[m], ms=4.5 if m == 'spstf' else 3.5, zorder=4)
                xs, ys = [], []
        if xs:
            a.plot(xs, ys, '-', color=COLOR[m], lw=1.6 if m == 'spstf' else 1.1, zorder=3)
            a.plot(xs, ys, MARKER[m], color=COLOR[m], ms=4.5 if m == 'spstf' else 3.5, zorder=4)
    for a, t in ((ax[0], '(a) Full HU range'), (ax[1], '(b) Soft-tissue window')):
        a.set_xscale('log'); a.axhline(0, color=TEXT2, lw=0.6)
        a.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([1, 2, 3, 5, 10, 20]))
        a.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
        a.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        a.set_xlabel('Blind noise level nSig (log scale)'); a.set_ylabel('PSNR gain over LDCT (dB)')
        a.set_title(t, fontsize=8, loc='left'); a.grid(alpha=0.25, lw=0.5)
        lo, hi = a.get_xlim(); a.axvspan(5, hi, color='#f2f2f2', zorder=0); a.set_xlim(lo, hi)
        a.text(0.98, 0.04, 'nSig > 5: Mayo-2020 chest, 10% dose', transform=a.transAxes, ha='right',
               fontsize=6, color=TEXT2)
    handles = [plt.Line2D([], [], ls='-', lw=1.2, marker=MARKER[m], color=COLOR[m], ms=4, label=LABEL[m]) for m in METHODS]
    fig.legend(handles=handles, loc='lower center', ncol=7, bbox_to_anchor=(0.5, -0.14), fontsize=7,
               title='dots: individual slices    lines: median per noise bin', title_fontsize=6.5)
    fig.tight_layout()
    save(fig, 'fig5_gain_vs_noise')


# ── fig6: intensity profile ──────────────────────────────────────────────

def fig6(args):
    ds, pid = args.profile_case.split(':')
    imgs, idx, _ = load_case(ds, pid)
    nd = imgs['ndct']; r0, c0 = roi_box(nd.shape, args.rois.get(pid))
    row = r0 + ROI // 2; cols = np.arange(c0, c0 + ROI)
    fig = plt.figure(figsize=(7.2, 2.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.8, 1.6, 1.6], wspace=0.5)
    a = fig.add_subplot(gs[0]); a.imshow(win01(nd), cmap='gray', vmin=0, vmax=1)
    a.add_patch(Rectangle((c0, r0), ROI, ROI, fill=False, ec='#f2a600', lw=0.6))
    a.plot([c0, c0 + ROI - 1], [row, row], color='#ec4647', lw=1.0)
    clean(a); a.set_title(f'{pid}, slice {idx} (NDCT)', fontsize=7)
    groups = (('(a) Training-free and zero-shot', ['bm3d', 'nlm', 'f2n', 'spstf']),
              ('(b) Supervised', ['redcnn', 'cncl', 'ctformer', 'spstf']))
    ref = to_hu(nd[row, cols])
    for g, (title, ms) in enumerate(groups):
        ax = fig.add_subplot(gs[g + 1])
        ax.plot(cols, to_hu(imgs['ldct'][row, cols]), color=COLOR['ldct'], lw=0.8, label='LDCT')
        for m in ms:
            if m in imgs:
                v = to_hu(imgs[m][row, cols])
                ax.plot(cols, v, color=COLOR[m], lw=1.4 if m == 'spstf' else 1.1,
                        label=f'{LABEL[m]} ({np.mean(np.abs(v - ref)):.1f} HU)')
        ax.plot(cols, ref, color=COLOR['ndct'], lw=1.2, ls='--', label='NDCT')
        ax.set_title(title, fontsize=8, loc='left'); ax.set_xlabel('Column (pixels)'); ax.set_ylabel('HU')
        allv = np.concatenate([ref, to_hu(imgs['ldct'][row, cols])])
        pad = 0.15 * (allv.max() - allv.min() + 1)
        ax.set_ylim(allv.min() - pad, allv.max() + pad); ax.grid(alpha=0.25, lw=0.5)
        ax.legend(fontsize=6, loc='upper center', bbox_to_anchor=(0.5, -0.24), ncol=2, handlelength=1.5)
    save(fig, 'fig6_profile')


# ── fig7: accuracy versus runtime ────────────────────────────────────────

def fig7(args):
    bm = read_csv(Path('results') / 'benchmark.csv')
    rt = defaultdict(list)
    for r in bm:
        if r['dataset'] == 'mayo2016':
            rt[r['method']].append(float(r['seconds']))
    missing = [m for m in METHODS if m not in rt]
    if missing:
        print(f'  not in benchmark.csv (run benchmark.py --methods {" ".join(missing)} --append): {missing}')
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8), sharex=True)
    handles = []
    for a, ds, t in ((ax[0], 'mayo2016', '(a) Mayo-2016, held-out patients'),
                     (ax[1], 'mayo2020', '(b) Mayo-2020, external')):
        ps = per_slice(ds)
        for m in METHODS:
            v = [float(r['psnr']) for (mm, _, _), r in ps.items() if mm == m]
            if m not in rt or not v:
                continue
            x, y = np.mean(rt[m]), np.mean(v)
            a.scatter(x, y, s=70 if m == 'spstf' else 36, marker=MARKER[m],
                      color=COLOR[m] if m in GPU else 'white', edgecolor=COLOR[m], lw=1.4, zorder=3)
            lab = LABEL[m] + (f' (GPU, +{TRAIN_MIN[m]} min training)' if m in TRAIN_MIN
                              else ' (GPU, fitted per image)' if m in GPU else ' (CPU)')
            if ds == 'mayo2016':
                handles.append(plt.Line2D([], [], ls='', marker=MARKER[m], ms=6, mec=COLOR[m], mew=1.4,
                                          mfc=COLOR[m] if m in GPU else 'white', label=lab))
        lo, hi = a.get_ylim(); a.set_ylim(lo - 0.05 * (hi - lo), hi + 0.12 * (hi - lo))
        a.set_xscale('log'); a.set_xlabel('Runtime per 512 × 512 slice (s, log scale)')
        a.set_ylabel('Mean PSNR, full range (dB)'); a.set_title(t, fontsize=8, loc='left'); a.grid(alpha=0.25, lw=0.5)
    fig.legend(handles=handles, loc='upper center', ncol=2, fontsize=6.5, bbox_to_anchor=(0.5, 0.0),
               title='filled marker: GPU    open marker: CPU', title_fontsize=6.5)
    fig.tight_layout()
    save(fig, 'fig7_runtime')


# ── fig8: ablation ───────────────────────────────────────────────────────

def fig8(args):
    ps = per_slice('ablation16')
    full = {(p, s): r for (m, p, s), r in ps.items() if m == 'spstf'}
    variants = [('mad_noise', 'Wavelet MAD noise estimate'),
                ('no_tf', 'No edge-aware filter'),
                ('no_w3', 'No coefficient weights W₃'),
                ('no_w2', 'No patch-weight update W₂')]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.1), sharey=True)
    for a, key, t in ((ax[0], 'psnr', '(a) Full HU range'), (ax[1], 'psnr_w', '(b) Soft-tissue window')):
        for k, (v, _) in enumerate(variants):
            d = np.array([float(full[(p, s)][key]) - float(r[key]) for (m, p, s), r in ps.items()
                          if m == v and (p, s) in full])
            if d.size == 0:
                continue
            ci = 1.96 * d.std(ddof=1) / np.sqrt(d.size)
            a.barh(k, d.mean(), xerr=ci, color=COLOR['bm3d'], height=0.55, error_kw=dict(lw=0.8, capsize=2))
            a.text(max(d.mean(), 0) + ci + 0.05, k, f'{d.mean():+.2f} dB', va='center', ha='left',
                   fontsize=6.5, color=TEXT)
        a.axvline(0, color=TEXT2, lw=0.6); a.set_title(t, fontsize=8, loc='left')
        a.grid(axis='x', alpha=0.25, lw=0.5)
        lo, hi = a.get_xlim(); a.set_xlim(min(lo, -0.3), hi * 1.25)
    ax[0].set_yticks(range(len(variants))); ax[0].set_yticklabels([lab for _, lab in variants], fontsize=7)
    ax[0].invert_yaxis()
    fig.supxlabel('PSNR of full SPSTF minus variant (dB, mean and 95% CI over test slices). Positive: the component helps.',
                  fontsize=7, color=TEXT)
    fig.tight_layout()
    save(fig, 'fig8_ablation')


# ── figS1: per-patient PSNR ──────────────────────────────────────────────

def figS1(args):
    fig, ax = plt.subplots(2, 3, figsize=(7.2, 4.4))
    ms = ['ldct'] + METHODS
    for j, ds in enumerate(DATASETS):
        try:
            ps = per_slice(ds)
        except SystemExit:
            continue
        pats = list(json.loads((Path('outputs') / ds / 'slices.json').read_text()))
        for i, key in enumerate(('psnr', 'psnr_w')):
            a = ax[i, j]; wbar = 0.8 / len(ms)
            for k, m in enumerate(ms):
                vals = [np.mean([float(r[key]) for (mm, p, _), r in ps.items() if mm == m and p == pid] or [np.nan])
                        for pid in pats]
                a.bar(np.arange(len(pats)) + (k - len(ms) / 2 + 0.5) * wbar, vals, wbar * 0.88,
                      color=COLOR[m], label=LABEL[m])
            vals_all = [float(r[key]) for r in ps.values()]
            a.set_ylim(min(vals_all) - 1, max(vals_all) + 0.5)
            a.set_xticks(range(len(pats))); a.set_xticklabels(pats, fontsize=6.5)
            a.grid(axis='y', alpha=0.25, lw=0.5)
            a.set_title(f'{DATASETS[ds][1]}, {"full range" if key == "psnr" else "window"}', fontsize=7, loc='left')
            if j == 0:
                a.set_ylabel('PSNR (dB)')
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=8, fontsize=6.5, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout()
    save(fig, 'figS1_per_patient')


# ── preview: choose ROIs ─────────────────────────────────────────────────

def preview(args):
    cases = [('mayo2016', p) for p in args.p2016] + [('mayo2020', p) for p in args.p2020]
    fig, ax = plt.subplots(1, len(cases), figsize=(3 * len(cases), 3.2), squeeze=False)
    for a, (ds, pid) in zip(ax[0], cases):
        imgs, idx, _ = load_case(ds, pid)
        a.imshow(win01(imgs['ndct']), cmap='gray', vmin=0, vmax=1)
        a.set_xticks(range(0, 513, 64)); a.set_yticks(range(0, 513, 64))
        a.grid(color='#f2a600', lw=0.4, alpha=0.7); a.tick_params(labelsize=5)
        a.set_title(f'{ds} {pid}, slice {idx}\nread ROI centre as row (y), col (x)', fontsize=7)
    save(fig, 'preview_roi')


FIGS = dict(fig1=fig1, fig2=fig2, fig3=fig3, fig4=fig4, fig5=fig5, fig6=fig6, fig7=fig7, fig8=fig8, figS1=figS1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('figs', nargs='*', default=list(FIGS), help=f'{list(FIGS)} or preview')
    ap.add_argument('--p2016', nargs='+', default=['L067', 'L291'])
    ap.add_argument('--p2020', nargs='+', default=['C002', 'L014'])
    ap.add_argument('--roi', action='append', default=[], help='PATIENT=row,col (ROI centre)')
    ap.add_argument('--profile_case', default='mayo2016:L067', help='dataset:patient for fig6')
    ap.add_argument('--no_errors', action='store_true', help='omit the error-map rows in fig3/fig4')
    ap.add_argument('--fig1_case', default='mayo2016:L067', help='dataset:patient shown in fig1')
    args = ap.parse_args()
    # ROI centres used for all figures in the paper (row, col); --roi overrides them
    args.rois = {'L067': (200, 300), 'L291': (235, 255), 'C002': (270, 260), 'L014': (280, 320)}
    args.rois.update({k: tuple(int(v) for v in val.split(',')) for k, val in (r.split('=') for r in args.roi)})
    for name in args.figs:
        print(name)
        try:
            (preview if name == 'preview' else FIGS[name])(args)
        except SystemExit as e:
            print(f'  {name} skipped: {e}')


if __name__ == '__main__':
    main()
