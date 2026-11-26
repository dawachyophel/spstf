"""
spstf_improved.py  (v5, final)
------------------------------
SPSTF: adaptive weighted sparse coding with edge-aware transform filtering for
low-dose CT denoising. Training-free; the full-dose image is never used.

Pipeline for one LDCT slice (normalised HU [-1024, 3072] -> [0, 1]):
  1. Blind noise estimate: global noise index (GNI), mode of the 7x7 local
     standard deviation in soft tissue (noise_estimators.gni_sigma).
     nSig = 255 * sigma, clipped to [0.5, 79].
  2. Weighted sparse coding (WSC): non-local patch groups, per-group SVD,
     singular-value shrinkage s~ = sqrt(max(s^2 - M sigma^2, 0)), weighted
     soft-thresholding of the codes, iterative regularisation with adaptive
     delta. Parameters from get_params(nSig) (Table 1 of the paper).
  3. Edge-aware transform filter: domain-transform recursive filter
     (Gastal & Oliveira 2011) with sigma_s = 1 pixel and noise-adaptive
     sigma_r = 2 * sigma.

Settings selected on the training patients only (L096, L109, L192, L286, L310).
wsc() is the reference implementation; spstf_parallel.wsc_parallel() gives
bit-identical output using batched SVD and multiple CPU threads.

Usage:
  from spstf_improved import denoise_improved
  out = denoise_improved(ldct_slice)                 # all CPU cores
  out = denoise_improved(ldct_slice, n_threads=1)    # reference serial code
"""

import numpy as np

from noise_estimators import gni_sigma

TF_SIGMA_S_PX = 1.0     # spatial scale of the transform filter (pixels)
TF_SIGMA_R_C = 2.0      # range scale = TF_SIGMA_R_C * noise sigma


# ── Noise level and iterative-regularisation step ─────────────────────────

def estimate_nsig(ldct: np.ndarray) -> float:
    """Blind noise level on the 0-255 scale (GNI, 7x7 window)."""
    return float(np.clip(gni_sigma(ldct, win=7) * 255, 0.5, 79.0))


def adaptive_delta(nSig: float) -> float:
    """Iterative-regularisation step adapted to the noise level."""
    d = 0.04 * np.sqrt(max(nSig, 0.1) / 30.0)
    return float(np.clip(d, 0.005, 0.08))


# ── Patch operations, block matching and weighted sparse coding ───────────

def soft_threshold(x, thr):
    return np.sign(x) * np.maximum(np.abs(x) - thr, 0.0)


def image2patch_fast(im, par):
    ps, maxr, maxc = par['ps'], par['maxr'], par['maxc']
    shape   = (maxr, maxc, ps, ps)
    strides = (im.strides[0], im.strides[1],
               im.strides[0], im.strides[1])
    p = np.lib.stride_tricks.as_strided(im, shape=shape, strides=strides)
    return np.ascontiguousarray(p.transpose(1,0,3,2).reshape(maxc*maxr, ps*ps).T)


def pgs2image_fast(Y_hat, W_hat, par):
    h, w, ps, ps2 = par['h'], par['w'], par['ps'], par['ps2']
    maxr, maxc = par['maxr'], par['maxc']
    im_num = np.zeros(h * w)
    im_den = np.zeros(h * w)
    col_s, row_s = np.meshgrid(np.arange(maxc), np.arange(maxr),
                                indexing='ij')
    col_s = col_s.ravel(); row_s = row_s.ravel()
    k = np.arange(ps2); pr = k % ps; pc = k // ps
    fi = ((row_s[np.newaxis,:] + pr[:,np.newaxis]) * w
          + col_s[np.newaxis,:] + pc[:,np.newaxis]).ravel()
    np.add.at(im_num, fi, Y_hat.ravel())
    np.add.at(im_den, fi, W_hat.ravel())
    return (im_num / (im_den + 1e-12)).reshape(h, w)


def search_neighbor_index_fast(par):
    h, w, ps, step, win = (par['h'], par['w'], par['ps'],
                            par['step'], par['win'])
    maxr = h - ps + 1; maxc = w - ps + 1
    par['maxr'] = maxr; par['maxc'] = maxc
    r_seed = list(range(0, maxr, step))
    if r_seed[-1] != maxr-1: r_seed.extend(range(r_seed[-1]+1, maxr))
    c_seed = list(range(0, maxc, step))
    if c_seed[-1] != maxc-1: c_seed.extend(range(c_seed[-1]+1, maxc))
    par['r'] = np.array(r_seed, np.int32)
    par['c'] = np.array(c_seed, np.int32)
    par['lenr'] = len(r_seed); par['lenc'] = len(c_seed)
    par['ps2'] = ps*ps; par['ps2ch'] = ps*ps
    par['maxrc'] = maxr*maxc; par['lenrc'] = par['lenr']*par['lenc']
    C, R = np.meshgrid(par['c'], par['r'], indexing='ij')
    par['SelfIndex'] = (C*maxr + R).ravel().astype(np.int32)
    par['seed_rows'] = R.ravel().astype(np.int32)
    par['seed_cols'] = C.ravel().astype(np.int32)
    return par


def block_matching_fast(Y, par):
    nlsp = par['nlsp']; maxr = par['maxr']; win = par['win']
    seed_rows = par['seed_rows']; seed_cols = par['seed_cols']
    self_idx  = par['SelfIndex']
    Y_sq = (Y**2).sum(axis=0)
    blk  = np.zeros((nlsp, par['lenrc']), dtype=np.int32)
    for i in range(par['lenrc']):
        row = int(seed_rows[i]); col = int(seed_cols[i])
        rmin=max(row-win,0); rmax=min(row+win,maxr-1)
        cmin=max(col-win,0); cmax=min(col+win,par['maxc']-1)
        CC,RR = np.meshgrid(np.arange(cmin,cmax+1),
                             np.arange(rmin,rmax+1), indexing='ij')
        nbr = (CC*maxr+RR).ravel()
        sp  = Y[:, self_idx[i]]
        dist = (Y_sq[self_idx[i]] + Y_sq[nbr]
                - 2.0*(sp @ Y[:,nbr])) / Y.shape[0]
        blk[:, i] = nbr[np.argsort(dist)[:nlsp]]
    return blk


# ── WSC with original paper formula + Fixes 1 & 2 ────────────────────────

def wsc(nim: np.ndarray, nSig: float, par: dict) -> np.ndarray:
    """
    Weighted Sparse Coding using the original paper's SVD shrinkage:
      s_shrunk = sqrt(max(s^2 - nlsp * sigma^2, 0))
    with adaptive delta (Fix 2) and correct nSig (Fix 1).
    """
    h, w = nim.shape
    par['h'], par['w'], par['ch'] = h, w, 1
    par = search_neighbor_index_fast(par)

    sigma  = nSig / 255.0
    delta  = adaptive_delta(nSig)      # Fix 2
    NY     = image2patch_fast(nim, par)
    im_out = nim.copy()
    blk    = None

    for ite in range(par['outerIter']):
        im_out = im_out + delta * (nim - im_out)   # Fix 2
        Y      = image2patch_fast(im_out, par)

        SigmaCol = par['lambda2'] * np.sqrt(
            np.maximum(sigma**2 - np.mean((NY-Y)**2, axis=0), 0.0))
        if ite == 0:
            SigmaCol = sigma * np.ones(par['maxrc'])
            blk      = block_matching_fast(Y, par)

        Y_hat = np.zeros((par['ps2ch'], par['maxrc']))
        W_hat = np.zeros((par['ps2ch'], par['maxrc']))

        for i in range(par['lenrc']):
            index  = blk[:, i]
            nlY    = Y[:, index]
            DC     = nlY.mean(axis=1, keepdims=True)
            nDCnlY = nlY - DC

            U, s, _ = np.linalg.svd(nDCnlY, full_matrices=False)

            # Original paper SVD shrinkage formula
            sigma_i  = SigmaCol[index[0]]
            s_shrunk = np.sqrt(np.maximum(
                s**2 - len(index) * sigma_i**2, 0.0))

            # Soft threshold on sparse codes
            Wsc = (SigmaCol[index][np.newaxis,:]**2) / (
                s_shrunk[:,np.newaxis] + 1e-12)
            B   = U.T @ nDCnlY
            C   = soft_threshold(B, Wsc)

            # Reconstruct with shrunk singular values
            scale     = s_shrunk / (s + 1e-12)
            nDCnlYhat = U @ (C * scale[:,np.newaxis])

            nlYhat = nDCnlYhat + DC
            W2     = 1.0 / (SigmaCol[index] + 1e-12)
            Y_hat[:, index] += nlYhat * W2[np.newaxis,:]
            W_hat[:, index] += W2[np.newaxis,:]

        im_out = pgs2image_fast(Y_hat, W_hat, par)

    return im_out



# ── Parameters (Table 1) ──────────────────────────────────────────────────

def get_params(nSig: float) -> dict:
    """Noise-dependent WSC parameters. outerIter for nSig <= 5 was set to 2
    on the training patients; the other ranges are unchanged."""
    par = dict(win=30, lambda1=0, nSig=nSig / 255.0, innerIter=2)
    if nSig <= 1.5:
        par.update(ps=7, outerIter=2, step=3, nlspini=70, nlspgap=10, lambda2=0.97)
    elif nSig <= 5:
        par.update(ps=7, outerIter=2, step=3, nlspini=70, nlspgap=10, lambda2=0.95)
    elif nSig <= 12:
        par.update(ps=7, outerIter=3, step=3, nlspini=70, nlspgap=10, lambda2=0.92)
    elif nSig <= 20:
        par.update(ps=8, outerIter=3, step=3, nlspini=90, nlspgap=10, lambda2=0.86)
    elif nSig <= 30:
        par.update(ps=8, outerIter=3, step=3, nlspini=90, nlspgap=10, lambda2=0.80)
    elif nSig <= 50:
        par.update(ps=9, outerIter=3, step=4, nlspini=120, nlspgap=15, lambda2=0.72)
    else:
        par.update(ps=9, outerIter=3, step=4, nlspini=140, nlspgap=15, lambda2=0.68)
    par['nlsp'] = par['nlspini']
    return par


# ── Edge-aware transform filter ───────────────────────────────────────────

def _tf_h(F, D, sigma):
    a = np.exp(-np.sqrt(2.0)/sigma); V = a**D; h,w,ch = F.shape
    for x in range(1,w):
        F[:,x,:] += V[:,x,np.newaxis]*(F[:,x-1,:]-F[:,x,:])
    for x in range(w-2,-1,-1):
        F[:,x,:] += V[:,x+1,np.newaxis]*(F[:,x+1,:]-F[:,x,:])
    return F



def transform_filter(img, sigma_s_px, sigma_r, n_iter=3):
    """Domain-transform recursive filter (Gastal & Oliveira 2011).
    sigma_s_px: spatial scale in pixels; sigma_r: range scale in intensity units."""
    I = img.astype(np.float64)[:, :, None]
    dIdx = np.zeros(img.shape)
    dIdy = np.zeros(img.shape)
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


# ── Main API ──────────────────────────────────────────────────────────────

def denoise_improved(ldct, n_threads=None, return_nsig=False):
    """Denoise one LDCT slice in [0, 1]. Training-free and blind.
    n_threads: CPU threads (None = all cores; 1 = serial reference code)."""
    ldct = np.asarray(ldct, dtype=np.float64)
    nsig = estimate_nsig(ldct)
    par = get_params(nsig)
    if n_threads == 1:
        im = wsc(ldct.copy(), nsig, par)
    else:
        from spstf_parallel import wsc_parallel
        im = wsc_parallel(ldct.copy(), nsig, par, n_threads=n_threads)
    im = transform_filter(im, TF_SIGMA_S_PX, TF_SIGMA_R_C * nsig / 255.0)
    im = np.clip(im, 0, 1)
    return (im, nsig) if return_nsig else im
