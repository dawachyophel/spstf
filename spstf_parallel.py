"""
spstf_parallel.py
-----------------
Faster implementation of the SPSTF weighted sparse coding step with the SAME
mathematics as spstf_improved.wsc:

  1. Batched SVD: patch groups are stacked and decomposed in chunks
     (np.linalg.svd on a (G, p^2, M) array) instead of one Python call per group.
  2. Multi-threading: chunks run in parallel threads. NumPy's linear algebra
     releases the Python GIL, so the threads use all CPU cores.
  3. Block matching is split across threads in the same way.

Results are accumulated in the original group order, so the output matches
spstf_improved.wsc to floating-point round-off (checked by verify_parallel.py).

Usage (drop-in for spstf_improved.wsc):
  from spstf_parallel import wsc_parallel
  im = wsc_parallel(ldct, nsig, get_params(nsig), n_threads=None)   # None = all cores
"""

import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from spstf_improved import (adaptive_delta, image2patch_fast, pgs2image_fast,
                            search_neighbor_index_fast)

CHUNK = 256           # patch groups per batched SVD call (~55 MB of temporaries)


def _block_matching_range(Y, Y_sq, par, start, stop):
    nlsp, maxr, maxc, win = par['nlsp'], par['maxr'], par['maxc'], par['win']
    rows, cols, self_idx = par['seed_rows'], par['seed_cols'], par['SelfIndex']
    out = np.empty((nlsp, stop - start), dtype=np.int32)
    for j, i in enumerate(range(start, stop)):
        row, col = int(rows[i]), int(cols[i])
        rmin, rmax = max(row - win, 0), min(row + win, maxr - 1)
        cmin, cmax = max(col - win, 0), min(col + win, maxc - 1)
        CC, RR = np.meshgrid(np.arange(cmin, cmax + 1), np.arange(rmin, rmax + 1), indexing='ij')
        nbr = (CC * maxr + RR).ravel()
        sp = Y[:, self_idx[i]]
        dist = (Y_sq[self_idx[i]] + Y_sq[nbr] - 2.0 * (sp @ Y[:, nbr])) / Y.shape[0]
        out[:, j] = nbr[np.argsort(dist)[:nlsp]]
    return out


def block_matching_parallel(Y, par, pool, n_threads):
    Y_sq = (Y ** 2).sum(axis=0)
    n = par['lenrc']
    edges = np.linspace(0, n, 4 * n_threads + 1).astype(int)
    parts = list(pool.map(lambda k: _block_matching_range(Y, Y_sq, par, edges[k], edges[k + 1]),
                          range(len(edges) - 1)))
    return np.concatenate(parts, axis=1)


def _groups_chunk(Y, SigmaCol, blk_chunk, nlsp, no_w3=False):
    """Denoise a chunk of patch groups. blk_chunk: (nlsp, G) patch indices.
    no_w3=True (ablation only): skip the weighted soft-thresholding of the codes."""
    idx = blk_chunk.T                                   # (G, nlsp)
    X = Y[:, idx].transpose(1, 0, 2)                    # (G, p2, nlsp)
    DC = X.mean(axis=2, keepdims=True)
    nD = X - DC
    U, s, _ = np.linalg.svd(nD, full_matrices=False)    # U (G,p2,k), s (G,k)
    sig_i = SigmaCol[idx[:, 0]]                         # (G,)
    s_shr = np.sqrt(np.maximum(s ** 2 - nlsp * sig_i[:, None] ** 2, 0.0))
    sc = SigmaCol[idx]                                  # (G, nlsp)
    Wsc = sc[:, None, :] ** 2 / (s_shr[:, :, None] + 1e-12)
    B = np.matmul(U.transpose(0, 2, 1), nD)             # (G, k, nlsp)
    C = B if no_w3 else np.sign(B) * np.maximum(np.abs(B) - Wsc, 0.0)
    scale = s_shr / (s + 1e-12)
    rec = np.matmul(U, C * scale[:, :, None]) + DC      # (G, p2, nlsp)
    W2 = 1.0 / (sc + 1e-12)                             # (G, nlsp)
    return idx, rec * W2[:, None, :], W2


def wsc_parallel(nim, nSig, par, n_threads=None, no_w2=False, no_w3=False):
    """no_w2 / no_w3 are ablation switches (default off = the full method):
    no_w2: per-patch noise levels are not updated (SigmaCol = sigma in every iteration)
    no_w3: no weighted soft-thresholding of the sparse codes."""
    n_threads = n_threads or os.cpu_count() or 1
    h, w = nim.shape
    par = dict(par)
    par['h'], par['w'], par['ch'] = h, w, 1
    par = search_neighbor_index_fast(par)

    sigma = nSig / 255.0
    delta = adaptive_delta(nSig)
    NY = image2patch_fast(nim, par)
    im_out = nim.copy()
    blk = None
    nlsp = par['nlsp']

    with ThreadPoolExecutor(max_workers=n_threads) as pool:
        for ite in range(par['outerIter']):
            im_out = im_out + delta * (nim - im_out)
            Y = image2patch_fast(im_out, par)
            SigmaCol = par['lambda2'] * np.sqrt(
                np.maximum(sigma ** 2 - np.mean((NY - Y) ** 2, axis=0), 0.0))
            if ite == 0 or no_w2:
                SigmaCol = sigma * np.ones(par['maxrc'])
            if ite == 0:
                blk = block_matching_parallel(Y, par, pool, n_threads)

            Y_hat = np.zeros((par['ps2ch'], par['maxrc']))
            W_hat = np.zeros((par['ps2ch'], par['maxrc']))
            # bounded number of chunks in flight (limits RAM); results are
            # consumed strictly in submission order, i.e. original group order
            starts = iter(range(0, par['lenrc'], CHUNK))
            inflight = deque()
            for _ in range(n_threads):
                a = next(starts, None)
                if a is None:
                    break
                inflight.append(pool.submit(_groups_chunk, Y, SigmaCol, blk[:, a:a + CHUNK], nlsp, no_w3))
            while inflight:
                idx, vals, W2 = inflight.popleft().result()
                a = next(starts, None)
                if a is not None:
                    inflight.append(pool.submit(_groups_chunk, Y, SigmaCol, blk[:, a:a + CHUNK], nlsp, no_w3))
                flat = idx.ravel()
                np.add.at(Y_hat, (slice(None), flat),
                          vals.transpose(1, 0, 2).reshape(vals.shape[1], -1))
                np.add.at(W_hat, (slice(None), flat),
                          np.broadcast_to(W2.ravel(), (par['ps2ch'], flat.size)))
            im_out = pgs2image_fast(Y_hat, W_hat, par)
    return im_out
