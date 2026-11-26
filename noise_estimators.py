"""
noise_estimators.py
-------------------
Blind (reference-free) noise estimators for CT images normalised to [0, 1]
from the HU range [-1024, 3072].

  mad_sigma  wavelet-domain MAD on the finest diagonal subband
             (Donoho & Johnstone 1994). Assumes white noise, so it
             underestimates the spatially correlated noise of FBP-reconstructed CT.

  gni_sigma  global noise index: mode of the local standard deviation within
             homogeneous soft tissue (Christianson et al., AJR 2015).
             Measures total pixel noise, including correlated components,
             and needs no reference image.

  ref_sigma  reference-based value std(LDCT - NDCT), for VALIDATION ONLY.
             Not used by any denoiser.

All functions return sigma in [0, 1] intensity units; nSig = 255 * sigma.
"""

import numpy as np
import pywt
from scipy.ndimage import uniform_filter, gaussian_filter1d

HU_MIN, HU_RANGE = -1024.0, 4096.0


def mad_sigma(img):
    _, (_, _, hh) = pywt.dwt2(img, 'haar')
    return float(np.median(np.abs(hh)) / 0.6745)


def gni_sigma(img, win=7, tissue_hu=(0.0, 100.0), min_pixels=2000):
    """Mode of the local-std histogram over soft-tissue pixels."""
    img = img.astype(np.float64)
    hu = img * HU_RANGE + HU_MIN
    mean = uniform_filter(hu, win)
    var = np.maximum(uniform_filter(hu * hu, win) - mean * mean, 0.0)
    std = np.sqrt(var * win * win / (win * win - 1))  # unbiased local std (HU)

    lo, hi = tissue_hu
    mask = (mean >= lo) & (mean <= hi)
    if mask.sum() < min_pixels:            # fall back to a wider tissue range
        mask = (mean >= -150.0) & (mean <= 250.0)
    if mask.sum() < min_pixels:            # no soft tissue: use non-air pixels
        mask = mean > -500.0
    vals = std[mask]
    vals = vals[vals < np.percentile(vals, 99)]

    hist, edges = np.histogram(vals, bins=200)
    hist = gaussian_filter1d(hist.astype(np.float64), 2)
    k = int(np.argmax(hist))
    mode_hu = 0.5 * (edges[k] + edges[k + 1])
    return float(mode_hu / HU_RANGE)


def ref_sigma(ld, nd, body_hu=-500.0):
    """std(LDCT - NDCT) inside the body (NDCT > body_hu). Validation only."""
    ld = ld.astype(np.float64)
    nd = nd.astype(np.float64)
    body = nd * HU_RANGE + HU_MIN > body_hu
    diff = (ld - nd)[body] if body.sum() > 1000 else (ld - nd).ravel()
    return float(np.std(diff))
