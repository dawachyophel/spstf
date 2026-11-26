"""
prepare_split.py
----------------
Builds a patient-wise, leakage-free split of the AAPM Mayo 2016 (3 mm) data.

  Test  : L067, L143, L291, L333   (used for all reported results)
  Val   : L506                     (model selection for supervised methods)
  Train : L096, L109, L192, L286, L310

Outputs (D:\\spstf_python\\data\\):
  patients\\<ID>_ldct.npy, patients\\<ID>_ndct.npy   all 10 patients, float32 [0,1]
  split\\train_ldct.npy, split\\train_ndct.npy
  split\\val_ldct.npy,   split\\val_ndct.npy
  split\\split_manifest.json                          patient lists, slice counts, checks

Checks performed:
  1. Every LDCT slice is paired with the NDCT slice at the same SliceLocation.
  2. No test patient appears in train or val (by patient ID).
  3. No test slice appears in train or val (by pixel hash).
  4. Existing test files in data\\patients\\ are unchanged, so the SPSTF and
     CTformer results already computed stay valid.

Usage:
    python prepare_split.py
    python prepare_split.py --root "C:\\Old laptops\\Dataset"
"""

import argparse
import glob
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pydicom
from tqdm import tqdm

HU_MIN, HU_MAX = -1024.0, 3072.0

TEST  = ['L067', 'L143', 'L291', 'L333']
VAL   = ['L506']
TRAIN = ['L096', 'L109', 'L192', 'L286', 'L310']

DATA_DIR  = Path('data')
PAT_DIR   = DATA_DIR / 'patients'
SPLIT_DIR = DATA_DIR / 'split'


def normalise(img_hu):
    img = np.clip(img_hu, HU_MIN, HU_MAX)
    return ((img - HU_MIN) / (HU_MAX - HU_MIN)).astype(np.float32)


def list_files(folder):
    files = sorted(glob.glob(os.path.join(folder, '**', '*.IMA'), recursive=True))
    if not files:
        files = sorted(glob.glob(os.path.join(folder, '**', '*.dcm'), recursive=True))
    return files


def load_series(folder, desc):
    """Same file ordering as prepare_patients.py (sorted file names)."""
    imgs, locs = [], []
    for f in tqdm(list_files(folder), desc=desc, leave=False):
        ds = pydicom.dcmread(f)
        img = ds.pixel_array.astype(np.float32)
        img = img * float(ds.RescaleSlope) + float(ds.RescaleIntercept)
        imgs.append(normalise(img))
        locs.append(round(float(getattr(ds, 'SliceLocation', np.nan)), 2))
    return np.stack(imgs), np.array(locs)


def slice_hashes(arr):
    return {hashlib.md5(s.tobytes()).hexdigest() for s in arr}


def load_patient(root, pid):
    ld, ld_loc = load_series(os.path.join(root, 'quarter_3mm', pid), f'{pid} LDCT')
    nd, nd_loc = load_series(os.path.join(root, 'full_3mm', pid), f'{pid} NDCT')
    if ld.shape != nd.shape:
        raise RuntimeError(f'{pid}: LDCT {ld.shape} vs NDCT {nd.shape}')
    if not np.all(np.isnan(ld_loc)) and not np.allclose(ld_loc, nd_loc, atol=0.01):
        bad = int(np.sum(~np.isclose(ld_loc, nd_loc, atol=0.01)))
        raise RuntimeError(f'{pid}: {bad} slices with mismatched SliceLocation')
    return ld, nd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=r'C:\Old laptops\Dataset',
                    help='Folder containing quarter_3mm and full_3mm')
    args = ap.parse_args()

    assert not set(TEST) & set(TRAIN + VAL), 'test patient in train/val'
    PAT_DIR.mkdir(parents=True, exist_ok=True)
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)

    manifest = {'root': args.root, 'test': TEST, 'val': VAL, 'train': TRAIN,
                'normalisation': f'HU clipped to [{HU_MIN}, {HU_MAX}] -> [0, 1]',
                'slices': {}, 'checks': {}}

    # 1. Load every patient, check pairing, save per-patient arrays
    for pid in TEST + VAL + TRAIN:
        ld, nd = load_patient(args.root, pid)
        manifest['slices'][pid] = int(ld.shape[0])

        ld_path, nd_path = PAT_DIR / f'{pid}_ldct.npy', PAT_DIR / f'{pid}_ndct.npy'
        if pid in TEST and ld_path.exists() and nd_path.exists():
            # Load fully (no memory map) so Windows releases the file handle
            old_ld = np.load(ld_path)
            old_nd = np.load(nd_path)
            same = (old_ld.shape == ld.shape and np.array_equal(old_ld, ld)
                    and old_nd.shape == nd.shape and np.array_equal(old_nd, nd))
            del old_ld, old_nd
            manifest['checks'][f'{pid}_existing_test_file_unchanged'] = bool(same)
            if same:
                print(f'  {pid}: {ld.shape[0]} slices, existing test files identical (kept)')
                continue
            print(f'  WARNING {pid}: existing test file differs; '
                  'SPSTF/CTformer results must be recomputed.')
        np.save(ld_path, ld)
        np.save(nd_path, nd)
        print(f'  {pid}: {ld.shape[0]} slices saved')

    # 2. Build train and val arrays
    for name, pids in [('train', TRAIN), ('val', VAL)]:
        ld = np.concatenate([np.load(PAT_DIR / f'{p}_ldct.npy') for p in pids])
        nd = np.concatenate([np.load(PAT_DIR / f'{p}_ndct.npy') for p in pids])
        np.save(SPLIT_DIR / f'{name}_ldct.npy', ld)
        np.save(SPLIT_DIR / f'{name}_ndct.npy', nd)
        manifest[f'n_{name}'] = int(ld.shape[0])
        print(f'  {name}: {ld.shape[0]} slices from {pids}')

    # 3. Pixel-level leakage check
    train_val_hashes = set()
    for p in TRAIN + VAL:
        train_val_hashes |= slice_hashes(np.load(PAT_DIR / f'{p}_ldct.npy', mmap_mode='r'))
    overlap = sum(len(slice_hashes(np.load(PAT_DIR / f'{p}_ldct.npy', mmap_mode='r'))
                      & train_val_hashes) for p in TEST)
    manifest['checks']['test_slices_found_in_train_or_val'] = overlap
    manifest['n_test'] = sum(manifest['slices'][p] for p in TEST)

    with open(SPLIT_DIR / 'split_manifest.json', 'w') as f:
        json.dump(manifest, f, indent=2)

    print('\n' + '=' * 60)
    print(f"  Train {manifest['n_train']} | Val {manifest['n_val']} | "
          f"Test {manifest['n_test']} slices")
    print(f'  Test slices found in train/val: {overlap}  (must be 0)')
    for k, v in manifest['checks'].items():
        print(f'  {k}: {v}')
    print(f'  Manifest: {SPLIT_DIR / "split_manifest.json"}')
    print('=' * 60)


if __name__ == '__main__':
    main()
