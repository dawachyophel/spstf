"""
prepare_mayo2020.py
-------------------
Converts the downloaded Mayo LDCT-and-Projection-data (Mayo-2020) image series
into the same per-patient arrays used for Mayo-2016:

  data\\mayo2020\\<ID>_ldct.npy, data\\mayo2020\\<ID>_ndct.npy   float32 in [0, 1]
  data\\mayo2020\\acquisition.csv   scanner, kernel, slice thickness, kVp, mAs,
                                    pixel spacing per patient and series
  data\\mayo2020\\manifest.json     slice counts and pairing checks

Normalisation is identical to Mayo-2016 (prepare_split.py):
  HU clipped to [-1024, 3072], then mapped linearly to [0, 1].

Pairing: low-dose and full-dose slices are matched by table position
(ImagePositionPatient z). Unmatched slices are dropped and reported.

Usage:
  python prepare_mayo2020.py
  python prepare_mayo2020.py --src D:\\Mayo2020 --out data\\mayo2020
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pydicom
from tqdm import tqdm

HU_MIN, HU_MAX = -1024.0, 3072.0
FULL, LOW = 'Full Dose Images', 'Low Dose Images'


def normalise(hu):
    return ((np.clip(hu, HU_MIN, HU_MAX) - HU_MIN) / (HU_MAX - HU_MIN)).astype(np.float32)


def load_series(folder, desc):
    """Returns {z_position: HU image} and the header of the first file."""
    files = sorted(Path(folder).glob('*.dcm'))
    if not files:
        raise RuntimeError(f'No .dcm files in {folder}')
    slices, first = {}, None
    for f in tqdm(files, desc=desc, leave=False):
        ds = pydicom.dcmread(f)
        if first is None:
            first = ds
        z = round(float(ds.ImagePositionPatient[2]), 2)
        img = ds.pixel_array.astype(np.float32) * float(ds.RescaleSlope) + float(ds.RescaleIntercept)
        if z in slices:
            raise RuntimeError(f'{folder}: duplicate slice position z={z}')
        slices[z] = img
    return slices, first


def header_info(ds, pid, series):
    def g(tag, default=''):
        v = getattr(ds, tag, default)
        return list(v) if isinstance(v, pydicom.multival.MultiValue) else v
    return {'patient': pid, 'series': series,
            'manufacturer': g('Manufacturer'), 'model': g('ManufacturerModelName'),
            'kernel': g('ConvolutionKernel'), 'slice_thickness_mm': g('SliceThickness'),
            'pixel_spacing_mm': g('PixelSpacing'), 'kvp': g('KVP'),
            'exposure_mAs': g('Exposure'), 'tube_current_mA': g('XRayTubeCurrent'),
            'rows': g('Rows'), 'columns': g('Columns')}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default=r'D:\Mayo2020')
    ap.add_argument('--out', default=str(Path('data') / 'mayo2020'))
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    smap = list(csv.DictReader(open(src / 'series_map.csv')))
    patients = sorted({r['PatientID'] for r in smap})

    acq, manifest = [], {'source': str(src), 'normalisation':
                         f'HU clipped to [{HU_MIN}, {HU_MAX}] -> [0, 1]', 'patients': {}}
    for pid in patients:
        uid = {r['SeriesDescription']: r['SeriesInstanceUID'] for r in smap if r['PatientID'] == pid}
        nd, nd_hdr = load_series(src / pid / uid[FULL], f'{pid} full')
        ld, ld_hdr = load_series(src / pid / uid[LOW], f'{pid} low')
        acq += [header_info(nd_hdr, pid, FULL), header_info(ld_hdr, pid, LOW)]

        common = sorted(set(nd) & set(ld), reverse=True)        # head to feet
        dropped = len(set(nd) ^ set(ld))
        ld_arr = np.stack([normalise(ld[z]) for z in common])
        nd_arr = np.stack([normalise(nd[z]) for z in common])
        if ld_arr.shape != nd_arr.shape:
            raise RuntimeError(f'{pid}: shape mismatch {ld_arr.shape} vs {nd_arr.shape}')

        np.save(out / f'{pid}_ldct.npy', ld_arr)
        np.save(out / f'{pid}_ndct.npy', nd_arr)
        diff_hu = float(np.std(ld_arr - nd_arr) * (HU_MAX - HU_MIN))
        manifest['patients'][pid] = {'n_slices': len(common), 'unpaired_dropped': dropped,
                                     'shape': list(ld_arr.shape),
                                     'region': 'chest' if pid.startswith('C') else 'abdomen',
                                     'std_ldct_minus_ndct_HU': round(diff_hu, 2)}
        print(f'  {pid}: {len(common)} paired slices, {dropped} unpaired dropped, '
              f'shape {ld_arr.shape}, std(LD-ND) = {diff_hu:.1f} HU')

    with open(out / 'acquisition.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(acq[0]))
        w.writeheader()
        w.writerows(acq)
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2))

    print('\nAcquisition parameters:')
    for a in acq:
        print(f"  {a['patient']} {a['series']:17s} {a['model']}, kernel {a['kernel']}, "
              f"{a['slice_thickness_mm']} mm, {a['kvp']} kVp, {a['exposure_mAs']} mAs, "
              f"{a['rows']}x{a['columns']}, spacing {a['pixel_spacing_mm']}")
    print(f'\nSaved to {out}')


if __name__ == '__main__':
    main()
