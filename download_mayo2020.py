"""
download_mayo2020.py
--------------------
Downloads a small external test set from the Mayo LDCT-and-Projection-data
collection (TCIA, DOI 10.7937/9npb-2637), now hosted openly by the NCI Imaging
Data Commons. No login is needed.

Only the reconstructed image series are downloaded (Full Dose Images and
Low Dose Images), never the large projection data. Chest cases are at 10% dose,
abdomen/liver cases at 25% dose.

Patients are chosen automatically:
  - Siemens cases that have both image series with equal slice counts
  - scanned on a DIFFERENT Siemens model from the Mayo-2016 training data
    (read from one of your Mayo-2016 DICOM files), if enough such cases exist
  - first N chest (C...) and first N liver (L...) IDs in sorted order
  - none of the ten Mayo-2016 patients

Usage:
  pip install --upgrade idc-index
  python download_mayo2020.py --dry_run            (shows selection and size only)
  python download_mayo2020.py                       (downloads to D:\\Mayo2020)
  python download_mayo2020.py --n_per_type 3 --out D:\\Mayo2020
"""

import argparse
import glob
import os
from pathlib import Path

import pandas as pd
import pydicom
from idc_index import IDCClient

COLLECTION = 'ldct_and_projection_data'
MAYO2016_IDS = {'L067', 'L096', 'L109', 'L143', 'L192', 'L286',
                'L291', 'L310', 'L333', 'L506'}


def training_scanner_model(root):
    files = glob.glob(os.path.join(root, 'full_3mm', 'L096', '**', '*.IMA'), recursive=True) \
        or glob.glob(os.path.join(root, 'full_3mm', 'L096', '**', '*.dcm'), recursive=True)
    if not files:
        return None
    ds = pydicom.dcmread(files[0], stop_before_pixels=True)
    return str(getattr(ds, 'ManufacturerModelName', '')).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=r'D:\Mayo2020')
    ap.add_argument('--n_per_type', type=int, default=3)
    ap.add_argument('--train_root', default=r'C:\Old laptops\Dataset',
                    help='Mayo-2016 DICOM root, used only to read the scanner model')
    ap.add_argument('--dry_run', action='store_true')
    args = ap.parse_args()

    client = IDCClient()
    print('IDC data version:', client.get_idc_version())
    df = client.sql_query(f"""
        SELECT PatientID, SeriesInstanceUID, SeriesDescription, ManufacturerModelName,
               instanceCount, series_size_MB
        FROM index
        WHERE collection_id = '{COLLECTION}'
          AND SeriesDescription IN ('Full Dose Images', 'Low Dose Images')
          AND lower(Manufacturer) LIKE '%siemens%'
    """)

    # patients with both series and identical slice counts
    piv = df.pivot_table(index='PatientID', columns='SeriesDescription',
                         values='instanceCount', aggfunc='first').dropna()
    ok = piv[piv['Full Dose Images'] == piv['Low Dose Images']].index
    ok = [p for p in ok if p not in MAYO2016_IDS]
    model = df.groupby('PatientID').ManufacturerModelName.first()

    train_model = training_scanner_model(args.train_root)
    print(f'Mayo-2016 training scanner model: {train_model or "unknown"}')

    def norm(s):
        return ''.join(s.lower().split())

    chosen = []
    for t in ('C', 'L'):
        cands = sorted(p for p in ok if p.startswith(t))
        other = [p for p in cands if train_model and norm(model[p]) != norm(train_model)]
        pool = other if len(other) >= args.n_per_type else cands
        chosen += pool[:args.n_per_type]

    sel = df[df.PatientID.isin(chosen)].sort_values(['PatientID', 'SeriesDescription'])
    print('\nSelected series:')
    print(sel[['PatientID', 'ManufacturerModelName', 'SeriesDescription',
               'instanceCount', 'series_size_MB']].to_string(index=False))
    print(f'\nTotal size: {sel.series_size_MB.sum() / 1024:.2f} GB')

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sel.to_csv(out / 'series_map.csv', index=False)
    print(f'Series map written to {out / "series_map.csv"}')

    if args.dry_run:
        print('Dry run only; nothing downloaded.')
        return

    client.download_from_selection(
        downloadDir=str(out),
        seriesInstanceUID=list(sel.SeriesInstanceUID),
        dirTemplate='%PatientID/%SeriesInstanceUID',
        show_progress_bar=True)
    # verify every series arrived complete
    ok_all = True
    for _, r in sel.iterrows():
        n = len(list((out / r.PatientID / r.SeriesInstanceUID).glob('*.dcm')))
        status = 'OK' if n == r.instanceCount else 'INCOMPLETE'
        ok_all &= n == r.instanceCount
        print(f'  {r.PatientID}  {r.SeriesDescription:17s} {n:4d}/{r.instanceCount} files  {status}')
    print('\nAll series complete.' if ok_all else
          '\nSome series are incomplete: run the same command again to resume.')

    try:
        cites = client.citations_from_selection(seriesInstanceUID=list(sel.SeriesInstanceUID))
        (out / 'citations.txt').write_text('\n\n'.join(cites), encoding='utf-8')
        print(f'Data citations written to {out / "citations.txt"}')
    except Exception as e:
        print(f'(Citation lookup skipped: {e.__class__.__name__})')


if __name__ == '__main__':
    main()
