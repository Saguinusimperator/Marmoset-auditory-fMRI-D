"""Combine accepted session-level CBV laminar ROI raw-beta profiles."""

import argparse
import csv
import math
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', required=True, type=Path,
                        help='Directory containing the accepted sub*_*.tsv hemisphere tables.')
    parser.add_argument('--output-file', required=True, type=Path,
                        help='Combined session-level raw-beta TSV.')
    return parser.parse_args()


ROIS = {f'roi_{i}': name for i, name in enumerate(
    ('AU-C', 'AU-L', 'LIT', 'AU-R', 'LS-C', 'LS-R'), start=1)}
CALLS = ('Phee', 'Trill', 'Twitter', 'Tsikek')


def main(input_dir, output_file):
    RAW = Path(input_dir)
    files = sorted(RAW.glob('sub*_*.tsv'))
    if not files:
        raise ValueError('No session hemisphere tables found')
    condition_path = Path(output_file)
    condition_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ('subj', 'session', 'hemisphere', 'ROI_Name', 'ROI_Display',
              'call_type', 'condition', 'con_idx', 'layer_idx', 'display_layer',
              'raw_beta')
    sessions = set()
    seen = set()
    with condition_path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter='\t')
        writer.writeheader()
        for path in files:
            with path.open(newline='', encoding='utf-8') as source:
                rows = list(csv.DictReader(source, delimiter='\t'))
            if len(rows) != 960:
                raise ValueError(f'Incomplete hemisphere table: {path} ({len(rows)} rows)')
            for row in rows:
                animal = row['subj']
                session = row['session']
                hemi = row['hemisphere']
                roi = row['ROI_Name']
                con = int(row['con_idx'])
                layer = int(row['layer_idx'])
                key = (animal, session, hemi, roi, con, layer)
                if key in seen:
                    raise ValueError(f'Duplicate condition/depth record: {key}')
                seen.add(key)
                sessions.add((animal, session))
                raw = float(row['raw_beta'])
                if not math.isfinite(raw):
                    raise ValueError(f'Nonfinite session beta: {key}')
                call = CALLS[(con - 1) % 4]
                output = dict(subj=animal, session=session, hemisphere=hemi,
                              ROI_Name=roi, ROI_Display=ROIS[roi],
                              call_type=call,
                              condition='Intact' if con <= 4 else 'PhaseScrambled',
                              con_idx=con, layer_idx=layer, display_layer=21-layer,
                              raw_beta=raw)
                writer.writerow(output)
    hemispheres = {(animal, session, hemi) for animal, session, hemi, *_ in seen}
    for animal, session in sessions:
        if {hemi for a, s, hemi in hemispheres if (a, s) == (animal, session)} != {'left', 'right'}:
            raise ValueError(f'Expected both hemispheres for {animal}/{session}')
    print(f'{len(sessions)} sessions, {len(seen)} raw-beta profile rows')
    print(condition_path)


if __name__ == '__main__':
    args = parse_args()
    main(args.input_dir, args.output_file)
