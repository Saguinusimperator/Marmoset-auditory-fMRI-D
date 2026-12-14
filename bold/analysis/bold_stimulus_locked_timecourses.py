"""Extract cluster-mean stimulus-locked BOLD percentage-signal-change curves.

Supply the selected representative cluster masks from the pooled Intact-minus-
Phase contrast. --run ANIMAL SESSION EPI ONSET_MAT ONSET_ROW is repeated for
qualified runs; ONSET_ROW is the one-based cell index in onset_time. EPI images
and masks must share a grid. Original calculation: prestimulus normalization
per event, equal run means within session, equal session means within animal,
then mean/SEM across animals. The display-time shift is explicit (+0.8 s).
"""

import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat
from bold_analysis_common import image_data


def event_curves(signal, onsets, time, tr):
    curves = np.full((16, len(time)), np.nan)
    for condition, onset in enumerate(onsets):
        frame = np.rint((float(onset) + time) / tr).astype(int)
        if not np.allclose(frame * tr - float(onset), time, atol=1e-6):
            raise ValueError('Onsets and time samples must have the same TR phase')
        valid = (frame >= 0) & (frame < len(signal))
        baseline_samples = time < 0
        if not np.all(valid[baseline_samples]):
            raise ValueError('Missing prestimulus baseline volumes')
        baseline = float(signal[frame[baseline_samples]].mean())
        if not np.isfinite(baseline) or baseline <= 0:
            raise ValueError('Invalid prestimulus baseline')
        curves[condition, valid] = 100 * (signal[frame[valid]] - baseline) / baseline
    return curves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mask', action='append', nargs=2, required=True, metavar=('NAME','MASK'))
    parser.add_argument('--run', action='append', nargs=5, required=True,
                        metavar=('ANIMAL','SESSION','EPI','ONSET_MAT','ONSET_ROW'))
    parser.add_argument('--tr', type=float, default=3.)
    parser.add_argument('--start', type=float, default=-6.8)
    parser.add_argument('--stop', type=float, default=26.2)
    parser.add_argument('--time-shift', type=float, default=.8,
                        help='Display time added after extraction; nominal design onset remains unchanged')
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()
    time = np.round(np.arange(args.start,args.stop+args.tr*.1,args.tr), 6)
    masks = [(name,*image_data(path)) for name,path in args.mask]
    runs = defaultdict(list)
    for animal, session, epi, onset_mat, row in args.run:
        reference, data = image_data(epi)
        cells = loadmat(onset_mat)['onset_time']
        onsets = np.asarray(cells.ravel(order='F')[int(row)-1],dtype=float).ravel()
        if onsets.size != 16:
            raise ValueError('Each onset_time cell must contain the 16 condition onsets')
        for name, mask_image, mask in masks:
            if mask_image.shape != reference.shape[:3] or not np.allclose(mask_image.affine,reference.affine):
                raise ValueError('Cluster masks and EPI must share a grid')
            if not np.any(mask > 0):
                raise ValueError(f'Empty cluster mask: {name}')
            signal = data[mask > 0].mean(axis=0)
            runs[(animal,session,name)].append(event_curves(signal,onsets,time,args.tr))
    sessions = defaultdict(list)
    for (animal, session, cluster), values in runs.items():
        sessions[(animal,cluster)].append(np.nanmean(values,axis=0))
    rows = []
    for (animal,cluster), values in sessions.items():
        conditions = np.nanmean(values,axis=0)
        for label, indices in [('Intact',slice(0,8)),('Phase-Scrambled',slice(8,16))]:
            curve = np.nanmean(conditions[indices],axis=0)
            for t, value in zip(time,curve):
                rows.append(dict(animal=animal,cluster=cluster,condition=label,
                                 nominal_time_s=t,time_s=t+args.time_shift,psc=value,
                                 n_sessions=len(values)))
    table = pd.DataFrame(rows)
    group = table.groupby(['cluster','condition','nominal_time_s','time_s'],as_index=False).agg(
        mean_psc=('psc','mean'),sd_psc=('psc','std'),n_animals=('psc','count'))
    group['sem_psc'] = group.sd_psc / np.sqrt(group.n_animals)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    table.to_csv(args.output_dir/'animal_cluster_timecourses.tsv',sep='\t',index=False)
    group.to_csv(args.output_dir/'group_cluster_timecourses.tsv',sep='\t',index=False)


if __name__ == '__main__':
    main()
