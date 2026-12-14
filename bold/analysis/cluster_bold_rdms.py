"""Single-linkage clustering of the rows of CoSMoMVPA DISTATIS ROI RDMs."""

import argparse
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.cluster.hierarchy import linkage, ClusterWarning


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--distatis-mat', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()
    data = loadmat(args.distatis_mat)
    matrices = data['all_cm']
    rows, cells = [], []
    for index, roi in enumerate(data['roi_ids'].ravel()):
        matrix = matrices[:, :, index]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', ClusterWarning)
            tree = linkage(matrix, method='single', metric='euclidean')
        for step, (left, right, height, n) in enumerate(tree):
            rows.append(dict(roi_id=int(roi), step=step+1, left=int(left), right=int(right),
                             height=height, n_leaves=int(n)))
        for i, j in np.ndindex(8, 8):
            cells.append(dict(roi_id=int(roi), row_condition=i+1, column_condition=j+1,
                              dissimilarity=matrix[i, j]))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output_dir / 'roi_single_linkage.tsv', sep='\t', index=False)
    pd.DataFrame(cells).to_csv(args.output_dir / 'group_compromise_rdms.tsv', sep='\t', index=False)


if __name__ == '__main__':
    main()
