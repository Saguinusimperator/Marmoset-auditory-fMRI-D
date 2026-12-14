#!/usr/bin/env python3
"""
Split an ROI mask into Voronoi parcels defined by geodesic distance to seed vertices.

Output is written as .func.gii so it can be loaded directly as a metric file in wb_view.
"""

from __future__ import annotations

import argparse
import copy
import heapq

import nibabel as nib
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--surf", required=True, help="Path to surface GIFTI")
    parser.add_argument("--roi_label", required=True, help="Path to ROI mask GIFTI")
    parser.add_argument("--seeds", required=True, help="Text file with one seed vertex per line")
    parser.add_argument("--output", required=True, help="Output func.gii path")
    parser.add_argument(
        "--roi_value",
        type=int,
        default=0,
        help="ROI value in roi_label; 0 means any non-zero vertex is inside the ROI",
    )
    return parser.parse_args()


def build_adjacency(surf_gii):
    coords = surf_gii.darrays[0].data
    faces = surf_gii.darrays[1].data.astype(int)
    n_verts = coords.shape[0]
    adj = [set() for _ in range(n_verts)]
    for f in faces:
        a, b, c = f
        adj[a].add(b)
        adj[a].add(c)
        adj[b].add(a)
        adj[b].add(c)
        adj[c].add(a)
        adj[c].add(b)
    return adj, coords


def load_seed_vertices(path):
    with open(path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]
    if not lines:
        raise ValueError(f"No seed vertices found in {path}")
    return [int(line) for line in lines]


def geodesic_voronoi(adj, coords, roi_mask, seed_vertices):
    n_verts = len(adj)
    label_map = np.zeros(n_verts, dtype=np.int32)
    dist_map = np.full(n_verts, np.inf)

    heap = []
    for seed_label, sv in enumerate(seed_vertices, start=1):
        if sv < 0 or sv >= n_verts:
            raise IndexError(f"Seed vertex {sv} is out of range 0..{n_verts - 1}")
        if not roi_mask[sv]:
            raise ValueError(f"Seed vertex {sv} is not inside the ROI mask")
        dist_map[sv] = 0.0
        label_map[sv] = seed_label
        heapq.heappush(heap, (0.0, sv, seed_label))

    while heap:
        cur_dist, v, cur_label = heapq.heappop(heap)
        if cur_dist > dist_map[v]:
            continue
        for nb in adj[v]:
            if not roi_mask[nb]:
                continue
            edge_len = float(np.linalg.norm(coords[v] - coords[nb]))
            new_dist = cur_dist + edge_len
            if new_dist < dist_map[nb]:
                dist_map[nb] = new_dist
                label_map[nb] = cur_label
                heapq.heappush(heap, (new_dist, nb, cur_label))

    return label_map


def build_output_gifti(template_gii, label_map):
    out_gii = copy.deepcopy(template_gii)
    out_gii.darrays = []
    out_gii.labeltable = nib.gifti.GiftiLabelTable()

    out_darray = nib.gifti.GiftiDataArray(
        data=label_map.astype(np.float32),
        intent=nib.nifti1.intent_codes["NIFTI_INTENT_NORMAL"],
        datatype="NIFTI_TYPE_FLOAT32",
    )
    out_gii.add_gifti_data_array(out_darray)
    return out_gii


def main():
    args = parse_args()

    print("Loading surface ...")
    surf_gii = nib.load(args.surf)
    adj, coords = build_adjacency(surf_gii)

    print("Loading ROI mask ...")
    roi_gii = nib.load(args.roi_label)
    roi_data = np.asarray(roi_gii.darrays[0].data, dtype=float)
    if args.roi_value == 0:
        roi_mask = roi_data != 0
    else:
        roi_mask = roi_data == args.roi_value
    print(f"  ROI vertices: {int(roi_mask.sum())}")

    print("Loading seed vertices ...")
    seed_vertices = load_seed_vertices(args.seeds)
    print(f"  Seed vertices ({len(seed_vertices)}): {seed_vertices}")

    print("Running geodesic Voronoi split ...")
    label_map = geodesic_voronoi(adj, coords, roi_mask, seed_vertices)
    label_map[~roi_mask] = 0

    unlabeled_count = int(np.count_nonzero(roi_mask & (label_map == 0)))
    if unlabeled_count:
        raise RuntimeError(f"{unlabeled_count} ROI vertices were not assigned to any Voronoi region")

    print("\nSplit summary:")
    for lv, sv in enumerate(seed_vertices, start=1):
        cnt = int((label_map == lv).sum())
        print(f"  Region {lv} (seed v={sv}): {cnt} vertices")

    print(f"\nSaving to {args.output} ...")
    out_gii = build_output_gifti(roi_gii, label_map)
    nib.save(out_gii, args.output)
    print("Done.")


if __name__ == "__main__":
    main()
