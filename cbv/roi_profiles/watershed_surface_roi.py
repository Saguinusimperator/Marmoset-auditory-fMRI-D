#!/usr/bin/env python3
"""
Marker-controlled watershed split on a surface ROI.

Use case:
- one connected ROI mask on surface
- one metric file (for example spmT.func.gii)
- two or more peak vertices as watershed markers
- optional valley/boundary vertex to cut before flooding

Output:
- a .func.gii file with 0 outside ROI, and 1..N for watershed parcels
"""

from __future__ import annotations

import argparse
import copy
import heapq

import nibabel as nib
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--surf", required=True, help="Surface GIFTI, e.g. surf.gii")
    parser.add_argument("--metric", required=True, help="Metric GIFTI used for watershed height, e.g. spmT.func.gii")
    parser.add_argument("--roi_mask", required=True, help="ROI mask GIFTI; non-zero vertices are inside ROI")
    parser.add_argument("--seeds", required=True, help="Text file with one peak vertex per line")
    parser.add_argument("--output", required=True, help="Output .func.gii path")
    parser.add_argument(
        "--roi_value",
        type=int,
        default=0,
        help="If 0, any non-zero value in roi_mask is treated as ROI; otherwise only vertices equal to roi_value are used",
    )
    parser.add_argument(
        "--cut_vertex",
        type=int,
        default=-1,
        help="Optional valley/boundary vertex to remove from ROI before watershed",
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
        vertices = [int(line.strip()) for line in f if line.strip()]
    if not vertices:
        raise ValueError(f"No seed vertices found in {path}")
    return vertices


def marker_watershed(adj, metric, roi_mask, seed_vertices):
    n_verts = len(adj)
    labels = np.zeros(n_verts, dtype=np.int32)
    visit_score = np.full(n_verts, -np.inf, dtype=np.float32)
    heap = []

    for seed_label, sv in enumerate(seed_vertices, start=1):
        if sv < 0 or sv >= n_verts:
            raise IndexError(f"Seed vertex {sv} is out of range 0..{n_verts - 1}")
        if not roi_mask[sv]:
            raise ValueError(f"Seed vertex {sv} is not inside ROI")
        score = float(metric[sv])
        labels[sv] = seed_label
        visit_score[sv] = score
        heapq.heappush(heap, (-score, sv, seed_label))

    while heap:
        neg_score, v, seed_label = heapq.heappop(heap)
        score = -neg_score
        if score < visit_score[v]:
            continue

        for nb in adj[v]:
            if not roi_mask[nb]:
                continue

            # Watershed-style flooding:
            # region expands through the highest remaining neighboring metric.
            new_score = min(score, float(metric[nb]))
            if new_score > visit_score[nb]:
                visit_score[nb] = new_score
                labels[nb] = seed_label
                heapq.heappush(heap, (-new_score, nb, seed_label))

    return labels


def build_output_gifti(template_gii, labels):
    out_gii = copy.deepcopy(template_gii)
    out_gii.darrays = []
    out_gii.labeltable = nib.gifti.GiftiLabelTable()

    out_darray = nib.gifti.GiftiDataArray(
        data=labels.astype(np.float32),
        intent=nib.nifti1.intent_codes["NIFTI_INTENT_NORMAL"],
        datatype="NIFTI_TYPE_FLOAT32",
    )
    out_gii.add_gifti_data_array(out_darray)
    return out_gii


def main():
    args = parse_args()

    print("Loading surface ...")
    surf_gii = nib.load(args.surf)
    adj, _ = build_adjacency(surf_gii)

    print("Loading metric ...")
    metric_gii = nib.load(args.metric)
    metric = np.asarray(metric_gii.darrays[0].data, dtype=np.float32)

    print("Loading ROI mask ...")
    roi_gii = nib.load(args.roi_mask)
    roi_data = np.asarray(roi_gii.darrays[0].data, dtype=np.float32)
    if args.roi_value == 0:
        roi_mask = roi_data != 0
    else:
        roi_mask = roi_data == args.roi_value

    if args.cut_vertex >= 0:
        if args.cut_vertex >= roi_mask.shape[0]:
            raise IndexError(f"cut_vertex {args.cut_vertex} is out of range")
        roi_mask[args.cut_vertex] = False
        print(f"Cut boundary vertex from ROI: {args.cut_vertex}")

    print(f"ROI vertices: {int(roi_mask.sum())}")

    print("Loading seed vertices ...")
    seeds = load_seed_vertices(args.seeds)
    print(f"Seed vertices ({len(seeds)}): {seeds}")

    print("Running marker-controlled watershed ...")
    labels = marker_watershed(adj, metric, roi_mask, seeds)
    labels[~roi_mask] = 0

    unlabeled = int(np.count_nonzero(roi_mask & (labels == 0)))
    if unlabeled:
        raise RuntimeError(f"{unlabeled} ROI vertices were not assigned to any watershed parcel")

    print("\nSplit summary:")
    for i, seed in enumerate(seeds, start=1):
        count = int((labels == i).sum())
        print(f"  Region {i} (seed v={seed}): {count} vertices")

    print(f"\nSaving to {args.output} ...")
    out_gii = build_output_gifti(roi_gii, labels)
    nib.save(out_gii, args.output)
    print("Done.")


if __name__ == "__main__":
    main()
