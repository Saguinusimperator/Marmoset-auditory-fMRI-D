#!/usr/bin/env python3
"""
Read peak vertices for Voronoi splitting.

Priority:
1. Peaks explicitly written by plot_border_profile.py
2. Manual peak files in the same directory
3. profile_summary.tsv in the same directory
4. Automatic local-peak detection from *_profile.txt
"""

from __future__ import annotations

import argparse
import csv
import os
import re
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
from scipy.signal import argrelmax


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile_txt", required=True, help="Path to *_profile.txt")
    parser.add_argument("--output_dir", required=True, help="Output directory")
    parser.add_argument("--order", type=int, default=3)
    parser.add_argument("--min_t", type=float, default=2.4)
    return parser.parse_args()


def load_profile(profile_txt: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = np.loadtxt(profile_txt, skiprows=1, usecols=(0, 1, 2))
    data = np.atleast_2d(data)
    if data.shape[1] < 3:
        raise ValueError(f"Expected at least 3 columns in {profile_txt}, got shape {data.shape}")
    return data[:, 0].astype(int), data[:, 1].astype(int), data[:, 2].astype(float)


def dedup_profile(
    orders: np.ndarray, vertices: np.ndarray, t_values: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    _, unique_idx = np.unique(vertices, return_index=True)
    unique_idx = np.sort(unique_idx)
    vertices = vertices[unique_idx]
    t_values = t_values[unique_idx]
    orders = np.arange(1, len(vertices) + 1)
    return orders, vertices, t_values


def build_vertex_lookup(
    orders: np.ndarray, vertices: np.ndarray, t_values: np.ndarray
) -> Dict[int, Tuple[int, float]]:
    return {int(v): (int(order), float(t)) for order, v, t in zip(orders, vertices, t_values)}


def normalize_vertex_list(values: Iterable[int]) -> List[int]:
    out = []
    seen = set()
    for value in values:
        iv = int(value)
        if iv not in seen:
            out.append(iv)
            seen.add(iv)
    return out


def load_vertex_file(path: str) -> List[int]:
    values = []
    with open(path, "r", encoding="utf-8") as f:
        first = True
        for line in f:
            line = line.strip()
            if not line:
                continue
            if first and any(h in line.lower() for h in ["rank", "vertex", "point_order", "t_value"]):
                first = False
                continue
            first = False
            fields = re.split(r"[\t, ]+", line)
            if len(fields) >= 3 and fields[2].isdigit():
                values.append(int(fields[2]))
                continue
            matches = re.findall(r"\d+", line)
            if matches:
                values.append(int(matches[-1]))
    return normalize_vertex_list(values)


def try_load_plot_peak_file(base_dir: str, base_name: str) -> Optional[List[int]]:
    path = os.path.join(base_dir, f"{base_name}_plot_peaks.txt")
    if os.path.isfile(path):
        values = load_vertex_file(path)
        if values:
            print(f"Using plot peak file: {path}")
            return values
    return None


def try_load_manual_peak_file(base_dir: str, base_name: str) -> Optional[List[int]]:
    candidates = [
        f"{base_name}_annotated_peaks.txt",
        f"{base_name}_manual_peaks.txt",
        f"{base_name}_peak_vertices.txt",
        f"{base_name}_seed_vertices_manual.txt",
    ]
    for filename in candidates:
        path = os.path.join(base_dir, filename)
        if os.path.isfile(path):
            values = load_vertex_file(path)
            if values:
                print(f"Using manual peak file: {path}")
                return values
    return None


def row_matches_profile(row: dict, base_name: str) -> bool:
    text = " ".join(str(v) for v in row.values() if v is not None).lower()
    return base_name.lower() in text


def parse_vertex_from_row(row: dict) -> Optional[int]:
    lower_map = {str(k).lower(): v for k, v in row.items()}
    for key in ["vertex", "vertex_index", "peak_vertex", "peak_vertex_index", "v"]:
        if key in lower_map:
            match = re.search(r"\d+", str(lower_map[key]))
            if match:
                return int(match.group(0))
    return None


def try_load_profile_summary(base_dir: str, base_name: str) -> Optional[List[int]]:
    path = os.path.join(base_dir, "profile_summary.tsv")
    if not os.path.isfile(path):
        return None
    peaks = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        if reader.fieldnames:
            for row in reader:
                if row_matches_profile(row, base_name):
                    vertex = parse_vertex_from_row(row)
                    if vertex is not None:
                        peaks.append(vertex)
    peaks = normalize_vertex_list(peaks)
    if peaks:
        print(f"Using peaks from summary file: {path}")
        return peaks
    return None


def auto_detect_peaks(
    orders: np.ndarray, vertices: np.ndarray, t_values: np.ndarray, order: int, min_t: float
) -> List[int]:
    peak_idx, = argrelmax(t_values, order=order)
    peak_idx = peak_idx[t_values[peak_idx] >= min_t]
    return [int(vertices[idx]) for idx in peak_idx]


def main():
    args = parse_args()
    orders, vertices, t_values = load_profile(args.profile_txt)
    orders, vertices, t_values = dedup_profile(orders, vertices, t_values)
    vertex_lookup = build_vertex_lookup(orders, vertices, t_values)

    base_dir = os.path.dirname(os.path.abspath(args.profile_txt))
    base_name = os.path.splitext(os.path.basename(args.profile_txt))[0].replace("_profile", "")

    peak_vertices = try_load_plot_peak_file(base_dir, base_name)
    source = "plot"

    if peak_vertices is None:
        peak_vertices = try_load_manual_peak_file(base_dir, base_name)
        source = "manual"
    if peak_vertices is None:
        peak_vertices = try_load_profile_summary(base_dir, base_name)
        source = "summary"
    if peak_vertices is None:
        order = max(args.order, len(vertices) // 15)
        peak_vertices = auto_detect_peaks(orders, vertices, t_values, order, args.min_t)
        source = "auto"

    peak_vertices = [v for v in normalize_vertex_list(peak_vertices) if v in vertex_lookup]

    print(f"\n{'=' * 50}")
    print(f"Profile : {os.path.basename(args.profile_txt)}")
    print(f"Peak source: {source}")
    print(f"Detected {len(peak_vertices)} peak vertices")
    print(f"{'rank':<6} {'point_order':<14} {'vertex_index':<14} {'t_value':<10}")
    print("-" * 50)
    for rank, vertex in enumerate(peak_vertices, 1):
        point_order, t_value = vertex_lookup[vertex]
        print(f"{rank:<6} {point_order:<14} {vertex:<14} {t_value:<10.4f}")
    print("=" * 50)

    os.makedirs(args.output_dir, exist_ok=True)
    out_file = os.path.join(args.output_dir, f"{base_name}_peaks.txt")
    with open(out_file, "w", encoding="utf-8") as f:
        f.write("rank\tpoint_order\tvertex_index\tt_value\n")
        for rank, vertex in enumerate(peak_vertices, 1):
            point_order, t_value = vertex_lookup[vertex]
            f.write(f"{rank}\t{point_order}\t{vertex}\t{t_value:.4f}\n")
    print(f"\nSaved peak summary to: {out_file}")

    seed_file = os.path.join(args.output_dir, f"{base_name}_seed_vertices.txt")
    with open(seed_file, "w", encoding="utf-8") as f:
        for vertex in peak_vertices:
            f.write(f"{vertex}\n")
    print(f"Saved seed vertices to: {seed_file}")


if __name__ == "__main__":
    main()
