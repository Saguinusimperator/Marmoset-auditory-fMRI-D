#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import copy
import sys
import zlib
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Pick the highest subject-specific peak vertex inside a group ROI "
            "search mask and write a single-vertex seed metric."
        )
    )
    parser.add_argument("--metric", type=Path, required=True, help="Subject-specific metric .func.gii")
    parser.add_argument("--search-roi", type=Path, required=True, help="Group ROI search mask .func.gii")
    parser.add_argument(
        "--output-seed-metric",
        type=Path,
        required=True,
        help="Output .func.gii with exactly one nonzero seed vertex",
    )
    parser.add_argument(
        "--output-peak-tsv",
        type=Path,
        required=True,
        help="Output TSV summary for the selected peak vertex",
    )
    return parser.parse_args()


def load_gifti_tree(path: Path) -> ET.ElementTree:
    return ET.parse(path)


def decode_metric_array(tree: ET.ElementTree) -> np.ndarray:
    data_node = tree.find(".//Data")
    if data_node is None or data_node.text is None:
        raise ValueError("Missing <Data> payload in GIFTI file")
    raw = base64.b64decode(data_node.text.strip())
    return np.frombuffer(zlib.decompress(raw), dtype="<f4").copy()


def encode_metric_array(tree: ET.ElementTree, data: np.ndarray) -> None:
    data_array = tree.find(".//DataArray")
    data_node = tree.find(".//Data")
    if data_array is None or data_node is None:
        raise ValueError("Missing <DataArray> or <Data> node in GIFTI file")

    out = np.asarray(data, dtype="<f4")
    data_array.set("DataType", "NIFTI_TYPE_FLOAT32")
    data_array.set("Intent", "NIFTI_INTENT_NORMAL")
    data_array.set("Encoding", "GZipBase64Binary")
    data_array.set("Endian", "LittleEndian")
    data_array.set("Dimensionality", "1")
    data_array.set("Dim0", str(out.shape[0]))
    data_node.text = base64.b64encode(zlib.compress(out.tobytes())).decode("ascii")


def write_gifti_like(template_tree: ET.ElementTree, data: np.ndarray, output_path: Path) -> None:
    out_tree = copy.deepcopy(template_tree)
    encode_metric_array(out_tree, data)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_tree.write(output_path, encoding="utf-8", xml_declaration=True)


def main() -> int:
    args = parse_args()

    if not args.metric.is_file():
        raise FileNotFoundError(f"Missing metric file: {args.metric}")
    if not args.search_roi.is_file():
        raise FileNotFoundError(f"Missing search ROI file: {args.search_roi}")

    metric_tree = load_gifti_tree(args.metric)
    roi_tree = load_gifti_tree(args.search_roi)

    metric_data = decode_metric_array(metric_tree)
    roi_data = decode_metric_array(roi_tree)

    if metric_data.shape != roi_data.shape:
        raise ValueError(
            f"Metric/search ROI length mismatch: {metric_data.shape[0]} vs {roi_data.shape[0]}"
        )

    roi_mask = np.isfinite(roi_data) & (roi_data != 0) & np.isfinite(metric_data)
    if not np.any(roi_mask):
        raise ValueError(f"Search ROI is empty: {args.search_roi}")

    candidate_values = metric_data[roi_mask]
    if candidate_values.size == 0:
        raise ValueError(f"No candidate vertex inside ROI: {args.search_roi}")

    roi_indices = np.flatnonzero(roi_mask)
    best_local_idx = int(np.nanargmax(candidate_values))
    peak_vertex = int(roi_indices[best_local_idx])
    peak_value = float(metric_data[peak_vertex])
    search_vertex_count = int(roi_indices.size)

    out_seed = np.zeros(metric_data.shape, dtype=np.float32)
    out_seed[peak_vertex] = 1.0
    write_gifti_like(metric_tree, out_seed, args.output_seed_metric)

    args.output_peak_tsv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_peak_tsv.open("w", encoding="utf-8", newline="") as f:
        f.write(
            "metric_file\tsearch_roi_file\tseed_metric_file\tseed_value\tpeak_vertex\tpeak_value\tsearch_vertex_count\n"
        )
        f.write(
            f"{args.metric}\t{args.search_roi}\t{args.output_seed_metric}\t1\t{peak_vertex}\t{peak_value:.6f}\t{search_vertex_count}\n"
        )

    print(f"Selected peak vertex: {peak_vertex}")
    print(f"Selected peak value : {peak_value:.6f}")
    print(f"Search vertex count : {search_vertex_count}")
    print(f"Seed metric written : {args.output_seed_metric}")
    print(f"Peak TSV written    : {args.output_peak_tsv}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # pragma: no cover
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
