#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import copy
import csv
import heapq
import math
import sys
import zlib
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


FLOAT32_TYPES = {"NIFTI_TYPE_FLOAT32", "16"}
INT32_TYPES = {"NIFTI_TYPE_INT32", "8"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build non-overlapping subject-specific fixed-radius ROIs by letting "
            "all ROI peak seeds within one hemi compete on the same surface mesh."
        )
    )
    parser.add_argument("--surface", type=Path, required=True, help="Graymid surface .surf.gii")
    parser.add_argument("--peak-table-dir", type=Path, required=True, help="Directory with per-ROI peak TSVs")
    parser.add_argument("--search-roi-dir", type=Path, help="Directory with group search ROI files")
    parser.add_argument("--subj", type=str, required=True, help="Subject id, e.g. f5")
    parser.add_argument("--hemi", type=str, required=True, help="Hemisphere, e.g. left")
    parser.add_argument("--roi-ids", nargs="+", type=int, required=True, help="ROI ids to build")
    parser.add_argument("--radius-mm", type=float, required=True, help="Geodesic ROI radius in mm")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for single ROI outputs")
    parser.add_argument("--output-combined", type=Path, required=True, help="Combined ROI label metric")
    parser.add_argument(
        "--output-summary-tsv",
        type=Path,
        required=True,
        help="Per-ROI output summary TSV for the competitive assignment step",
    )
    parser.add_argument(
        "--restrict-to-search-union",
        action="store_true",
        help="Restrict the final ROI assignment to the union of all search ROI masks for this hemi",
    )
    return parser.parse_args()


def load_xml(path: Path) -> ET.ElementTree:
    return ET.parse(path)


def decode_data_array(data_array: ET.Element) -> np.ndarray:
    data_node = data_array.find("./Data")
    if data_node is None or data_node.text is None:
        raise ValueError("Missing <Data> payload in GIFTI file")

    raw = base64.b64decode(data_node.text.strip())
    encoding = data_array.get("Encoding", "")
    if encoding == "GZipBase64Binary":
        raw = zlib.decompress(raw)
    elif encoding != "Base64Binary":
        raise ValueError(f"Unsupported GIFTI encoding: {encoding}")

    dtype_name = data_array.get("DataType", "")
    if dtype_name in FLOAT32_TYPES:
        dtype = np.dtype("<f4")
    elif dtype_name in INT32_TYPES:
        dtype = np.dtype("<i4")
    else:
        raise ValueError(f"Unsupported GIFTI datatype: {dtype_name}")

    arr = np.frombuffer(raw, dtype=dtype).copy()
    dims = []
    dimensionality = int(data_array.get("Dimensionality", "1"))
    for idx in range(dimensionality):
        dims.append(int(data_array.get(f"Dim{idx}", "0")))
    if dims and all(x > 0 for x in dims):
        arr = arr.reshape(dims)
    return arr


def load_surface_geometry(path: Path) -> tuple[ET.ElementTree, np.ndarray, np.ndarray]:
    tree = load_xml(path)
    coords = None
    faces = None
    for data_array in tree.findall(".//DataArray"):
        intent = data_array.get("Intent", "")
        arr = decode_data_array(data_array)
        if intent in {"NIFTI_INTENT_POINTSET", "1008"}:
            coords = np.asarray(arr, dtype=np.float64)
        elif intent in {"NIFTI_INTENT_TRIANGLE", "1009"}:
            faces = np.asarray(arr, dtype=np.int64)
    if coords is None or faces is None:
        raise ValueError(f"Missing POINTSET or TRIANGLE arrays in surface file: {path}")
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError(f"Unexpected coordinate shape: {coords.shape}")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError(f"Unexpected triangle shape: {faces.shape}")
    return tree, coords, faces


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


def write_metric_like(template_tree: ET.ElementTree, data: np.ndarray, output_path: Path) -> None:
    out_tree = copy.deepcopy(template_tree)
    encode_metric_array(out_tree, data)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_tree.write(output_path, encoding="utf-8", xml_declaration=True)


def build_adjacency(coords: np.ndarray, faces: np.ndarray) -> list[dict[int, float]]:
    adjacency: list[dict[int, float]] = [dict() for _ in range(coords.shape[0])]

    def add_edge(a: int, b: int) -> None:
        if a == b:
            return
        length = float(np.linalg.norm(coords[a] - coords[b]))
        prev = adjacency[a].get(b)
        if prev is None or length < prev:
            adjacency[a][b] = length
            adjacency[b][a] = length

    for tri in faces:
        a, b, c = (int(tri[0]), int(tri[1]), int(tri[2]))
        add_edge(a, b)
        add_edge(b, c)
        add_edge(c, a)
    return adjacency


def load_peak_rows(peak_table_dir: Path, subj: str, hemi: str, roi_ids: list[int]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for roi_id in roi_ids:
        peak_tsv = peak_table_dir / f"{subj}_{hemi}_roi_{roi_id}_peak.tsv"
        if not peak_tsv.is_file():
            raise FileNotFoundError(f"Missing peak TSV: {peak_tsv}")
        with peak_tsv.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            row = next(reader, None)
        if row is None:
            raise ValueError(f"Peak TSV has no data row: {peak_tsv}")
        rows.append(
            {
                "roi_id": roi_id,
                "peak_vertex": int(row["peak_vertex"]),
                "peak_value": float(row["peak_value"]),
                "metric_file": row["metric_file"],
                "search_roi_file": row["search_roi_file"],
                "seed_metric_file": row["seed_metric_file"],
            }
        )
    return rows


def load_union_search_mask(
    search_roi_dir: Path | None,
    hemi: str,
    roi_ids: list[int],
    expected_length: int,
) -> np.ndarray | None:
    if search_roi_dir is None:
        return None

    union_mask = np.zeros(expected_length, dtype=bool)
    found_any = False
    for roi_id in roi_ids:
        roi_path = search_roi_dir / f"{hemi}_roi_{roi_id}.func.gii"
        if not roi_path.is_file():
            raise FileNotFoundError(f"Missing search ROI file: {roi_path}")
        roi_tree = load_xml(roi_path)
        roi_data = decode_metric_array(roi_tree)
        if roi_data.shape[0] != expected_length:
            raise ValueError(
                f"Search ROI length mismatch for {roi_path}: {roi_data.shape[0]} vs {expected_length}"
            )
        union_mask |= np.isfinite(roi_data) & (roi_data != 0)
        found_any = True

    if not found_any:
        raise ValueError("No search ROI files were loaded for union mask")
    return union_mask


def multi_source_competition(
    adjacency: list[dict[int, float]],
    seed_rows: list[dict[str, object]],
    radius_mm: float,
    restrict_mask: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    n_vertices = len(adjacency)
    best_dist = np.full(n_vertices, np.inf, dtype=np.float64)
    best_label = np.zeros(n_vertices, dtype=np.int32)
    best_priority = np.full(n_vertices, np.iinfo(np.int32).max, dtype=np.int32)

    heap: list[tuple[float, int, int, int]] = []
    ordered_rows = sorted(seed_rows, key=lambda row: int(row["roi_id"]))
    priority_map = {int(row["roi_id"]): idx for idx, row in enumerate(ordered_rows)}

    for row in ordered_rows:
        roi_id = int(row["roi_id"])
        seed_vertex = int(row["peak_vertex"])
        priority = priority_map[roi_id]
        best_dist[seed_vertex] = 0.0
        best_label[seed_vertex] = roi_id
        best_priority[seed_vertex] = priority
        heapq.heappush(heap, (0.0, priority, roi_id, seed_vertex))

    eps = 1e-9
    while heap:
        dist, priority, roi_id, vertex = heapq.heappop(heap)
        if dist > radius_mm + eps:
            continue
        current_label = int(best_label[vertex])
        current_priority = int(best_priority[vertex])
        current_dist = float(best_dist[vertex])
        if abs(dist - current_dist) > eps or roi_id != current_label or priority != current_priority:
            continue

        for nbr, edge_len in adjacency[vertex].items():
            newdist = dist + edge_len
            if newdist > radius_mm + eps:
                continue
            nbr_dist = float(best_dist[nbr])
            nbr_priority = int(best_priority[nbr])
            should_replace = False
            if newdist < nbr_dist - eps:
                should_replace = True
            elif math.isfinite(nbr_dist) and abs(newdist - nbr_dist) <= eps and priority < nbr_priority:
                should_replace = True
            elif not math.isfinite(nbr_dist):
                should_replace = True

            if should_replace:
                best_dist[nbr] = newdist
                best_label[nbr] = roi_id
                best_priority[nbr] = priority
                heapq.heappush(heap, (newdist, priority, roi_id, nbr))

    if restrict_mask is not None:
        if restrict_mask.shape[0] != n_vertices:
            raise ValueError("restrict_mask length mismatch")
        outside = ~restrict_mask
        best_label[outside] = 0
        best_dist[outside] = np.inf

    return best_label, best_dist


def main() -> int:
    args = parse_args()

    _, coords, faces = load_surface_geometry(args.surface)
    adjacency = build_adjacency(coords, faces)

    peak_rows = load_peak_rows(args.peak_table_dir, args.subj, args.hemi, args.roi_ids)
    template_metric_path = Path(str(peak_rows[0]["search_roi_file"]))
    template_tree = load_xml(template_metric_path)
    template_data = decode_metric_array(template_tree)

    if template_data.shape[0] != coords.shape[0]:
        raise ValueError(
            f"Surface/metric length mismatch: {coords.shape[0]} vertices vs {template_data.shape[0]} metric values"
        )

    restrict_mask = None
    if args.restrict_to_search_union:
        restrict_mask = load_union_search_mask(
            args.search_roi_dir,
            args.hemi,
            args.roi_ids,
            template_data.shape[0],
        )

    label_map, dist_map = multi_source_competition(adjacency, peak_rows, args.radius_mm, restrict_mask)

    combined = label_map.astype(np.float32)
    write_metric_like(template_tree, combined, args.output_combined)

    args.output_summary_tsv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_summary_tsv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "subj",
                "hemi",
                "roi_id",
                "peak_vertex",
                "peak_value",
                "vertex_count",
                "radius_mm",
                "output_roi_file",
            ],
            delimiter="\t",
        )
        writer.writeheader()

        for row in peak_rows:
            roi_id = int(row["roi_id"])
            roi_mask = label_map == roi_id
            out_metric = np.zeros_like(combined, dtype=np.float32)
            out_metric[roi_mask] = float(roi_id)
            output_roi = args.output_dir / f"{args.hemi}_roi_{roi_id}.func.gii"
            write_metric_like(template_tree, out_metric, output_roi)
            writer.writerow(
                {
                    "subj": args.subj,
                    "hemi": args.hemi,
                    "roi_id": roi_id,
                    "peak_vertex": int(row["peak_vertex"]),
                    "peak_value": f"{float(row['peak_value']):.6f}",
                    "vertex_count": int(np.count_nonzero(roi_mask)),
                    "radius_mm": f"{args.radius_mm:g}",
                    "output_roi_file": str(output_roi),
                }
            )

    assigned_vertex_count = int(np.count_nonzero(label_map != 0))
    max_dist = float(np.max(dist_map[np.isfinite(dist_map)])) if np.any(np.isfinite(dist_map)) else 0.0
    print(f"Built competitive non-overlap ROIs for {args.subj} {args.hemi}")
    print(f"Assigned vertices : {assigned_vertex_count}")
    print(f"Max geodesic dist : {max_dist:.6f} mm")
    print(f"Combined metric   : {args.output_combined}")
    print(f"Summary TSV       : {args.output_summary_tsv}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # pragma: no cover
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
