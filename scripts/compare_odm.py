"""Compare a Nadir project with an OpenDroneMap project of the same photos (black-box: outputs only).

    uv run python scripts/compare_odm.py NADIR_PROJECT ODM_PROJECT [--json out.json]

Reads Nadir's report.json and ODM's opensfm/stats/stats.json, benchmark.txt, odm_orthophoto and
odm_dem rasters. Both products are georeferenced from the same photo GPS, so their DSMs and
orthomosaics should agree up to GPS-level offsets: the script measures that too."""

import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np
import rasterio
from rasterio.warp import Resampling, reproject


def coverage(path: Path) -> dict:
    with rasterio.open(path) as src:
        if src.count >= 4:
            valid = src.read(4, out_shape=(src.height // 8, src.width // 8)) > 0
        else:
            a = src.read(1, out_shape=(src.height // 8, src.width // 8))
            valid = (a != src.nodata) & np.isfinite(a) if src.nodata is not None else np.isfinite(a)
        cell = abs(src.transform.a * src.transform.e) * 64
        return {"resolution_m": round(abs(src.transform.a), 4), "width": src.width, "height": src.height,
                "area_m2": round(float(valid.sum() * cell), 1), "crs": str(src.crs)}


def odm_times(project: Path) -> dict:
    """Seconds per ODM stage from benchmark.txt ('<stage> - <seconds>s' lines) or the log."""
    out = {}
    bench = project / "benchmark.txt"
    if bench.exists():
        for line in bench.read_text().splitlines():
            m = re.match(r"\s*(.+?)\s*-\s*([\d.]+)s?\s*$", line)
            if m:
                out[m.group(1)] = float(m.group(2))
    return out


def on_common_grid(a_path: Path, b_path: Path, res: float, band: int = 1):
    """Resample both rasters to a common grid (a's CRS, res meters) over a's bounds."""
    with rasterio.open(a_path) as a, rasterio.open(b_path) as b:
        left, bottom, right, top = a.bounds
        w, h = int((right - left) / res), int((top - bottom) / res)
        transform = rasterio.transform.from_origin(left, top, res, res)
        out = []
        for src in (a, b):
            dst = np.full((h, w), np.nan, np.float32)
            reproject(rasterio.band(src, band), dst, src_transform=src.transform, src_crs=src.crs,
                      src_nodata=src.nodata, dst_transform=transform, dst_crs=a.crs, dst_nodata=np.nan,
                      resampling=Resampling.bilinear)
            out.append(dst)
        return out


def compare(nadir: Path, odm: Path) -> dict:
    rep = json.loads((nadir / "report.json").read_text())
    stats = json.loads((odm / "opensfm" / "stats" / "stats.json").read_text())
    rs = stats["reconstruction_statistics"]
    res = {"nadir": {"registered": rep["summary"]["registered"], "photos": rep["summary"]["photos"],
                     "reproj_mean_px": rep["accuracy"]["reproj_mean_px"], "sparse_points": rep["accuracy"]["points_sparse"],
                     "dense_points": rep["accuracy"]["points_dense"], "gps_rmse_m": rep["accuracy"]["gps_rmse_m"],
                     "time_s": rep["summary"]["processing_s"],
                     "stage_s": {k: v["elapsed_s"] for k, v in rep["stages"].items()}},
           "odm": {"registered": rs["reconstructed_shots_count"], "photos": rs["initial_shots_count"],
                   "reproj_mean_px": rs["reprojection_error_pixels"], "sparse_points": rs["reconstructed_points_count"],
                   "gps_errors": stats.get("gps_errors", {}).get("average_error"),
                   "stage_s": odm_times(odm)}}
    pairs = {"ortho": ("ortho.tif", "odm_orthophoto/odm_orthophoto.tif"), "dsm": ("dsm.tif", "odm_dem/dsm.tif"),
             "dtm": ("dtm.tif", "odm_dem/dtm.tif")}
    for name, (n, o) in pairs.items():
        if (nadir / n).exists():
            res["nadir"][name] = coverage(nadir / n)
        if (odm / o).exists():
            res["odm"][name] = coverage(odm / o)
    if (nadir / "dsm.tif").exists() and (odm / "odm_dem" / "dsm.tif").exists():
        a, b = on_common_grid(nadir / "dsm.tif", odm / "odm_dem" / "dsm.tif", 0.25)
        both = np.isfinite(a) & np.isfinite(b) & (a > -9000) & (b > -9000)
        d = (a - b)[both]
        off = float(np.median(d))
        res["dsm_agreement"] = {"common_area_m2": round(float(both.sum()) * 0.0625, 1), "median_offset_m": round(off, 3),
                                "median_abs_diff_after_offset_m": round(float(np.median(np.abs(d - off))), 3),
                                "p90_abs_diff_after_offset_m": round(float(np.percentile(np.abs(d - off), 90)), 3)}
    if (nadir / "ortho.tif").exists() and (odm / "odm_orthophoto" / "odm_orthophoto.tif").exists():
        g = [on_common_grid(nadir / "ortho.tif", odm / "odm_orthophoto" / "odm_orthophoto.tif", 0.1, band=k)
             for k in (1, 2, 3)]
        ga = np.nan_to_num(np.mean([x[0] for x in g], axis=0)).astype(np.float32)
        gb = np.nan_to_num(np.mean([x[1] for x in g], axis=0)).astype(np.float32)
        both = (ga > 0) & (gb > 0)
        rows, cols = np.nonzero(both)
        r0, r1, c0, c1 = rows.min(), rows.max(), cols.min(), cols.max()
        ca, cb = ga[r0:r1, c0:c1] * both[r0:r1, c0:c1], gb[r0:r1, c0:c1] * both[r0:r1, c0:c1]
        (dx, dy), resp = cv2.phaseCorrelate(ca, cb)
        res["ortho_agreement"] = {"shift_m": [round(dx * 0.1, 3), round(dy * 0.1, 3)],
                                  "shift_total_m": round(float(np.hypot(dx, dy) * 0.1), 3),
                                  "phase_correlation_peak": round(float(resp), 3)}
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("nadir", type=Path)
    ap.add_argument("odm", type=Path)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    out = compare(args.nadir, args.odm)
    text = json.dumps(out, indent=1)
    print(text)
    if args.json:
        args.json.write_text(text)
