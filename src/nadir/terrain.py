"""Stage — terrain: what the bare ground means for water. From dtm.tif:

- slope.tif (percent): Horn 1981, "Hill shading and the reflectance map" (3x3 weighted gradients,
  the usual GIS slope).
- contours.geojson: iso-lines every `interval` meters (marching squares, contourpy), WGS84 per
  RFC 7946 so any GIS opens them.
- flow_accumulation.tif (m2 of area draining through each cell) and ponding.tif (depth of water a
  depression holds), on a coarser hydrology grid: depressions filled with Priority-Flood + epsilon
  (Barnes, Lehman & Mulla 2014), then D8 steepest descent (O'Callaghan & Mark 1984) and
  accumulation in elevation order. Edges of the flown area drain out."""

import heapq
import json
import time
from pathlib import Path

import contourpy
import cv2
import numpy as np
from numba import njit
from pyproj import Transformer

from . import dem
from .project import EXIT_DATA, NadirError, check, write_stage

D8 = np.array([[-1, -1], [-1, 0], [-1, 1], [0, -1], [0, 1], [1, -1], [1, 0], [1, 1]])


def slope_percent(z: np.ndarray, res: float) -> np.ndarray:
    """Horn's slope (percent) of a north-up raster; NaN stays NaN."""
    p = np.pad(z, 1, mode="edge")
    a, b, c = p[:-2, :-2], p[:-2, 1:-1], p[:-2, 2:]
    d, f = p[1:-1, :-2], p[1:-1, 2:]
    g, h, i = p[2:, :-2], p[2:, 1:-1], p[2:, 2:]
    dzdx = ((c + 2 * f + i) - (a + 2 * d + g)) / (8 * res)
    dzdy = ((g + 2 * h + i) - (a + 2 * b + c)) / (8 * res)
    return 100 * np.hypot(dzdx, dzdy)


def contours(z: np.ndarray, x0: float, y1: float, res: float, interval: float) -> list[tuple[float, np.ndarray]]:
    """[(level, (N,2) xy in the raster CRS)] for every level that crosses the surface."""
    valid = np.isfinite(z)
    lo, hi = np.nanmin(z), np.nanmax(z)
    xs = x0 + (np.arange(z.shape[1]) + 0.5) * res
    ys = y1 - (np.arange(z.shape[0]) + 0.5) * res
    gen = contourpy.contour_generator(x=xs, y=ys, z=np.ma.masked_array(z, ~valid), line_type="Separate")
    out = []
    for level in np.arange(np.ceil(lo / interval) * interval, hi, interval):
        out += [(round(float(level), 6), line) for line in gen.lines(level) if len(line) >= 2]
    return out


@njit(cache=True)
def _priority_flood(z, eps):
    """Fill depressions so every cell drains to an edge (Barnes et al. 2014, priority-flood + epsilon).
    NaN cells are outside the data and act as outlets."""
    h, w = z.shape
    filled = z.copy()
    seen = np.zeros((h, w), np.bool_)
    heap = [(0.0, 0)]
    heap.pop()
    for r in range(h):
        for c in range(w):
            if np.isnan(z[r, c]):
                seen[r, c] = True
                continue
            edge = r == 0 or c == 0 or r == h - 1 or c == w - 1
            if not edge:
                for k in range(8):
                    rr, cc = r + D8[k, 0], c + D8[k, 1]
                    if np.isnan(z[rr, cc]):
                        edge = True
                        break
            if edge:
                seen[r, c] = True
                heapq.heappush(heap, (z[r, c], r * w + c))
    while len(heap):
        zc, idx = heapq.heappop(heap)
        r, c = idx // w, idx % w
        for k in range(8):
            rr, cc = r + D8[k, 0], c + D8[k, 1]
            if rr < 0 or cc < 0 or rr >= h or cc >= w or seen[rr, cc]:
                continue
            seen[rr, cc] = True
            filled[rr, cc] = max(z[rr, cc], zc + eps)
            heapq.heappush(heap, (filled[rr, cc], rr * w + cc))
    return filled


@njit(cache=True)
def _accumulate(filled, cell_area):
    """D8 steepest descent on the filled surface, then contributing area accumulated from the
    highest cell down (each cell adds its area plus everything upstream to its receiver)."""
    h, w = filled.shape
    receiver = np.full(h * w, -1, np.int64)
    for r in range(h):
        for c in range(w):
            if np.isnan(filled[r, c]):
                continue
            best, target = 0.0, -1
            for k in range(8):
                rr, cc = r + D8[k, 0], c + D8[k, 1]
                if rr < 0 or cc < 0 or rr >= h or cc >= w or np.isnan(filled[rr, cc]):
                    continue
                drop = (filled[r, c] - filled[rr, cc]) / np.sqrt(D8[k, 0] ** 2 + D8[k, 1] ** 2)
                if drop > best:
                    best, target = drop, rr * w + cc
            receiver[r * w + c] = target
    acc = np.where(np.isnan(filled.ravel()), 0.0, cell_area)
    order = np.argsort(-np.where(np.isnan(filled.ravel()), -np.inf, filled.ravel()))
    for idx in order:
        t = receiver[idx]
        if t >= 0:
            acc[t] += acc[idx]
    return acc.reshape(h, w)


def hydrology(z: np.ndarray, res: float, min_depth: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """(flow accumulation m2, ponding depth m) for a DTM with NaN outside the data. Depressions
    shallower than min_depth are height noise or the epsilon gradient on flats, not water."""
    filled = _priority_flood(z.astype(np.float64), 1e-5)
    ponding = np.where(np.isfinite(z), filled - z, np.nan)
    ponding[ponding < min_depth] = 0.0
    return _accumulate(filled, res * res), ponding


def _resample(z: np.ndarray, factor: float) -> np.ndarray:
    """Area-average a raster with NaN holes by `factor` (> 1 = coarser), keeping holes as NaN."""
    valid = np.isfinite(z).astype(np.float32)
    shape = (max(1, round(z.shape[1] / factor)), max(1, round(z.shape[0] / factor)))
    s = cv2.resize(np.where(valid > 0, z, 0).astype(np.float32), shape, interpolation=cv2.INTER_AREA)
    n = cv2.resize(valid, shape, interpolation=cv2.INTER_AREA)
    return np.where(n > 0.5, s / np.maximum(n, 1e-6), np.nan)


def run(project: Path, interval: float | None = None, slope_res: float = 2.0, hydro_res: float = 0.5,
        drainage_area_m2: float = 500.0, min_ponding_m: float = 0.05) -> dict:
    """slope.tif, contours.geojson, flow_accumulation.tif and ponding.tif from dtm.tif. Slope runs on
    a 2 m grid: with ~5 cm of height noise per cell, Horn's stencil on 0.5 m cells reads ~6 % of
    slope that is not there; 2 m cells average hundreds of points (field-scale slope for irrigation)."""
    started = time.time()
    project = Path(project)
    if not (project / "dtm.tif").exists():
        raise NadirError("no_dtm", "dtm.tif is missing", "run the dem stage first", exit_code=EXIT_DATA)
    a, x0, y1, res, epsg, nodata = dem.read_geotiff(project / "dtm.tif")
    z = np.where(a[0] == nodata, np.nan, a[0]).astype(np.float64)
    zs = _resample(z, max(1.0, slope_res / res))
    sres = res * z.shape[1] / zs.shape[1]
    slope = slope_percent(zs, sres)
    dem.write_geotiff(project / "slope.tif", np.where(np.isfinite(slope), slope, dem.NODATA).astype(np.float32),
                      x0, y1, sres, epsg, dem.NODATA)
    relief = float(np.nanmax(z) - np.nanmin(z))
    step = float(interval or next(v for v in (0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0) if relief / v <= 60))
    smooth = _resample(z, max(1.0, 0.25 / res))  # contours on a 25 cm grid: smoother lines, smaller files
    lines = contours(smooth, x0, y1, res * z.shape[1] / smooth.shape[1], step)
    to_wgs = Transformer.from_crs(epsg, 4326, always_xy=True)
    features = []
    for level, xy in lines:
        lon, lat = to_wgs.transform(xy[:, 0], xy[:, 1])
        features.append({"type": "Feature", "properties": {"elevation_m": level},
                         "geometry": {"type": "LineString",
                                      "coordinates": np.round(np.column_stack([lon, lat]), 8).tolist()}})
    (project / "contours.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    f = max(1.0, hydro_res / res)
    zh = _resample(z, f)
    hres = res * z.shape[1] / zh.shape[1]
    acc, pond = hydrology(zh, hres, min_ponding_m)
    for name, arr in (("flow_accumulation", acc), ("ponding", pond)):
        dem.write_geotiff(project / f"{name}.tif", np.where(np.isfinite(zh), arr, dem.NODATA).astype(np.float32),
                          x0, y1, hres, epsg, dem.NODATA)
    rough = None
    if (project / "dsm.tif").exists():  # canopy is rough at 1 m, bare ground is not
        d, _, _, dres, _, dnd = dem.read_geotiff(project / "dsm.tif")
        dz = dem.push_pull(np.where(d[0] == dnd, np.nan, d[0])).astype(np.float64)
        k = int(round(1.0 / dres)) | 1
        mean = cv2.blur(dz, (k, k))
        rough = np.sqrt(np.maximum(cv2.blur(dz * dz, (k, k)) - mean * mean, 0))

    def observed(shape):  # measured ground (dem's ground.tif) that is not rough canopy
        ok = np.ones(shape, bool)
        if (project / "ground.tif").exists():
            g = dem.read_geotiff(project / "ground.tif")[0][0]
            ok &= cv2.resize(g, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        if rough is not None:
            ok &= cv2.resize(rough.astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_AREA) < 0.2
        return ok

    # statistics only on open, observed ground: under canopy or water the DTM is interpolated
    s = slope[np.isfinite(slope) & observed(slope.shape)]
    wet = (np.nan_to_num(pond) > 0) & observed(pond.shape)
    metrics = {"slope_median_pct": round(float(np.median(s)), 2), "slope_mean_pct": round(float(s.mean()), 2),
               "slope_p90_pct": round(float(np.percentile(s, 90)), 2),
               "slope_resolution_m": round(sres, 3),
               "relief_m": round(relief, 2), "contour_interval_m": step, "contour_lines": len(features),
               "hydro_resolution_m": round(hres, 3), "ponding_area_m2": round(float(wet.sum()) * hres * hres, 1),
               "ponding_volume_m3": round(float(np.nansum(np.where(wet, pond, 0))) * hres * hres, 2),
               "ponding_max_depth_m": round(float(np.max(pond[wet])), 3) if wet.any() else 0.0,
               "stats_over": "open observed ground (ground.tif, DSM roughness < 0.2 m)",
               "stats_area_m2": round(float(observed(slope.shape).sum()) * sres * sres, 1),
               "drainage_cells": int((acc >= drainage_area_m2).sum())}
    checks = [check("contours", len(features), 1, len(features) > 0, "terrain is flatter than the contour interval")]
    return write_stage(project, "terrain", started, metrics, checks)
