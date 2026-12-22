"""Stage 7 — dem: dense cloud -> DSM (top surface) and DTM (bare ground) GeoTIFFs.

DSM: median height of the points falling in each cell; holes inside the flown area are filled by
push-pull pyramid interpolation (Gortler et al. 1996). DTM: the Simple Morphological Filter
(SMRF; Pingel, Clarke & McBride 2013) separates ground from objects with progressively larger
morphological openings of a low surface, then the ground points are rasterized like the DSM.
Heights keep the vertical datum of the photos' GPS (usually mean sea level)."""

import os
import time
from pathlib import Path

import cv2
import numpy as np
import rasterio
from numba import njit, prange
from rasterio.enums import Resampling
from rasterio.transform import Affine
from scipy import ndimage

from . import ply
from .project import EXIT_DATA, NadirError, check, log, read_json, write_stage

NODATA = -9999.0


@njit(parallel=True, cache=True)
def _cell_quantile(cell, z, n_cells, q, out):
    """Per-cell quantile by counting sort into cells, then sorting each (small) cell in parallel."""
    counts = np.zeros(n_cells + 1, np.int64)
    for c in cell:
        counts[c + 1] += 1
    starts = np.cumsum(counts)
    fill = starts[:-1].copy()
    buf = np.empty(len(z), z.dtype)
    for k in range(len(z)):
        buf[fill[cell[k]]] = z[k]
        fill[cell[k]] += 1
    for c in prange(n_cells):
        a, b = starts[c], starts[c + 1]
        if b > a:
            seg = np.sort(buf[a:b])
            out[c] = seg[min(int((b - a) * q), b - a - 1)]


def cell_stat(xy: np.ndarray, z: np.ndarray, x0: float, y1: float, res: float, shape, q: float = 0.5) -> np.ndarray:
    """Per-cell quantile q of z (NaN where empty). Grid is north-up: (x0, y1) = top-left corner."""
    h, w = shape
    j = np.floor((xy[:, 0] - x0) / res).astype(np.int64)
    i = np.floor((y1 - xy[:, 1]) / res).astype(np.int64)
    ok = (i >= 0) & (j >= 0) & (i < h) & (j < w)
    out = np.full(h * w, np.nan, np.float32)
    _cell_quantile(i[ok] * w + j[ok], np.ascontiguousarray(z[ok], np.float32), h * w, float(q), out)
    return out.reshape(h, w)


def _down(a: np.ndarray) -> np.ndarray:
    a = np.pad(a, ((0, a.shape[0] % 2), (0, a.shape[1] % 2)))
    return a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2]


_CROSS = np.array([[0, 0.25, 0], [0.25, 0, 0.25], [0, 0.25, 0]])


def push_pull(z: np.ndarray, relax: int = 30) -> np.ndarray:
    """Fill NaNs by harmonic (Laplace) interpolation of the valid cells, solved coarse to fine:
    pull = averaged pyramid (Gortler et al. 1996), push = upsample the coarser estimate into each
    level's holes, then a few Jacobi sweeps of the Laplace equation there. A harmonic fill
    reproduces planes exactly, so slopes under removed buildings or ponds stay right."""
    valid = np.isfinite(z)
    if valid.all() or not valid.any():
        return z.copy()
    vs, ws = [np.where(valid, z, 0).astype(np.float64)], [valid.astype(np.float64)]
    while (ws[-1] == 0).any() and min(ws[-1].shape) > 1:
        vs.append(_down(vs[-1]))
        ws.append(_down(ws[-1]))
    est = vs[-1] / np.maximum(ws[-1], 1e-12)
    for v, w in zip(reversed(vs[:-1]), reversed(ws[:-1])):
        known = w > 0
        fixed = v / np.maximum(w, 1e-12)
        est = np.where(known, fixed, cv2.resize(est, (v.shape[1], v.shape[0]), interpolation=cv2.INTER_LINEAR))
        if not known.all():
            for _ in range(relax):
                est = np.where(known, fixed, cv2.filter2D(est, -1, _CROSS, borderType=cv2.BORDER_REPLICATE))
    return est.astype(np.float32)


def median(z: np.ndarray, size: int, rows: int = 256) -> np.ndarray:
    """ndimage.median_filter(z, size) computed in row strips on threads (scipy releases the GIL);
    each strip reads a halo of size // 2 rows, so the result is identical."""
    from concurrent.futures import ThreadPoolExecutor
    if z.shape[0] <= 2 * rows:
        return ndimage.median_filter(z, size=size)
    p = size // 2

    def strip(r0):
        lo, hi = max(0, r0 - p), min(len(z), r0 + rows + p)
        return ndimage.median_filter(z[lo:hi], size=size)[r0 - lo:r0 - lo + min(rows, len(z) - r0)]

    with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        return np.vstack(list(pool.map(strip, range(0, len(z), rows))))


def median_smooth(z: np.ndarray, res: float, meters: float) -> np.ndarray:
    """Median over a `meters`-wide window of a gap-free raster. Windows wider than 9 cells run on a
    coarser copy and are interpolated back: median cost grows with the window's area."""
    k = int(round(meters / res)) | 1
    if k <= 1:
        return z
    if k <= 9:
        return median(z, k)
    f = k / 9
    small = cv2.resize(z.astype(np.float32), (max(1, round(z.shape[1] / f)), max(1, round(z.shape[0] / f))),
                       interpolation=cv2.INTER_AREA)
    return cv2.resize(median(small, 9), (z.shape[1], z.shape[0]), interpolation=cv2.INTER_LINEAR)


def footprint(occupied: np.ndarray, res: float, gap_m: float = 3.0) -> np.ndarray:
    """Flown area: occupied cells, small gaps closed, interior holes (ponds, roofs) included."""
    r = max(1, int(round(gap_m / res)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    closed = cv2.morphologyEx(occupied.astype(np.uint8), cv2.MORPH_CLOSE, k) > 0
    return ndimage.binary_fill_holes(closed)


def drop_pits(z: np.ndarray, depth: float, size: int = 5, rounds: int = 2) -> np.ndarray:
    """NaN where a cell sits more than `depth` below the median of its size x size neighborhood:
    low outliers (water, mismatches) that would become pits. Extended local minimum filter in
    spirit (Chen et al. 2012)."""
    z = z.copy()
    for _ in range(rounds):
        med = cv2.medianBlur(push_pull(z).astype(np.float32), size) if size <= 5 else \
            median(push_pull(z).astype(np.float32), size)
        z[z < med - depth] = np.nan
    return z


def drop_water(z: np.ndarray, res: float, window_m: float = 25.0, depth: float = 3.0) -> np.ndarray:
    """Water returns no real surface: matching on reflections puts points far below the shore.
    Cells more than `depth` below the median of a `window_m` neighborhood go to NaN (then the gap is
    filled flat from the shore). Field ditches are shallower than 3 m and survive."""
    k = int(round(window_m / res)) | 1
    f = max(1.0, k / 15)
    small = cv2.resize(push_pull(z).astype(np.float32), (max(1, round(z.shape[1] / f)), max(1, round(z.shape[0] / f))),
                       interpolation=cv2.INTER_AREA)
    med = cv2.resize(median(small, min(k, 15)), (z.shape[1], z.shape[0]), interpolation=cv2.INTER_LINEAR)
    out = z.copy()
    out[z < med - depth] = np.nan
    return out


def smrf(xyz: np.ndarray, cell: float = 1.0, slope: float = 0.15, window: float = 18.0,
         threshold: float = 0.5, scalar: float = 1.25) -> np.ndarray:
    """Ground mask for points (Pingel et al. 2013; defaults as in the paper and PDAL). The low
    surface uses each cell's 10th height percentile instead of the minimum and drops pits:
    photogrammetric clouds have low outliers that a strict minimum would turn into holes."""
    x0, y1 = xyz[:, 0].min(), xyz[:, 1].max()
    shape = (int((y1 - xyz[:, 1].min()) / cell) + 1, int((xyz[:, 0].max() - x0) / cell) + 1)
    zmin = push_pull(drop_pits(cell_stat(xyz[:, :2], xyz[:, 2], x0, y1, cell, shape, q=0.1), threshold * 2))
    surface, objects = zmin.copy(), np.zeros(shape, bool)
    for k in range(1, int(np.ceil(window / cell)) + 1):  # progressive openings, radius k cells
        disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
        opened = cv2.morphologyEx(surface, cv2.MORPH_OPEN, disk)
        objects |= (surface - opened) > slope * k * cell
        surface = opened
    ground = push_pull(np.where(objects, np.nan, zmin))
    gy, gx = np.gradient(ground, cell)
    grade = np.hypot(gx, gy)
    # bilinear ground height and grade at every point
    cj, ci = (xyz[:, 0] - x0) / cell - 0.5, (y1 - xyz[:, 1]) / cell - 0.5
    coords = np.vstack([ci, cj])
    zg = ndimage.map_coordinates(ground, coords, order=1, mode="nearest")
    sg = ndimage.map_coordinates(grade, coords, order=1, mode="nearest")
    return np.abs(xyz[:, 2] - zg) <= threshold + scalar * sg


def write_geotiff(path: Path, bands: np.ndarray, x0: float, y1: float, res: float, epsg: int,
                  nodata=None, photometric=None) -> None:
    """North-up, tiled, deflate-compressed GeoTIFF with overviews (GDAL via rasterio)."""
    bands = bands[None] if bands.ndim == 2 else bands
    count, h, w = bands.shape
    profile = {"driver": "GTiff", "width": w, "height": h, "count": count, "dtype": bands.dtype.name,
               "crs": f"EPSG:{epsg}", "transform": Affine(res, 0, x0, 0, -res, y1), "nodata": nodata,
               "compress": "deflate", "tiled": True, "blockxsize": 256, "blockysize": 256, "BIGTIFF": "IF_SAFER"}
    if bands.dtype.kind == "f":
        profile["predictor"] = 3
    if photometric:
        profile["photometric"] = photometric
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(bands)
        levels = [f for f in (2, 4, 8, 16, 32, 64) if min(h, w) // f >= 256]
        if levels:
            dst.build_overviews(levels, Resampling.average)


def read_geotiff(path: Path):
    """(array (bands, h, w), x0, y1, res, epsg, nodata)."""
    with rasterio.open(path) as src:
        t = src.transform
        return src.read(), t.c, t.f, t.a, src.crs.to_epsg(), src.nodata


def surfaces(xyz: np.ndarray, x0: float, y1: float, shape, res: float, dtm_cell: float = 1.0, slope: float = 0.15,
             window: float = 18.0) -> dict:
    """DSM, DTM and their diagnostics for points xyz on the grid (x0, y1, shape, res)."""
    raw = cell_stat(xyz[:, :2], xyz[:, 2], x0, y1, res, shape)
    inside = footprint(np.isfinite(raw), res)
    ground = smrf(xyz, dtm_cell, slope, window)
    # bare ground is smooth: grid it at >= 0.5 m (no speckle from isolated ground hits under canopy),
    # then resample bilinearly onto the DSM grid
    gres = max(0.5, res)
    gshape = (int(np.ceil(shape[0] * res / gres)), int(np.ceil(shape[1] * res / gres)))
    graw = drop_water(drop_pits(cell_stat(xyz[ground, :2], xyz[ground, 2], x0, y1, gres, gshape), 1.0), gres)
    coarse = push_pull(graw)
    rows, cols = np.mgrid[0:shape[0], 0:shape[1]]
    fine = ndimage.map_coordinates(coarse, [(rows + 0.5) * res / gres - 0.5, (cols + 0.5) * res / gres - 0.5],
                                   order=1, mode="nearest")
    del rows, cols
    # nothing lies meters below the bare ground: such returns are reflections on water. (Measured
    # against a 25 m median of the surface instead, the ground seen through canopy gaps would go too.)
    surface = drop_pits(raw, 2.0)
    surface[surface < fine - 3.0] = np.nan
    dsm = np.where(inside, push_pull(surface), NODATA).astype(np.float32)
    dtm = np.where(inside, np.minimum(fine, dsm), NODATA).astype(np.float32)  # ground never above the surface
    # where the DTM rests on observed ground (1) versus interpolation under canopy, water or gaps (0)
    seen = cv2.dilate(np.isfinite(graw).astype(np.uint8), np.ones((3, 3), np.uint8))
    finite = np.isfinite(raw)
    # real gaps: footprint cells more than 0.5 m from any measured cell (lone empty cells inside dense
    # areas are just sampling, not missing data)
    far = ndimage.distance_transform_edt(~finite) * res > 0.5
    return {"dsm": dsm, "dtm": dtm, "inside": inside, "finite": finite, "far": far, "seen": seen, "gres": gres,
            "ground_points": int(ground.sum()), "points": len(xyz)}


def _xyz(path: Path) -> np.ndarray:
    v = ply.read_ply(path)
    return np.column_stack([v["x"], v["y"], v["z"]])


def _blockwise(project: Path, part: dict, res: float, **opts) -> tuple[dict, float, float]:
    """surfaces() block by block on one global grid: each block's cloud (its Voronoi cell plus a
    margin) is gridded on its own window, and each global cell takes the block owning it."""
    from . import blocks, geo, sfm
    names = [b["name"] for b in part["blocks"] if (project / "blocks" / b["name"] / "dense.ply").exists()]
    lo, hi = np.full(2, np.inf), np.full(2, -np.inf)
    for nm in names:  # global extent from the cells (memory-mapped: no full load)
        v = ply.read_ply(project / "blocks" / nm / "cell.ply", mmap=True)
        if len(v):
            lo = np.minimum(lo, [v["x"].min(), v["y"].min()])
            hi = np.maximum(hi, [v["x"].max(), v["y"].max()])
    x0, y1 = np.floor(lo[0] / res) * res, np.ceil(hi[1] / res) * res
    shape = (int(np.ceil((y1 - lo[1]) / res)), int(np.ceil((hi[0] - x0) / res)))
    origin, epsg, _ = sfm.frame_of(project)
    centers = geo.enu_to_crs(origin, np.array([[*b["center"], 0.0] for b in part["blocks"]]), epsg)[:, :2]
    index = {b["name"]: k for k, b in enumerate(part["blocks"])}
    out = {"dsm": np.full(shape, NODATA, np.float32), "dtm": np.full(shape, NODATA, np.float32),
           "inside": np.zeros(shape, bool), "finite": np.zeros(shape, bool), "far": np.zeros(shape, bool)}
    gres = max(0.5, res)
    gshape = (int(np.ceil(shape[0] * res / gres)), int(np.ceil(shape[1] * res / gres)))
    out["seen"], out["gres"], out["ground_points"], out["points"] = np.zeros(gshape, np.uint8), gres, 0, 0
    for nm in names:
        xyz = _xyz(project / "blocks" / nm / "dense.ply")
        if len(xyz) < 1000:
            continue
        r0 = max(0, int(np.floor((y1 - xyz[:, 1].max()) / res)))
        c0 = max(0, int(np.floor((xyz[:, 0].min() - x0) / res)))
        r1 = min(shape[0], int(np.ceil((y1 - xyz[:, 1].min()) / res)))
        c1 = min(shape[1], int(np.ceil((xyz[:, 0].max() - x0) / res)))
        bx0, by1 = x0 + c0 * res, y1 - r0 * res
        sub = surfaces(xyz, bx0, by1, (r1 - r0, c1 - c0), res, **opts)
        del xyz
        k = index[nm]
        for r in range(0, r1 - r0, 512):  # ownership row chunk by row chunk: a window is tens of Mpx
            rr = slice(r, min(r + 512, r1 - r0))
            yy, xx = np.mgrid[rr, 0:c1 - c0]
            cell = np.column_stack([(bx0 + (xx.ravel() + 0.5) * res), (by1 - (yy.ravel() + 0.5) * res)])
            mine = (blocks.owner(cell, centers) == k).reshape(yy.shape)
            g = (slice(r0 + rr.start, r0 + rr.stop), slice(c0, c1))
            for key in ("dsm", "dtm", "inside", "finite", "far"):
                out[key][g] = np.where(mine, sub[key][rr], out[key][g])
        # ground mask (coarse grid anchored at the window): nearest block cell for each owned global cell
        gy, gx = np.mgrid[0:gshape[0], 0:gshape[1]]
        X, Y = x0 + (gx + 0.5) * gres, y1 - (gy + 0.5) * gres
        bi, bj = np.floor((by1 - Y) / gres).astype(int), np.floor((X - bx0) / gres).astype(int)
        ok = (bi >= 0) & (bj >= 0) & (bi < sub["seen"].shape[0]) & (bj < sub["seen"].shape[1])
        ok[ok] = blocks.owner(np.column_stack([X[ok], Y[ok]]), centers) == k
        out["seen"][ok] = sub["seen"][bi[ok], bj[ok]]
        out["ground_points"] += sub["ground_points"]
        out["points"] += sub["points"]
        log.info("dem: block %s on window %dx%d", nm, c1 - c0, r1 - r0)
        del sub
    return out, x0, y1


def run(project: Path, resolution: float | None = None, dtm_cell: float = 1.0, slope: float = 0.15,
        window: float = 18.0) -> dict:
    """Stage 7: dsm.tif and dtm.tif on the same grid (resolution: meters, default = dense GSD).
    Flights processed in blocks (blocks.json) are gridded block by block."""
    from . import blocks
    from .sfm import frame_of
    started = time.time()
    project = Path(project)
    res = float(resolution or round(read_json(project / "dense.json")["metrics"]["gsd_m"], 2) or 0.1)
    opts = {"dtm_cell": dtm_cell, "slope": slope, "window": window}
    part = blocks.load(project)
    if part is None:
        xyz = _xyz(project / "dense.ply")
        if len(xyz) < 1000:
            raise NadirError("too_few_points", f"dense cloud has {len(xyz)} points", "rerun dense", exit_code=EXIT_DATA)
        x0, y1 = np.floor(xyz[:, 0].min() / res) * res, np.ceil(xyz[:, 1].max() / res) * res
        shape = (int(np.ceil((y1 - xyz[:, 1].min()) / res)), int(np.ceil((xyz[:, 0].max() - x0) / res)))
        out = surfaces(xyz, x0, y1, shape, res, **opts)
        del xyz
    else:
        out, x0, y1 = _blockwise(project, part, res, **opts)
    dsm, dtm, inside, seen, gres = out["dsm"], out["dtm"], out["inside"], out["seen"], out["gres"]
    epsg = frame_of(project)[1] or 3857  # ponytail: local frames get a placeholder CRS; dem in a local frame is rare
    write_geotiff(project / "dsm.tif", dsm, x0, y1, res, epsg, NODATA)
    write_geotiff(project / "dtm.tif", dtm, x0, y1, res, epsg, NODATA)
    write_geotiff(project / "ground.tif", seen.astype(np.uint8), x0, y1, gres, epsg, None)
    n_in = max(int(inside.sum()), 1)
    gaps = float((inside & out["far"]).sum() / n_in)
    filled = float((inside & ~out["finite"]).sum() / n_in)
    heights = dsm[inside] - dtm[inside]
    ground_fraction = out["ground_points"] / max(out["points"], 1)
    metrics = {"resolution_m": res, "width": dsm.shape[1], "height": dsm.shape[0], "epsg": epsg,
               "area_m2": round(float(inside.sum()) * res * res, 1), "filled_fraction": round(filled, 4),
               "gap_fraction": round(gaps, 4),
               "ground_fraction": round(float(ground_fraction), 4),
               "ground_observed_fraction": round(float(seen[cv2.resize(inside.astype(np.uint8), (seen.shape[1], seen.shape[0]),
                                                                       interpolation=cv2.INTER_NEAREST) > 0].mean()), 4),
               "dsm_range_m": [round(float(dsm[inside].min()), 2), round(float(dsm[inside].max()), 2)],
               "object_height_p99_m": round(float(np.percentile(heights, 99)), 2),
               "blocks": len(part["blocks"]) if part else 1}
    checks = [check("gap_fraction", metrics["gap_fraction"], 0.2, gaps < 0.2,
                    "large parts of the DSM had no points within 0.5 m (water, dense canopy, low texture or "
                    "overlap) and were interpolated"),
              check("ground_found", metrics["ground_fraction"], 0.05, ground_fraction > 0.05,
                    "almost no ground detected (dense canopy?): DTM is unreliable; try a larger window")]
    return write_stage(project, "dem", started, metrics, checks)
