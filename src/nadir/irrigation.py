"""Irrigation design on the bare-ground model (dtm.tif), inside a field polygon.

- leveling: design plane for land leveling. Least-squares plane (minimum earthwork, the plane
  method in USDA-SCS National Engineering Handbook §15 ch. 12) or imposed slopes; its elevation is
  shifted until cut = cut_fill_ratio x fill (cut soil loosens/compacts: ratios 1.1-1.5 are usual).
  Writes cutfill.tif (+ cut, - fill).
- furrows: furrow azimuth that gives the target grade on the field's fitted plane, and parallel
  furrow lines with the grade each one really has on the DTM."""

import json
import math
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.features import geometry_mask

from . import dem
from .analysis import _open, _sample, _to_project
from .project import EXIT_DATA, EXIT_USAGE, NadirError


def _field(project: Path, coords, crs, res: float):
    """DTM cells (x, y, z) on a res-meter grid inside the polygon, plus the ring and CRS."""
    xy, epsg = _to_project(project, coords, crs)
    if len(xy) < 3:
        raise NadirError("bad_geometry", "a field polygon needs 3+ vertices", "pass the field boundary",
                         exit_code=EXIT_USAGE)
    ring = np.vstack([xy, xy[:1]])
    with _open(project, "dtm") as src:
        lo, hi = xy.min(0), xy.max(0)
        w, h = max(1, int(math.ceil((hi[0] - lo[0]) / res))), max(1, int(math.ceil((hi[1] - lo[1]) / res)))
        t = rasterio.transform.from_origin(lo[0], hi[1], res, res)
        inside = geometry_mask([{"type": "Polygon", "coordinates": [ring.tolist()]}], out_shape=(h, w), transform=t,
                               invert=True)
        rows, cols = np.nonzero(inside)
        x, y = rasterio.transform.xy(t, rows, cols)
        x, y = np.asarray(x), np.asarray(y)
        z = _sample(src, np.column_stack([x, y]))
    ok = np.isfinite(z)
    if ok.sum() < 3:
        raise NadirError("outside_data", "the polygon does not overlap the terrain model",
                         "check the coordinates and their CRS", exit_code=EXIT_DATA)
    return x[ok], y[ok], z[ok], rows[ok], cols[ok], (h, w), t, epsg, ring


def _balance(dz: np.ndarray, ratio: float) -> float:
    """Shift d of the design plane such that cut = ratio * fill (cut where terrain is above)."""
    lo, hi = float(dz.min()), float(dz.max())
    for _ in range(80):  # cut(d) - ratio*fill(d) decreases monotonically with d
        d = (lo + hi) / 2
        r = dz - d
        if r[r > 0].sum() - ratio * -r[r < 0].sum() > 0:
            lo = d
        else:
            hi = d
    return (lo + hi) / 2


def leveling(project: Path, coords, crs: str | None = None, slope_x_pct: float | None = None,
             slope_y_pct: float | None = None, cut_fill_ratio: float = 1.0, res: float = 1.0) -> dict:
    """Design plane z = a (x - x0) + b (y - y0) + c over the field and its earthwork. slope_x_pct /
    slope_y_pct impose the plane's rise toward east / north (percent); unset ones are least-squares."""
    x, y, z, rows, cols, shape, t, epsg, ring = _field(project, coords, crs, res)
    x0, y0 = float(x.mean()), float(y.mean())
    dx, dy = x - x0, y - y0
    fixed_a = None if slope_x_pct is None else slope_x_pct / 100
    fixed_b = None if slope_y_pct is None else slope_y_pct / 100
    free = {"a": dx, "b": dy}
    if fixed_a is not None:
        del free["a"]
    if fixed_b is not None:
        del free["b"]
    rhs = z - (fixed_a or 0) * dx - (fixed_b or 0) * dy
    coef = np.linalg.lstsq(np.column_stack([np.ones_like(dx), *free.values()]), rhs, rcond=None)[0]
    sol = dict(zip(free, coef[1:]))
    a = fixed_a if fixed_a is not None else sol["a"]
    b = fixed_b if fixed_b is not None else sol["b"]
    plane = a * dx + b * dy
    c = float(np.mean(z - plane)) + _balance(z - plane - np.mean(z - plane), cut_fill_ratio)
    cut_fill = z - (plane + c)  # + cut (terrain above design), - fill
    cell = res * res
    out = np.full(shape, dem.NODATA, np.float32)
    out[rows, cols] = cut_fill
    path = Path(project) / "cutfill.tif"
    dem.write_geotiff(path, out, t.c, t.f, res, epsg, dem.NODATA)
    cut, fill = float(cut_fill[cut_fill > 0].sum() * cell), float(-cut_fill[cut_fill < 0].sum() * cell)
    return {"schema": "nadir.leveling/1", "project": str(project), "crs": f"EPSG:{epsg}",
            "area_m2": round(len(z) * cell, 1),
            "design_plane": {"slope_east_pct": round(float(a) * 100, 4), "slope_north_pct": round(float(b) * 100, 4),
                             "elevation_at_centroid_m": round(c, 3), "centroid": [round(x0, 3), round(y0, 3)],
                             "fitted": [n for n, f in (("slope_east", fixed_a), ("slope_north", fixed_b)) if f is None]},
            "cut_m3": round(cut, 2), "fill_m3": round(fill, 2), "cut_fill_ratio": round(cut / fill, 3) if fill else None,
            "max_cut_m": round(float(cut_fill.max()), 3), "max_fill_m": round(float(-cut_fill.min()), 3),
            "mean_depth_m": round(float(np.abs(cut_fill).mean()), 3), "cutfill_tif": str(path)}


def furrows(project: Path, coords, crs: str | None = None, grade_pct: float = 0.3, spacing_m: float = 5.0,
            res: float = 1.0) -> dict:
    """Furrow direction giving `grade_pct` (downhill along the furrow) on the field's least-squares
    plane, and parallel furrow lines every spacing_m with the grade each has on the DTM."""
    x, y, z, rows, cols, shape, t, epsg, ring = _field(project, coords, crs, res)
    x0, y0 = float(x.mean()), float(y.mean())
    a, b, c = np.linalg.lstsq(np.column_stack([x - x0, y - y0, np.ones_like(x)]), z, rcond=None)[0]
    gmax = math.hypot(a, b) * 100  # steepest slope of the plane, percent
    g = grade_pct
    if gmax < g:
        raise NadirError("field_too_flat", f"the field's slope ({gmax:.2f} %) is below the target grade ({g} %)",
                         "lower grade_pct or plan land leveling (leveling tool)", exit_code=EXIT_DATA)
    # direction (unit u at azimuth phi) has slope -(a ux + b uy); downhill azimuth phi0, then rotate so the
    # along-furrow fall equals g: cos(delta) = g / gmax
    down = math.atan2(-a, -b)  # azimuth (from north, clockwise) of steepest descent
    delta = math.acos(min(1.0, g / gmax))
    azimuths = [(math.degrees(down + s * delta)) % 360 for s in (1, -1)]
    az = math.radians(azimuths[0])
    u = np.array([math.sin(az), math.cos(az)])  # furrow direction (east, north)
    n = np.array([-u[1], u[0]])  # across furrows
    pts = ring[:-1]
    offs = np.arange((pts @ n).min() + spacing_m / 2, (pts @ n).max(), spacing_m)
    to_wgs = Transformer.from_crs(epsg, 4326, always_xy=True)
    features, grades = [], []
    with _open(project, "dtm") as src:
        for o in offs:
            seg = _clip_line(pts, n, u, o)
            if seg is None or np.linalg.norm(seg[1] - seg[0]) < 2 * res:
                continue
            length = float(np.linalg.norm(seg[1] - seg[0]))
            s = np.linspace(0, 1, max(2, int(length / res)))
            line = seg[0] + s[:, None] * (seg[1] - seg[0])
            zl = _sample(src, line)
            okz = np.isfinite(zl)
            if okz.sum() < 2:
                continue
            fit = np.polyfit(s[okz] * length, zl[okz], 1)  # fall per meter along the furrow direction
            lon, lat = to_wgs.transform(line[[0, -1], 0], line[[0, -1], 1])
            features.append({"type": "Feature", "properties": {
                "length_m": round(length, 2), "grade_pct": round(-fit[0] * 100, 3),
                "max_deviation_m": round(float(np.abs(zl[okz] - np.polyval(fit, s[okz] * length)).max()), 3)},
                "geometry": {"type": "LineString", "coordinates": np.round(np.column_stack([lon, lat]), 8).tolist()}})
            grades.append(-fit[0] * 100)
    path = Path(project) / "furrows.geojson"
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    return {"schema": "nadir.furrows/1", "project": str(project), "crs": f"EPSG:{epsg}",
            "field_slope_pct": round(gmax, 3), "field_downhill_azimuth_deg": round(math.degrees(down) % 360, 2),
            "target_grade_pct": g, "furrow_azimuth_deg": [round(v, 2) for v in azimuths],
            "cross_slope_pct": round(gmax * math.sin(delta), 3), "furrows": len(features), "spacing_m": spacing_m,
            "grade_on_dtm_pct": {"mean": round(float(np.mean(grades)), 3) if grades else None,
                                 "min": round(float(np.min(grades)), 3) if grades else None,
                                 "max": round(float(np.max(grades)), 3) if grades else None},
            "furrows_geojson": str(path)}


def _clip_line(pts: np.ndarray, n: np.ndarray, u: np.ndarray, offset: float):
    """Segment of the line {p : p.n = offset} inside the (convex or not) polygon: from the first to
    the last crossing of its edges."""
    hits = []
    for p, q in zip(pts, np.roll(pts, -1, axis=0)):
        dp, dq = p @ n - offset, q @ n - offset
        if dp == dq or dp * dq > 0:
            continue
        hits.append(p + (q - p) * (dp / (dp - dq)))
    if len(hits) < 2:
        return None
    hits = np.array(hits)
    along = hits @ u
    return np.array([hits[np.argmin(along)], hits[np.argmax(along)]])
