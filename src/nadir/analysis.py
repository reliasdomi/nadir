"""Questions about the products: heights at points, profiles, lengths, areas and cut/fill volumes.
Coordinates come in the project's CRS (default) or any CRS PROJ knows (EPSG:4326 = lon, lat)."""

from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.features import geometry_mask
from scipy import ndimage

from .project import EXIT_DATA, EXIT_USAGE, NadirError


def _open(project: Path, name: str):
    path = Path(project) / f"{name}.tif"
    if not path.exists():
        raise NadirError("no_product", f"{path} does not exist", "run the pipeline through the dem stage first",
                         exit_code=EXIT_DATA)
    return rasterio.open(path)


def _to_project(project: Path, xy, crs: str | None) -> tuple[np.ndarray, int]:
    with _open(project, "dsm") as src:
        epsg = src.crs.to_epsg()
    xy = np.asarray(xy, float).reshape(-1, 2)
    if crs and crs.upper() != f"EPSG:{epsg}":
        try:
            x, y = Transformer.from_crs(crs, epsg, always_xy=True).transform(xy[:, 0], xy[:, 1])
        except Exception as e:
            raise NadirError("bad_crs", f"cannot use CRS {crs!r}: {e}", "use e.g. 'EPSG:4326' (lon, lat)",
                             exit_code=EXIT_USAGE) from None
        xy = np.column_stack([x, y])
    if not np.isfinite(xy).all():
        raise NadirError("bad_coordinates", f"coordinates {np.asarray(xy).tolist()} are not valid in {crs or 'the project CRS'}",
                         "EPSG:4326 takes lon, lat in degrees; omit crs to use the project's own CRS",
                         exit_code=EXIT_USAGE)
    return xy, epsg


def _sample(src, xy: np.ndarray) -> np.ndarray:
    """Bilinear raster values at xy (NaN outside the data)."""
    inv = ~src.transform
    cols, rows = inv @ (xy[:, 0], xy[:, 1])
    a = src.read(1).astype(np.float64)
    nodata = src.nodata
    v = ndimage.map_coordinates(a, [np.asarray(rows) - 0.5, np.asarray(cols) - 0.5], order=1, cval=np.nan)
    near = ndimage.map_coordinates(a, [np.asarray(rows) - 0.5, np.asarray(cols) - 0.5], order=0, cval=np.nan)
    return np.where(np.isnan(near) | (near == nodata), np.nan, v)


def _clean(v):
    return None if v is None or not np.isfinite(v) else round(float(v), 3)


def query(project: Path, at=None, profile=None, samples: int = 100, crs: str | None = None) -> dict:
    """Heights (DSM, DTM, above ground) at points `at` [[x, y], ...] and/or along `profile`
    [[x1, y1], [x2, y2]] sampled `samples` times."""
    if at is None and profile is None:
        raise NadirError("no_query", "nothing to query", "pass points (at) or a profile", exit_code=EXIT_USAGE)
    out: dict = {"schema": "nadir.query/1", "project": str(project)}
    to_lonlat = None
    with _open(project, "dsm") as dsm, _open(project, "dtm") as dtm:
        to_lonlat = Transformer.from_crs(dsm.crs, 4326, always_xy=True)
        out["crs"] = f"EPSG:{dsm.crs.to_epsg()}"
        if at is not None:
            xy, _ = _to_project(project, at, crs)
            zs, zt = _sample(dsm, xy), _sample(dtm, xy)
            lon, lat = to_lonlat.transform(xy[:, 0], xy[:, 1])
            extra = {}  # optional products: terrain and multispectral stages
            for name, key in (("slope", "slope_pct"), ("ndvi", "ndvi"), ("ndre", "ndre")):
                if (Path(project) / f"{name}.tif").exists():
                    with _open(project, name) as r:
                        extra[key] = _sample(r, xy)
            out["points"] = [{"x": round(float(x), 3), "y": round(float(y), 3), "lon": round(float(lo), 8),
                              "lat": round(float(la), 8), "dsm": _clean(a), "dtm": _clean(b),
                              "height_above_ground": _clean(a - b), "slope_pct": None,
                              **{k: _clean(v[n]) for k, v in extra.items()}}
                             for n, (x, y, lo, la, a, b) in enumerate(zip(xy[:, 0], xy[:, 1], lon, lat, zs, zt))]
        if profile is not None:
            ends, _ = _to_project(project, profile, crs)
            if len(ends) != 2:
                raise NadirError("bad_profile", "a profile needs exactly two points", "pass [[x1, y1], [x2, y2]]",
                                 exit_code=EXIT_USAGE)
            t = np.linspace(0, 1, max(2, int(samples)))
            xy = ends[0] + t[:, None] * (ends[1] - ends[0])
            d = t * float(np.linalg.norm(ends[1] - ends[0]))
            zs, zt = _sample(dsm, xy), _sample(dtm, xy)
            ok = np.isfinite(zt)
            out["profile"] = {"length_m": round(float(d[-1]), 3), "distance_m": np.round(d, 3).tolist(),
                              "dsm": [_clean(v) for v in zs], "dtm": [_clean(v) for v in zt],
                              "dtm_slope_mean_pct": _clean(100 * np.nanmean(np.abs(np.diff(zt[ok]) / np.diff(d[ok]))))
                              if ok.sum() > 1 else None}
    return out


def _zonal(project: Path, ring: np.ndarray) -> dict:
    """Vegetation index statistics inside a polygon (zonal statistics)."""
    out = {}
    for name in ("ndvi", "ndre"):
        if not (Path(project) / f"{name}.tif").exists():
            continue
        with _open(project, name) as src:
            win = rasterio.windows.from_bounds(*ring.min(0), *ring.max(0), transform=src.transform)
            win = win.round_offsets().round_lengths()
            a = src.read(1, window=win, boundless=True, fill_value=src.nodata)
            inside = geometry_mask([{"type": "Polygon", "coordinates": [ring.tolist()]}], out_shape=a.shape,
                                   transform=src.window_transform(win), invert=True)
            v = a[inside & (a != src.nodata) & np.isfinite(a)]
        if len(v):
            out[name] = {"mean": round(float(v.mean()), 3), "p10": round(float(np.percentile(v, 10)), 3),
                         "p50": round(float(np.percentile(v, 50)), 3), "p90": round(float(np.percentile(v, 90)), 3)}
    return out


def measure(project: Path, coords, kind: str = "polygon", surface: str = "dsm", base: str | float = "boundary",
            crs: str | None = None) -> dict:
    """kind 'line': planimetric and 3D length over the surface. kind 'polygon': area, perimeter and
    cut/fill volume of `surface` against `base`: 'boundary' (least-squares plane through the
    polygon edge heights, the usual stockpile method), 'lowest' (lowest edge height) or a number."""
    xy, epsg = _to_project(project, coords, crs)
    if kind not in ("line", "polygon") or len(xy) < (2 if kind == "line" else 3):
        raise NadirError("bad_geometry", f"{kind} needs {'2' if kind == 'line' else '3'}+ points",
                         "pass more vertices", exit_code=EXIT_USAGE)
    out: dict = {"schema": "nadir.measure/1", "project": str(project), "kind": kind, "crs": f"EPSG:{epsg}"}
    with _open(project, surface) as src:
        if kind == "line":
            seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
            n = max(2, int(seg.sum() / abs(src.transform.a)))
            d = np.concatenate([[0], np.cumsum(seg)])
            t = np.linspace(0, d[-1], n)
            pts = np.column_stack([np.interp(t, d, xy[:, 0]), np.interp(t, d, xy[:, 1])])
            z = _sample(src, pts)
            ok = np.isfinite(z)
            out.update(length_m=round(float(d[-1]), 3), length_3d_m=round(float(
                np.sqrt(np.diff(t[ok]) ** 2 + np.diff(z[ok]) ** 2).sum()), 3) if ok.sum() > 1 else None)
            return out
        ring = np.vstack([xy, xy[:1]])
        area = 0.5 * abs(np.dot(ring[:-1, 0], ring[1:, 1]) - np.dot(ring[1:, 0], ring[:-1, 1]))  # shoelace
        perimeter = float(np.linalg.norm(np.diff(ring, axis=0), axis=1).sum())
        win = rasterio.windows.from_bounds(*xy.min(0), *xy.max(0), transform=src.transform).round_offsets().round_lengths()
        a = src.read(1, window=win, boundless=True, fill_value=src.nodata).astype(np.float64)
        t = src.window_transform(win)
        inside = geometry_mask([{"type": "Polygon", "coordinates": [ring.tolist()]}], out_shape=a.shape,
                               transform=t, invert=True) & (a != src.nodata)
        cell = abs(t.a * t.e)
        edge = np.vstack([np.column_stack([np.linspace(p[0], q[0], 50), np.linspace(p[1], q[1], 50)])
                          for p, q in zip(ring[:-1], ring[1:])])
        ze = _sample(src, edge)
        good = np.isfinite(ze)
        if not inside.any() or good.sum() < 3:
            raise NadirError("outside_data", "the polygon does not overlap the surface model",
                             "check the coordinates and their CRS", exit_code=EXIT_DATA)
        rows, cols = np.nonzero(inside)
        cx, cy = rasterio.transform.xy(t, rows, cols)
        cx, cy = np.asarray(cx), np.asarray(cy)
        if base == "boundary":
            A = np.column_stack([edge[good], np.ones(good.sum())])
            coef = np.linalg.lstsq(A, ze[good], rcond=None)[0]
            zb = coef[0] * cx + coef[1] * cy + coef[2]
            base_desc = {"type": "boundary_plane", "mean_m": round(float(zb.mean()), 3)}
        elif base == "lowest":
            zb = np.full(len(cx), float(np.nanmin(ze)))
            base_desc = {"type": "lowest_edge", "elevation_m": round(float(zb[0]), 3)}
        else:
            zb = np.full(len(cx), float(base))
            base_desc = {"type": "elevation", "elevation_m": float(base)}
        dz = a[rows, cols] - zb
        out["vegetation"] = _zonal(project, ring) if (Path(project) / "ndvi.tif").exists() else None
        out.update(area_m2=round(float(area), 3), perimeter_m=round(perimeter, 3), surface=surface,
                   volume={"base": base_desc, "cut_m3": round(float(dz[dz > 0].sum() * cell), 3),
                           "fill_m3": round(float(-dz[dz < 0].sum() * cell), 3),
                           "net_m3": round(float(dz.sum() * cell), 3)},
                   coverage=round(float(inside.sum() * cell / max(area, 1e-9)), 3))
    return out
