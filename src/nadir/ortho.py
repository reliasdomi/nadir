"""Stage 8 — ortho: orthorectify every photo onto the DSM and mosaic them -> ortho.tif (RGBA).

Each ground cell takes its height from the DSM and is projected with the full camera model into
the photos that see it. The photo where it lands closest to the principal point wins (most
nadir view: least relief displacement and occlusion); the boundaries between winners are the
seamlines. Exposure differences are equalized by per-photo gains (Brown & Lowe 2007, "Automatic
Panoramic Image Stitching using Invariant Features" §6) and seams are hidden by multi-band
blending (Burt & Adelson 1983; OpenCV's implementation). Works tile by tile with a margin wider
than the blending support, so memory stays bounded."""

import os
import time
from pathlib import Path

import cv2
import numpy as np
import rasterio
from rasterio.transform import Affine
from rasterio.windows import Window
from numba import njit
from scipy import ndimage

from . import bundle, dem, features, geo, sfm
from .project import EXIT_DATA, NadirError, check, log, read_json, write_stage

BANDS = 5  # multi-band levels: blending support 2^5 = 32 px either side of a seam


class Photos:
    """Decoded photos at a reduced scale k (JPEG shrinks in the DCT), cached and safe to share
    between threads. `load(i, k)` replaces the decoder (multispectral: a false-color composite of
    calibrated bands)."""

    def __init__(self, paths: list[str], sizes: dict, k: int, load=None, keep: int = 48):
        import threading
        self.paths, self.k, self.cache, self.keep, self.lock = paths, k, {}, keep, threading.Lock()
        self.load = load or (lambda i, k: features.decode(self.paths[i], k))
        self.full = {i: np.array(wh, float) for i, wh in sizes.items()}

    def __getitem__(self, i: int) -> np.ndarray:
        from concurrent.futures import Future
        with self.lock:
            fut = self.cache.pop(i, None)
            mine = fut is None
            if mine:
                fut = Future()
            self.cache[i] = fut  # most recently used goes last
            while len(self.cache) > self.keep:  # ponytail: LRU; tiles go row by row so neighbors repeat
                self.cache.pop(next(iter(self.cache)))
        if mine:  # decode outside the lock: other threads decode other photos meanwhile
            try:
                fut.set_result(self.load(i, self.k))
            except BaseException as e:
                fut.set_exception(e)
        return fut.result()

    def to_reduced(self, xy_full: np.ndarray, i: int) -> np.ndarray:
        """Full-resolution pixel coordinates -> this cache's pixels (centers at integers). The
        DCT-reduced size is ceil(full / k), known without decoding."""
        return (xy_full + 0.5) * np.ceil(self.full[i] / self.k) / self.full[i] - 0.5


@njit(nogil=True, fastmath=True, cache=True)  # serial: tiles run on threads (Numba's workqueue isn't reentrant)
def _project(enu, R, C, f, cx, cy, k1, k2, w, h, px, ok, r2):
    for n in range(len(enu)):
        X, Y, Z = enu[n, 0] - C[0], enu[n, 1] - C[1], enu[n, 2] - C[2]
        x = R[0, 0] * X + R[0, 1] * Y + R[0, 2] * Z
        y = R[1, 0] * X + R[1, 1] * Y + R[1, 2] * Z
        z = R[2, 0] * X + R[2, 1] * Y + R[2, 2] * Z
        if z <= 0:
            z = 1.0
            ok[n] = False
        else:
            ok[n] = True
        xn, yn = x / z, y / z
        q = xn * xn + yn * yn
        d = 1 + k1 * q + k2 * q * q
        u, v = f * xn * d + cx, f * yn * d + cy
        px[n, 0], px[n, 1], r2[n] = u, v, q
        ok[n] = ok[n] and u >= 0 and v >= 0 and u <= w - 1 and v <= h - 1


def to_image(model, i: int, enu: np.ndarray, size) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Full-res pixel coordinates, validity and squared distance from the principal point
    (normalized units) of ENU points in photo i (radial model of bundle.distort)."""
    intr = model.intr[model.img_model[i]]
    n = len(enu)
    px, ok, r2 = np.empty((n, 2)), np.empty(n, np.bool_), np.empty(n)
    _project(np.ascontiguousarray(enu, np.float64), np.ascontiguousarray(model.R[i], np.float64),
             np.ascontiguousarray(model.C[i], np.float64), *map(float, intr[:5]), float(size[0]), float(size[1]),
             px, ok, r2)
    return px, ok, r2


@njit(nogil=True, cache=True)
def _pair_sums(who, col, bounds, n):
    """For every pair of photos a < b: how many samples both see and the sums of their colors there
    (samples sorted by point; who[k] the photo of observation k)."""
    count = np.zeros((n, n), np.int64)
    sa = np.zeros((n, n, 3))
    sb = np.zeros((n, n, 3))
    for p in range(len(bounds) - 1):
        for x in range(bounds[p], bounds[p + 1]):
            for y in range(x + 1, bounds[p + 1]):
                a, b, ca, cb = who[x], who[y], x, y
                if a > b:
                    a, b, ca, cb = b, a, y, x
                count[a, b] += 1
                for c in range(3):
                    sa[a, b, c] += col[ca, c]
                    sb[a, b, c] += col[cb, c]
    return count, sa, sb


def gains(model, photos: Photos, sizes, dsm, x0, y1, res, epsg, origin, step_m: float = 1.0) -> np.ndarray:
    """Per-photo, per-channel gains equalizing mean colors where photos overlap (Brown & Lowe 2007,
    sigma_N = 10 gray levels, sigma_g = 0.1)."""
    z = dsm
    s = max(1, int(round(step_m / res)))
    rows, cols = np.mgrid[s // 2:z.shape[0]:s, s // 2:z.shape[1]:s]
    keep = z[rows, cols] != dem.NODATA
    rows, cols = rows[keep], cols[keep]
    utm = np.column_stack([x0 + (cols + 0.5) * res, y1 - (rows + 0.5) * res, z[rows, cols]])
    enu = geo.crs_to_enu(origin, utm, epsg)
    reg = np.flatnonzero(model.reg)
    n = len(reg)

    def sample(k):  # photos decode on threads, so the photo cache warms up for the tiles too
        i = reg[k]
        px, ok, _ = to_image(model, i, enu, sizes[i])
        q = photos.to_reduced(px[ok], i)
        img = photos[i]
        col = np.stack([ndimage.map_coordinates(img[..., c].astype(np.float32), [q[:, 1], q[:, 0]], order=1)
                        for c in range(3)], 1)  # BGR, like the decoded photos
        return np.flatnonzero(ok), col

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        seen = list(pool.map(sample, range(n)))
    # sparse: only the samples each photo sees (a dense photos x samples array is GBs on big flights)
    who = np.concatenate([np.full(len(ix), k) for k, (ix, _) in enumerate(seen)])
    pt = np.concatenate([ix for ix, _ in seen])
    col = np.concatenate([c for _, c in seen]).astype(np.float64)
    order = np.argsort(pt, kind="stable")
    who, pt, col = who[order], pt[order], col[order]
    bounds = np.flatnonzero(np.r_[True, pt[1:] != pt[:-1], True])
    count, sa, sb = _pair_sums(who, col, bounds, n)
    counts = np.bincount(who, minlength=n)
    g = np.ones((len(model.reg), 3))
    rows_A = []
    for a in range(n):
        for b in np.flatnonzero(count[a, a + 1:] >= 50) + a + 1:
            rows_A.append((a, b, np.sqrt(count[a, b]) / 10.0, sa[a, b] / count[a, b], sb[a, b] / count[a, b]))
    for c in range(3):
        A = np.zeros((len(rows_A) + n, n))
        y = np.zeros(len(rows_A) + n)
        for k, (a, b, w, ia, ib) in enumerate(rows_A):
            A[k, a], A[k, b] = w * ia[c], -w * ib[c]
        A[len(rows_A) + np.arange(n), np.arange(n)] = np.sqrt(np.maximum(counts, 1)) / 0.1
        y[len(rows_A):] = np.sqrt(np.maximum(counts, 1)) / 0.1
        g[reg, c] = np.linalg.lstsq(A, y, rcond=None)[0]
    return g


def run(project: Path, resolution: float | None = None, tile: int = 1024, smooth_m: float = 1.0,
        panel: dict | None = None) -> dict:
    """Stage 8: ortho.tif (RGBA, alpha = coverage) on the DSM's CRS. Resolution in meters
    (default: the photos' ground sample distance, at least 5 cm like ODM). Photos are draped on
    the DSM after a median filter of `smooth_m` meters: centimeter height noise would otherwise
    shift neighboring pixels differently and melt fine texture (grass); a median keeps roof edges.
    panel: multispectral reflectance panel {"images": [...], "albedo": {band: value}} (see
    multispectral.panel_factors)."""
    started = time.time()
    project = Path(project)
    data = read_json(project / "images.json")
    model = sfm.load_model(project)
    dsm_a, dx0, dy1, dres, epsg, nodata = dem.read_geotiff(project / "dsm.tif")
    dsm_a = dsm_a[0]
    out_of_area = dsm_a == nodata
    dsm_a = dem.median_smooth(dem.push_pull(np.where(out_of_area, np.nan, dsm_a)), dres, smooth_m)
    dsm_a[out_of_area] = nodata
    reg = np.flatnonzero(model.reg)
    if not len(reg):
        raise NadirError("no_cameras", "no registered photos", "rerun sfm", exit_code=EXIT_DATA)
    images = data["images"]
    sizes = {i: (images[i]["width"], images[i]["height"]) for i in range(len(images))}
    # ground sample distance of the photos: median camera height over the DSM / focal
    ground = float(np.median(dsm_a[dsm_a != nodata]))
    origin = sfm.frame_of(project)[0]
    heights = model.C[reg, 2] - float(np.median(geo.crs_to_enu(origin, [[dx0, dy1, ground]], epsg)[:, 2]))
    gsd = float(np.median(heights) / np.median(model.intr[model.img_model[reg], 0]))
    res = float(resolution or max(0.05, round(gsd, 3)))
    k = max([f for f in (1, 2, 4, 8) if gsd * f <= res * 1.25], default=1)  # read photos near the output scale
    stack, bands = None, None
    if data.get("multispectral"):  # the RGB mosaic shows calibrated bands in false color
        from . import multispectral
        bands = multispectral.align(project, panel=panel)
        stack = multispectral.Stack(images, bands, k)
        photos = Photos([im["path"] for im in images], sizes, k, load=lambda i, k_: stack.composite(i))
    else:
        photos = Photos([im["path"] for im in images], sizes, k)
    width, height = int(np.ceil(dsm_a.shape[1] * dres / res)), int(np.ceil(dsm_a.shape[0] * dres / res))
    g = gains(model, photos, sizes, dsm_a, dx0, dy1, dres, epsg, origin)
    # uncalibrated bands: light changed between photos (clouds) and nothing in the files measured it.
    # One gain per photo (geometric mean of its channel gains) evens the mosaic and leaves band
    # ratios, hence NDVI, untouched.
    refl_gain = np.exp(np.log(np.clip(g, 1e-3, None)).mean(1)) if bands and bands.get("base_level", bands["level"]) == "relative" \
        else np.ones(len(images))
    log.info("ortho: %dx%d px at %.3f m (photo GSD %.3f m, read at 1/%d), gains %.2f-%.2f", width, height, res,
             gsd, k, g[reg].min(), g[reg].max())

    def dsm_at(rows, cols):  # bilinear DSM height at ortho cell centers
        r = ((rows + 0.5) * res) / dres - 0.5
        c = ((cols + 0.5) * res) / dres - 0.5
        z = ndimage.map_coordinates(dsm_a, [r.ravel(), c.ravel()], order=1, mode="nearest", cval=nodata)
        near = ndimage.map_coordinates(dsm_a, [r.ravel(), c.ravel()], order=0, mode="nearest")
        return np.where(near == nodata, np.nan, z).reshape(rows.shape)

    profile = {"driver": "GTiff", "width": width, "height": height, "count": 4, "dtype": "uint8",
               "crs": f"EPSG:{epsg}", "transform": Affine(res, 0, dx0, 0, -res, dy1), "photometric": "RGB",
               "compress": "deflate", "predictor": 2, "tiled": True, "blockxsize": 256, "blockysize": 256,
               "BIGTIFF": "IF_SAFER"}
    margin = 2 ** (BANDS + 1)
    covered = 0
    out = project / "ortho.tif"
    refl_dst = None
    if stack is not None:  # reflectance.tif: calibrated bands, same seamlines, no blending (keeps values)
        refl_dst = rasterio.open(project / "reflectance.tmp.tif", "w", **{
            **profile, "count": len(stack.names), "dtype": "float32", "nodata": float("nan"),
            "photometric": "MINISBLACK", "predictor": 3})
        for n, name in enumerate(stack.names):
            refl_dst.set_band_description(n + 1, name)

    def render(r0, c0):  # one tile with its blending margin; threads share the photo cache
        ra, ca = max(0, r0 - margin), max(0, c0 - margin)
        rb, cb = min(height, r0 + tile + margin), min(width, c0 + tile + margin)
        rows, cols = np.mgrid[ra:rb, ca:cb]
        z = dsm_at(rows, cols)
        inside = np.isfinite(z)
        if not inside.any():
            return None
        utm = np.column_stack([dx0 + (cols[inside] + 0.5) * res, dy1 - (rows[inside] + 0.5) * res, z[inside]])
        enu = geo.crs_to_enu(origin, utm, epsg)
        shape = rows.shape
        best = np.full(inside.sum(), np.inf)
        layers = []
        # winners on a coarse sample first: only photos that are the most central view
        # somewhere in the tile get projected, decoded and warped at full resolution
        # centrality is scored on a flat plane at the tile's median height: on the DSM itself,
        # seams between two equally central photos would trace the DSM's noise contours
        flat = enu.copy()
        flat[:, 2] = np.median(enu[:, 2])
        probe = flat[:: max(1, len(flat) // 4096)]
        scores = np.stack([np.where(ok_, r2_, np.inf) for ok_, r2_ in
                           (to_image(model, i, probe, sizes[i])[1:] for i in reg)])
        seen = np.isfinite(scores).any(0)
        winners = reg[np.unique(scores.argmin(0)[seen])] if seen.any() else []
        for i in winners:
            px, ok, _ = to_image(model, i, enu, sizes[i])
            r2 = to_image(model, i, flat, sizes[i])[2]
            if ok.sum() < 64:
                continue
            q = photos.to_reduced(px, i).astype(np.float32)
            mx = np.full(shape, -1, np.float32)
            my = np.full(shape, -1, np.float32)
            mx[inside], my[inside] = np.where(ok, q[:, 0], -1), np.where(ok, q[:, 1], -1)
            warped = cv2.remap(photos[i], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            valid = np.zeros(shape, bool)
            valid[inside] = ok
            layers.append((i, warped, valid, r2, ok, mx, my))
            best = np.where(ok, np.minimum(best, r2), best)
        if not layers:
            return None
        blender = cv2.detail_MultiBandBlender(0, BANDS)
        blender.prepare((0, 0, shape[1], shape[0]))
        any_valid = np.zeros(shape, bool)
        refl = np.full((len(stack.names), *shape), np.nan, np.float32) if stack is not None else None
        for i, warped, valid, r2, ok, mx, my in layers:
            win = np.zeros(shape, np.uint8)
            win[inside] = np.where(ok & (r2 <= best), 255, 0)
            if not win.any():
                continue
            img = np.clip(warped.astype(np.float32) * g[i], 0, 255).astype(np.int16)  # BGR gains
            blender.feed(img, win, (0, 0))
            any_valid |= valid
            if refl is not None:
                here = win > 0
                for c in range(len(stack.names)):
                    v = cv2.remap(stack[i][..., c], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                                  borderValue=float("nan"))
                    refl[c][here] = v[here] * refl_gain[i]
        result, _ = blender.blend(None, None)
        rgb = np.clip(result, 0, 255).astype(np.uint8)[..., ::-1]
        alpha = (any_valid & inside).astype(np.uint8) * 255
        sr, sc = r0 - ra, c0 - ca  # crop the margin
        h_, w_ = min(tile, height - r0), min(tile, width - c0)
        block = np.concatenate([rgb[sr:sr + h_, sc:sc + w_], alpha[sr:sr + h_, sc:sc + w_, None]], -1)
        block[block[..., 3] == 0, :3] = 0
        return r0, c0, h_, w_, block, None if refl is None else refl[:, sr:sr + h_, sc:sc + w_]

    with rasterio.open(out.with_suffix(".tmp.tif"), "w", **profile) as dst:
        dst.colorinterp = [rasterio.enums.ColorInterp.red, rasterio.enums.ColorInterp.green,
                           rasterio.enums.ColorInterp.blue, rasterio.enums.ColorInterp.alpha]
        from concurrent.futures import ThreadPoolExecutor
        cells = [(r0, c0) for r0 in range(0, height, tile) for c0 in range(0, width, tile)]
        with ThreadPoolExecutor(min(6, os.cpu_count() or 1)) as pool:  # OpenCV and Numba release the GIL
            for done in pool.map(lambda rc: render(*rc), cells):
                if done is None:
                    continue
                r0, c0, h_, w_, block, part = done
                covered += int((block[..., 3] > 0).sum())
                dst.write(np.moveaxis(block, -1, 0), window=Window(c0, r0, w_, h_))
                if part is not None:
                    refl_dst.write(part, window=Window(c0, r0, w_, h_))
        levels = [f for f in (2, 4, 8, 16, 32, 64) if min(width, height) // f >= 256]
        if levels:
            dst.build_overviews(levels, rasterio.enums.Resampling.average)
    out.with_suffix(".tmp.tif").replace(out)
    metrics = {"resolution_m": res, "width": width, "height": height, "epsg": epsg, "photos_used": len(reg),
               "photo_gsd_m": round(gsd, 4), "read_scale": k, "coverage_m2": round(covered * res * res, 1),
               "gain_range": [round(float(g[reg].min()), 3), round(float(g[reg].max()), 3)]}
    if refl_dst is not None:
        if levels:
            refl_dst.build_overviews(levels, rasterio.enums.Resampling.average)
        refl_dst.close()
        (project / "reflectance.tmp.tif").replace(project / "reflectance.tif")
        metrics.update(bands=stack.names, calibration=bands["level"],
                       calibration_method=bands.get("calibration_method", "metadata"),
                       band_alignment_correlation={b: v["correlation"] for b, v in bands["bands"].items()})
    checks = [check("coverage_m2", metrics["coverage_m2"], 100.0, covered * res * res > 100,
                    "ortho is empty: check the DSM and the camera poses")]
    return write_stage(project, "ortho", started, metrics, checks)
