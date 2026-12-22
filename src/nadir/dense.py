"""Stage 6 — dense: PatchMatch multi-view stereo per photo, then depth-map fusion -> dense.ply.

Every pixel of a reference photo holds a plane hypothesis (depth along its ray + normal). A plane
is scored by NCC between an 11x11 reference window (sampled every 2 px) and its warp into each
source photo through the plane-induced homography; the best K source scores are averaged.
Hypotheses spread from neighbors (red-black checkerboard: half the pixels update in parallel while
reading the other half) and are randomly refined with shrinking perturbations.
Bleyer et al. 2011, "PatchMatch Stereo"; Galliani et al. 2015, "Massively Parallel Multiview
Stereopsis by Surface Normal Diffusion" (Gipuma); Schönberger et al. 2016 (source selection).
Fusion keeps a point when >= 2 other depth maps agree with it (Galliani et al. 2015 §4)."""

import math
import os
import time
from pathlib import Path

import cv2
import numpy as np
from numba import njit, prange

from . import blocks, bundle, geo, ply, sfm
from .features import load_image
from .project import EXIT_DATA, NadirError, check, log, read_json, write_stage

RADIUS, STEP = 5, 2  # 11x11 window, every 2nd pixel: 36 samples
BLOCK_MARGIN_M = 40.0  # each block's cloud reaches this far into its neighbors (DEM filters need context)
NEIGHBORS = np.array([[0, -1], [0, 1], [-1, 0], [1, 0], [0, -5], [0, 5], [-5, 0], [5, 0]])  # odd distance


# ----------------------------------------------------------------------------- kernels (Numba)

@njit(inline="always")
def _rand(seed):
    """splitmix64 -> [0, 1): deterministic per (pixel, iteration, draw), safe across threads."""
    z = np.uint64(seed) + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return float(z >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@njit(inline="always", fastmath=True)
def _sample(img, x, y):
    h, w = img.shape
    x0, y0 = int(math.floor(x)), int(math.floor(y))
    if x0 < 0 or y0 < 0 or x0 >= w - 1 or y0 >= h - 1:
        return -1.0
    ax, ay = x - x0, y - y0
    return ((1 - ay) * ((1 - ax) * img[y0, x0] + ax * img[y0, x0 + 1])
            + ay * ((1 - ax) * img[y0 + 1, x0] + ax * img[y0 + 1, x0 + 1]))


@njit(fastmath=True, cache=True)
def _cost(u, v, nx, ny, nz, depth, ref, srcs, Kr, Ks, Rrs, trs, rmean, rvar, k_best, k_min):
    """Mean of the k_best (1 - NCC) scores over sources for the plane (n, depth) at pixel (u, v)."""
    f, cx, cy = Kr[0], Kr[1], Kr[2]
    d = -(nx * (u - cx) / f + ny * (v - cy) / f + nz) * depth  # plane n.X + d = 0 through the pixel's point
    if abs(d) < 1e-9 or rvar[v, u] < 1e-6:
        return 2.0
    c1 = c2 = c3 = 2.0
    n = (2 * RADIUS // STEP + 1) ** 2
    for s in range(srcs.shape[0]):
        R, t = Rrs[s], trs[s]
        # H = Ks (R - t n^T / d) Kr^-1
        m00, m01, m02 = R[0, 0] - t[0] * nx / d, R[0, 1] - t[0] * ny / d, R[0, 2] - t[0] * nz / d
        m10, m11, m12 = R[1, 0] - t[1] * nx / d, R[1, 1] - t[1] * ny / d, R[1, 2] - t[1] * nz / d
        m20, m21, m22 = R[2, 0] - t[2] * nx / d, R[2, 1] - t[2] * ny / d, R[2, 2] - t[2] * nz / d
        g02, g12, g22 = m02 - (cx * m00 + cy * m01) / f, m12 - (cx * m10 + cy * m11) / f, m22 - (cx * m20 + cy * m21) / f
        fs, cxs, cys = Ks[s, 0], Ks[s, 1], Ks[s, 2]
        h00, h01, h02 = (fs * m00 + cxs * m20) / f, (fs * m01 + cxs * m21) / f, fs * g02 + cxs * g22
        h10, h11, h12 = (fs * m10 + cys * m20) / f, (fs * m11 + cys * m21) / f, fs * g12 + cys * g22
        h20, h21, h22 = m20 / f, m21 / f, g22
        ss = ss2 = srs = 0.0
        ok = True
        for dv in range(-RADIUS, RADIUS + 1, STEP):
            for du in range(-RADIUS, RADIUS + 1, STEP):
                qx, qy = u + du, v + dv
                w = h20 * qx + h21 * qy + h22
                if w <= 1e-9:
                    ok = False
                    break
                val = _sample(srcs[s], (h00 * qx + h01 * qy + h02) / w, (h10 * qx + h11 * qy + h12) / w)
                if val < 0:
                    ok = False
                    break
                ss += val
                ss2 += val * val
                srs += ref[qy, qx] * val
            if not ok:
                break
        c = 2.0
        if ok:
            var_s = ss2 - ss * ss / n
            if var_s > 1e-6:
                c = 1.0 - (srs - rmean[v, u] * ss) / math.sqrt(rvar[v, u] * var_s)
        if c < c1:
            c1, c2, c3 = c, c1, c2
        elif c < c2:
            c2, c3 = c, c2
        elif c < c3:
            c3 = c
    # average the best k of the sources that see the window (at least k_min of them must)
    k = max(k_min, min(k_best, (c1 < 2.0) + (c2 < 2.0) + (c3 < 2.0)))
    return c1 if k == 1 else (c1 + c2) / 2 if k == 2 else (c1 + c2 + c3) / 3


@njit(parallel=True, fastmath=True, cache=True)
def _ref_stats(ref, rmean, rvar):
    h, w = ref.shape
    n = (2 * RADIUS // STEP + 1) ** 2
    for v in prange(RADIUS, h - RADIUS):
        for u in range(RADIUS, w - RADIUS):
            s = s2 = 0.0
            for dv in range(-RADIUS, RADIUS + 1, STEP):
                for du in range(-RADIUS, RADIUS + 1, STEP):
                    x = ref[v + dv, u + du]
                    s += x
                    s2 += x * x
            rmean[v, u] = s / n
            rvar[v, u] = s2 - s * s / n


@njit(inline="always")
def _facing(nx, ny, nz, rx, ry):
    """Unit normal, flipped to face the camera (n . ray < 0)."""
    norm = math.sqrt(nx * nx + ny * ny + nz * nz) + 1e-12
    nx, ny, nz = nx / norm, ny / norm, nz / norm
    if nx * rx + ny * ry + nz > 0:
        return -nx, -ny, -nz
    return nx, ny, nz


@njit(parallel=True, fastmath=True, cache=True)
def _init(depth, normal, cost, ref, srcs, Kr, Ks, Rrs, trs, rmean, rvar, zmin, zmax, k_best, k_min, seed):
    h, w = depth.shape
    for v in prange(RADIUS, h - RADIUS):
        for u in range(RADIUS, w - RADIUS):
            base = np.uint64(((v * w + u) * 16 + seed) & 0x7FFFFFFFFFFFFFFF)
            # uniform in inverse depth: equal steps in disparity
            z = 1.0 / (1.0 / zmax + _rand(base) * (1.0 / zmin - 1.0 / zmax))
            rx, ry = (u - Kr[1]) / Kr[0], (v - Kr[2]) / Kr[0]
            nx, ny, nz = _facing(_rand(base + np.uint64(1)) - 0.5, _rand(base + np.uint64(2)) - 0.5, -1.0, rx, ry)
            depth[v, u], normal[v, u, 0], normal[v, u, 1], normal[v, u, 2] = z, nx, ny, nz
            cost[v, u] = _cost(u, v, nx, ny, nz, z, ref, srcs, Kr, Ks, Rrs, trs, rmean, rvar, k_best, k_min)


@njit(parallel=True, fastmath=True, cache=True)
def _sweep(color, it, depth, normal, cost, ref, srcs, Kr, Ks, Rrs, trs, rmean, rvar, zmin, zmax, k_best, k_min, seed):
    h, w = depth.shape
    f, cx, cy = Kr[0], Kr[1], Kr[2]
    scale = 0.5 ** it
    for v in prange(RADIUS, h - RADIUS):
        for u in range(RADIUS + (v + RADIUS + color) % 2, w - RADIUS, 2):
            rx, ry = (u - cx) / f, (v - cy) / f
            bz, bnx, bny, bnz, bc = depth[v, u], normal[v, u, 0], normal[v, u, 1], normal[v, u, 2], cost[v, u]
            for k in range(NEIGHBORS.shape[0]):  # propagation: a neighbor's plane, intersected with this ray
                vv, uu = v + NEIGHBORS[k, 0], u + NEIGHBORS[k, 1]
                if vv < RADIUS or uu < RADIUS or vv >= h - RADIUS or uu >= w - RADIUS:
                    continue
                nx, ny, nz, zq = normal[vv, uu, 0], normal[vv, uu, 1], normal[vv, uu, 2], depth[vv, uu]
                d = -(nx * (uu - cx) / f + ny * (vv - cy) / f + nz) * zq
                den = nx * rx + ny * ry + nz
                if abs(den) < 1e-9:
                    continue
                z = -d / den
                if z < zmin or z > zmax:
                    continue
                c = _cost(u, v, nx, ny, nz, z, ref, srcs, Kr, Ks, Rrs, trs, rmean, rvar, k_best, k_min)
                if c < bc:
                    bz, bnx, bny, bnz, bc = z, nx, ny, nz, c
            base = np.uint64((((v * w + u) * 64 + it * 8) * 31 + seed) & 0x7FFFFFFFFFFFFFFF)
            for k in range(3):  # refinement: perturb depth and normal, shrinking every iteration
                r = base + np.uint64(4 * k)
                if k == 2:  # a fresh random depth keeps the search from freezing
                    z = 1.0 / (1.0 / zmax + _rand(r) * (1.0 / zmin - 1.0 / zmax))
                else:
                    z = bz * (1.0 + (_rand(r) - 0.5) * 0.4 * scale)
                nx, ny, nz = _facing(bnx + (_rand(r + np.uint64(1)) - 0.5) * scale,
                                     bny + (_rand(r + np.uint64(2)) - 0.5) * scale,
                                     bnz + (_rand(r + np.uint64(3)) - 0.5) * scale, rx, ry)
                if z < zmin or z > zmax:
                    continue
                c = _cost(u, v, nx, ny, nz, z, ref, srcs, Kr, Ks, Rrs, trs, rmean, rvar, k_best, k_min)
                if c < bc:
                    bz, bnx, bny, bnz, bc = z, nx, ny, nz, c
            depth[v, u], normal[v, u, 0], normal[v, u, 1], normal[v, u, 2], cost[v, u] = bz, bnx, bny, bnz, bc


def patchmatch(ref, srcs, Kr, Ks, Rrs, trs, zmin, zmax, iters: int = 8, k_best: int = 3, seed: int = 0,
               k_min: int = 2):
    """Depth (H,W), normals (H,W,3) in the reference camera frame and cost (1 - NCC, 2 = invalid).
    ref (H,W) and srcs (S,H,W): float32 gray, undistorted pinhole photos; Kr (f,cx,cy), Ks (S,3);
    Rrs, trs: source-from-reference rotation (S,3,3) and translation (S,3)."""
    h, w = ref.shape
    depth = np.zeros((h, w), np.float32)
    normal = np.zeros((h, w, 3), np.float32)
    cost = np.full((h, w), 2.0, np.float32)
    rmean, rvar = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    args = (np.asarray(Kr, np.float64), np.asarray(Ks, np.float64), np.asarray(Rrs, np.float64),
            np.asarray(trs, np.float64))
    _ref_stats(ref, rmean, rvar)
    _init(depth, normal, cost, ref, srcs, *args, rmean, rvar, float(zmin), float(zmax), k_best, k_min, seed)
    for it in range(iters):
        for color in (0, 1):
            _sweep(color, it, depth, normal, cost, ref, srcs, *args, rmean, rvar, float(zmin), float(zmax), k_best,
                   k_min, seed)
    return depth, normal, cost


# ----------------------------------------------------------------------------- stage

def undistorted(path, intr, max_size: int):
    """Photo downscaled to max side `max_size` (area filter), then undistorted to a pinhole camera
    with the same f, cx, cy (scaled). Returns gray float32 [0,1], RGB uint8 and K = (f, cx, cy)."""
    img, sx, sy = load_image(path, max_size, dct=True)
    h, w = img.shape[:2]
    f, cx, cy = intr[0] / sx, (intr[1] + 0.5) / sx - 0.5, (intr[2] + 0.5) / sy - 0.5
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    xd = bundle.distort(np.stack([(u - cx) / f, (v - cy) / f], -1), intr[3], intr[4])
    und = cv2.remap(img, (f * xd[..., 0] + cx).astype(np.float32), (f * xd[..., 1] + cy).astype(np.float32),
                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    gray = cv2.cvtColor(und, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    return gray, und[..., ::-1].copy(), np.array([f, cx, cy])


def select_sources(model, r: int, n: int = 6, min_angle_deg: float = 3.0) -> list[int]:
    """Photos sharing the most sparse points with r at a useful triangulation angle (Schönberger et
    al. 2016 use shared points with angle weighting; this keeps the counting, thresholds the angle)."""
    s = model.used()
    img, trk = model.t["img"][s], model.t["track"][s]
    mine = np.zeros(len(model.tri), bool)
    mine[trk[img == r]] = True
    s, img, trk = s[mine[trk] & (img != r)], img[mine[trk] & (img != r)], trk[mine[trk] & (img != r)]
    a = model.X[trk] - model.C[r]
    b = model.X[trk] - model.C[img]
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    good = cos < np.cos(np.radians(min_angle_deg))
    counts = np.bincount(img[good], minlength=len(model.reg))
    order = np.argsort(-counts)
    return [int(j) for j in order[:n] if counts[j] > 50]


def depth_range(model, r: int) -> tuple[float, float]:
    s = model.used()
    pts = model.X[model.t["track"][s[model.t["img"][s] == r]]]
    z = ((pts - model.C[r]) @ model.R[r].T)[:, 2]
    z = z[z > 0]
    return float(np.percentile(z, 1) * 0.8), float(np.percentile(z, 99) * 1.25)


def _relative(model, r, s):
    R = model.R[s] @ model.R[r].T
    return R, model.R[s] @ (model.C[r] - model.C[s])


@njit(parallel=True, fastmath=True, cache=True)
def _fuse_map(v, u, z, nrm_r, cost_r, Kr, Rr, Cr, srcs, depth, normal, valid, used, K, R, C, rel_depth, cos_max,
              min_views, strong_cost, out_X, out_n, keep):
    """Fuse the candidate pixels (v, u) of one depth map against its source maps (one thread per pixel).
    Marks only touch source maps, never this one, so pixels are independent."""
    f, cx, cy = Kr[0], Kr[1], Kr[2]
    for p in prange(len(v)):
        xc = np.array([(u[p] - cx) / f * z[p], (v[p] - cy) / f * z[p], z[p]])
        Xw = Rr.T @ xc + Cr
        nw = Rr.T @ nrm_r[p]
        acc = Xw.copy()
        cnt = 0
        hit = np.zeros((len(srcs), 2), np.int64)
        okk = np.zeros(len(srcs), np.bool_)
        for k in range(len(srcs)):
            s = srcs[k]
            Xs = R[s] @ (Xw - C[s])
            zs = Xs[2]
            if zs <= 1e-9:
                continue
            us = int(np.rint(Xs[0] / zs * K[s, 0] + K[s, 1]))
            vs = int(np.rint(Xs[1] / zs * K[s, 0] + K[s, 2]))
            if us < 0 or vs < 0 or vs >= depth.shape[1] or us >= depth.shape[2] or not valid[s, vs, us]:
                continue
            ds = depth[s, vs, us]
            if abs(ds - zs) >= rel_depth * zs:
                continue
            ns = R[s].T @ normal[s, vs, us].astype(np.float64)
            if ns[0] * nw[0] + ns[1] * nw[1] + ns[2] * nw[2] <= cos_max:
                continue
            ray = np.array([(us - K[s, 1]) / K[s, 0] * ds, (vs - K[s, 2]) / K[s, 0] * ds, ds])
            acc += R[s].T @ ray + C[s]
            cnt += 1
            okk[k] = True
            hit[k, 0], hit[k, 1] = vs, us
        if cnt >= min_views or (strong_cost > 0 and cnt >= 1 and cost_r[p] < strong_cost):
            keep[p] = True
            out_X[p] = acc / (1 + cnt)
            out_n[p] = nw
            for k in range(len(srcs)):
                if okk[k]:
                    used[srcs[k], hit[k, 0], hit[k, 1]] = True


def fuse(project: Path, names: list[str], model, min_views: int = 2, max_cost: float = 0.5,
         rel_depth: float = 0.01, max_normal_deg: float = 30.0, strong_cost: float = 0.0, refs=None):
    """World points from each depth map where >= min_views source maps agree in depth (1 %) and
    normal (30 deg). The point is the mean of the agreeing views, and the source pixels it used
    are marked so they don't spawn duplicates (as in COLMAP's fusion, Schönberger et al. 2016).
    refs: fuse only these photos' maps (a block); only they and their sources are loaded."""
    files = {i: Path(project) / "depth" / f"{name}.npz" for i, name in enumerate(names)}
    files = {i: p for i, p in files.items() if model.reg[i] and p.exists()}
    if not files:
        raise NadirError("no_dense_points", "no depth maps", "rerun dense", exit_code=EXIT_DATA)
    meta = {}
    for i, p in files.items():
        with np.load(p) as z:
            meta[i] = (z["depth"].shape, z["K"], z["sources"])
    refs = list(files) if refs is None else [r for r in refs if r in files]
    need = sorted(set(refs) | {int(s) for r in refs for s in meta[r][2] if s in files})
    slot = {i: k for k, i in enumerate(need)}  # stack position of each loaded map
    H, W = max(meta[i][0][0] for i in need), max(meta[i][0][1] for i in need)
    n = len(need)  # loaded maps in one padded stack (zero depth = invalid): one kernel reads any source
    depth = np.zeros((n, H, W), np.float32)
    normal = np.zeros((n, H, W, 3), np.float32)
    cost = np.full((n, H, W), 2.0, np.float32)
    K = np.ones((n, 3))
    for i in need:
        with np.load(files[i]) as z:
            h, w = z["depth"].shape
            k = slot[i]
            depth[k, :h, :w], normal[k, :h, :w], cost[k, :h, :w], K[k] = z["depth"], z["normal"], z["cost"], z["K"]
    valid = (depth > 0) & (cost < max_cost)
    used = np.zeros_like(valid)
    R, C = np.ascontiguousarray(model.R[need], np.float64), np.ascontiguousarray(model.C[need], np.float64)
    pts, cols, nrm = [], [], []
    for r in refs:
        k = slot[r]
        v, u = np.nonzero(valid[k] & ~used[k])
        if not len(v):  # e.g. forest canopy: nothing photo-consistent
            continue
        srcs = np.array([slot[s] for s in meta[r][2] if s in files], np.int64)
        X = np.zeros((len(v), 3))
        nw = np.zeros((len(v), 3))
        keep = np.zeros(len(v), np.bool_)
        _fuse_map(v, u, depth[k, v, u].astype(np.float64), normal[k, v, u].astype(np.float64), cost[k, v, u],
                  K[k], R[k], C[k], srcs, depth, normal, valid, used, K, R, C, rel_depth,
                  np.cos(np.radians(max_normal_deg)), min_views, strong_cost, X, nw, keep)
        pts.append(X[keep].astype(np.float32))  # ENU near origin: ~0.1 mm
        with np.load(files[r]) as zf:
            cols.append(zf["rgb"][v[keep], u[keep]])
        nrm.append(nw[keep].astype(np.float32))
    if not pts or not sum(len(p) for p in pts):
        raise NadirError("no_dense_points", "no depth-map points were confirmed by other photos",
                         "check overlap and texture; try a larger max_size", exit_code=EXIT_DATA)
    gsd = float(np.median([np.median(depth[slot[i]][valid[slot[i]]]) / K[slot[i], 0] for i in refs
                           if valid[slot[i]].any()]))
    return np.concatenate(pts), np.concatenate(cols), np.concatenate(nrm), gsd  # float32 ENU; PLY writes double


def run(project: Path, max_size: int = 1224, sources: int = 6, iterations: int = 8, min_views: int = 1,
        device: str = "auto", min_sources: int = 1, strong_cost: float = 0.0) -> dict:
    """Stage 6: depth map per registered photo (PatchMatch), fusion -> dense.ply (projected CRS).
    device: "gpu" (WebGPU), "cpu" (Numba) or "auto" (GPU when one is usable). A point needs a
    photo-consistent match in min_sources source photos and agreement with min_views other depth
    maps: 1/1 (two views, as OpenMVS in ODM) covers the low-overlap edges of a flight; 2/2 is
    stricter and leaves ~25 % of aukerman's edge area empty."""
    from . import dense_gpu
    started = time.time()
    use_gpu = device == "gpu" or (device == "auto" and dense_gpu.available())
    if use_gpu and not dense_gpu.available():
        raise NadirError("no_gpu", "no usable GPU (WebGPU adapter) found", "use device 'cpu' or 'auto'",
                         exit_code=EXIT_DATA)
    solver = dense_gpu.patchmatch if use_gpu else patchmatch
    project = Path(project)
    data = read_json(project / "images.json")
    model = sfm.load_model(project)
    names = [im["name"] for im in data["images"]]
    reg = np.flatnonzero(model.reg)
    (project / "depth").mkdir(exist_ok=True)
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(min(8, os.cpu_count() or 1))
    cache: dict = {}  # photo -> future of its undistorted copy; decoding overlaps the GPU work

    def photo(i):
        if i not in cache:
            cache[i] = pool.submit(undistorted, data["images"][i]["path"], model.intr[model.img_model[i]], max_size)
        return cache[i]

    def stamp(r, src) -> str:  # a depth map is only reusable for the same cameras and settings
        import hashlib
        parts = [model.R[[r, *src]], model.C[[r, *src]], model.intr, np.array([max_size, iterations, min_sources, *src])]
        return hashlib.sha1(b"".join(np.ascontiguousarray(a, np.float64).tobytes() for a in parts)).hexdigest()

    todo = []
    for r in reg:
        src = select_sources(model, r, sources)
        out = project / "depth" / f"{names[r]}.npz"
        if src and out.exists():
            with np.load(out) as z:
                if "stamp" in z.files and str(z["stamp"]) == stamp(r, src):
                    continue
        if src:
            todo.append((int(r), src))
    for n_done, (r, src) in enumerate(todo):
        for rr, ss in todo[n_done:n_done + 2]:  # this photo and the next one's
            for i in (rr, *ss):
                photo(i)
        t0 = time.time()
        out = project / "depth" / f"{names[r]}.npz"
        gray, rgb, Kr = photo(r).result()
        srcs = np.stack([photo(s).result()[0] for s in src])
        rel = [_relative(model, r, s) for s in src]
        zmin, zmax = depth_range(model, r)
        depth, normal, cost = solver(gray, srcs, Kr, np.stack([photo(s).result()[2] for s in src]),
                                         np.stack([a for a, _ in rel]), np.stack([b for _, b in rel]),
                                         zmin, zmax, iterations, seed=int(r), k_min=min_sources)
        tmp = out.with_suffix(".tmp.npz")
        np.savez(tmp, depth=depth, normal=normal.astype(np.float16), cost=cost.astype(np.float16),
                 rgb=rgb, K=Kr, sources=np.array(src), stamp=np.array(stamp(r, src)))
        os.replace(tmp, out)
        needed = {i for rr, ss in todo[n_done + 1:n_done + 3] for i in (rr, *ss)}
        for i in [i for i in cache if i not in needed]:  # keep the cache small
            del cache[i]
        log.info("dense: %s (%d/%d) %.1fs, %.0f%% pixels with NCC > 0.5", names[r], n_done + 1, len(todo),
                 time.time() - t0, 100 * (cost < 0.5).mean())
    pool.shutdown()
    for i in np.flatnonzero(~model.reg):  # a photo that is no longer registered must not contribute
        (project / "depth" / f"{names[i]}.npz").unlink(missing_ok=True)
    origin, epsg, georef = sfm.frame_of(project)
    comments = [f"crs EPSG:{epsg}" if georef else "crs local"]
    to_crs = (lambda pts: geo.enu_to_crs(origin, pts, epsg)) if georef else None
    part = blocks.load(project)
    if part is None:
        X, rgb, nrm, voxel = fuse(project, names, model, min_views, strong_cost=strong_cost)
        ply.write_ply(project / "dense.ply", X, rgb, nrm, comments=comments, transform=to_crs)
        n_points, area = len(X), _area(X)
    else:  # block by block: each keeps its Voronoi cell (dense.ply) and cell + margin (its DEM's input)
        index = {nm: i for i, nm in enumerate(names)}
        centers = np.array([b["center"] for b in part["blocks"]])
        cells, n_points, area, gsds = [], 0, 0.0, []
        for b, blk in enumerate(part["blocks"]):
            refs = [index[nm] for nm in blk["core"]]
            try:
                X, rgb, nrm, g = fuse(project, names, model, min_views, strong_cost=strong_cost, refs=refs)
            except NadirError:
                continue
            folder = project / "blocks" / blk["name"]
            near = blocks.near_cell(X[:, :2], centers, b, BLOCK_MARGIN_M)
            ply.write_ply(folder / "dense.ply", X[near], rgb[near], nrm[near], comments=comments, transform=to_crs)
            mine = blocks.owner(X[:, :2], centers) == b
            ply.write_ply(folder / "cell.ply", X[mine], rgb[mine], nrm[mine], comments=comments, transform=to_crs)
            cells.append(folder / "cell.ply")
            n_points, area = n_points + int(mine.sum()), area + _area(X[mine])
            gsds.append(g)
            log.info("dense: block %s fused, %d points (%d with margin)", blk["name"], mine.sum(), near.sum())
            del X, rgb, nrm
        if not cells:
            raise NadirError("no_dense_points", "no block produced dense points", "check overlap", exit_code=EXIT_DATA)
        ply.concat(cells, project / "dense.ply")
        voxel = float(np.median(gsds))
    metrics = {"points": n_points, "depth_maps": len(reg), "max_size": max_size, "gsd_m": round(voxel, 4),
               "device": "gpu" if use_gpu else "cpu", "blocks": len(part["blocks"]) if part else 1,
               "density_pts_m2": round(n_points / max(area, 1e-9), 1), "georeferenced": georef}
    checks = [check("points", n_points, 10000, n_points >= 10000, "too few dense points: low texture or overlap"),
              check("georeferenced", georef, True, georef, "no GPS/GCP: dense cloud is in a local frame")]
    return write_stage(project, "dense", started, metrics, checks)


def _area(X) -> float:
    """Ground area covered (m^2) from occupied 1 m cells."""
    if not len(X):
        return 0.0
    ij = np.floor(X[:, :2]).astype(np.int64)
    ij -= ij.min(0)
    w = int(ij[:, 1].max()) + 1
    return float(np.count_nonzero(np.bincount(ij[:, 0] * w + ij[:, 1])))
