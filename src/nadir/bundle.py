"""Bundle adjustment (Triggs et al. 2000, "Bundle Adjustment — A Modern Synthesis").

Jointly refines camera poses, 3D points and shared intrinsics by minimizing reprojection error,
with a robust loss and optional GPS priors on camera centers. Levenberg-Marquardt on the normal
equations, points eliminated by the Schur complement, analytic Jacobian.

Camera model (COLMAP "RADIAL"): x_c = R (X - C); u, v = x_c.xy / x_c.z;
d = 1 + k1 r^2 + k2 r^4; pixel = f d (u, v) + (cx, cy). Rotations are updated by left
perturbation R <- exp([d]x) R, whose derivative at d = 0 is -[x_c]x."""

import numpy as np
from numba import njit
from scipy.spatial.transform import Rotation

INTRINSICS = ("f", "cx", "cy", "k1", "k2")


def rotmat(w: np.ndarray) -> np.ndarray:
    return Rotation.from_rotvec(np.asarray(w, float).reshape(-1, 3)).as_matrix()


def rotvec(R: np.ndarray) -> np.ndarray:
    return Rotation.from_matrix(np.asarray(R, float).reshape(-1, 3, 3)).as_rotvec()


def distort(xn: np.ndarray, k1, k2) -> np.ndarray:
    r2 = (xn ** 2).sum(-1, keepdims=True)
    return xn * (1 + k1 * r2 + k2 * r2 ** 2)


def undistort(xd: np.ndarray, k1, k2, iters: int = 20) -> np.ndarray:
    """Inverse of `distort` by fixed-point iteration (radial model, |k r^2| << 1)."""
    xu = np.array(xd, float)
    for _ in range(iters):
        r2 = (xu ** 2).sum(-1, keepdims=True)
        xu = xd / (1 + k1 * r2 + k2 * r2 ** 2)
    return xu


def pixel_to_normalized(xy: np.ndarray, intr) -> np.ndarray:
    """Pixels -> undistorted normalized image coordinates. intr: (5,) or (M,5) [f, cx, cy, k1, k2]."""
    intr = np.asarray(intr, float)
    xd = (np.asarray(xy, float) - intr[..., 1:3]) / intr[..., :1]
    return undistort(xd, intr[..., 3:4], intr[..., 4:5])


def project(intr: np.ndarray, R: np.ndarray, C: np.ndarray, X: np.ndarray, jac: bool = False):
    """Pixels (M,2) of points X (M,3) seen by cameras (R, C) with intrinsics intr (M,5).
    With jac: also d(pixel)/d(intrinsics) (M,2,5) and d(pixel)/d(x_c) (M,2,3)."""
    xc = np.einsum("mij,mj->mi", R, X - C)
    z = xc[:, 2]
    u, v = xc[:, 0] / z, xc[:, 1] / z
    f, k1, k2 = intr[:, 0], intr[:, 3], intr[:, 4]
    r2 = u * u + v * v
    d = 1 + k1 * r2 + k2 * r2 * r2
    p = np.stack([f * d * u + intr[:, 1], f * d * v + intr[:, 2]], -1)
    if not jac:
        return p
    one, zero = np.ones_like(u), np.zeros_like(u)
    J_intr = np.stack([np.stack([d * u, one, zero, f * r2 * u, f * r2 * r2 * u], -1),
                       np.stack([d * v, zero, one, f * r2 * v, f * r2 * r2 * v], -1)], 1)
    g = 2 * (k1 + 2 * k2 * r2)  # dd/du = g u, dd/dv = g v
    J_uv = f[:, None, None] * np.stack([np.stack([d + g * u * u, g * u * v], -1),
                                         np.stack([g * u * v, d + g * v * v], -1)], 1)
    J_xc = np.stack([np.stack([1 / z, zero, -u / z], -1), np.stack([zero, 1 / z, -v / z], -1)], 1)
    return p, J_intr, J_uv @ J_xc


@njit(nogil=True, fastmath=True, cache=True)
def _reproject(intr, img_model, obs_img, obs_pt, obs_xy, R, C, X):
    """Residuals project(...) - obs_xy, one observation at a time (no (M,3,3) temporaries)."""
    M = len(obs_img)
    out = np.empty((M, 2))
    for m in range(M):
        i, p = obs_img[m], obs_pt[m]
        f, cx, cy, k1, k2 = intr[img_model[i]]
        a0, a1, a2 = X[p, 0] - C[i, 0], X[p, 1] - C[i, 1], X[p, 2] - C[i, 2]
        x = R[i, 0, 0] * a0 + R[i, 0, 1] * a1 + R[i, 0, 2] * a2
        y = R[i, 1, 0] * a0 + R[i, 1, 1] * a1 + R[i, 1, 2] * a2
        z = R[i, 2, 0] * a0 + R[i, 2, 1] * a1 + R[i, 2, 2] * a2
        u, v = x / z, y / z
        r2 = u * u + v * v
        d = 1 + k1 * r2 + k2 * r2 * r2
        out[m, 0] = f * d * u + cx - obs_xy[m, 0]
        out[m, 1] = f * d * v + cy - obs_xy[m, 1]
    return out


@njit(nogil=True, fastmath=True, cache=True)
def _linearize(intr, img_model, obs_img, obs_pt, R, C, X, sw, r_obs, idx_intr, idx_pose, n_c, P):
    """Normal equations of the observations, accumulated observation by observation: camera block
    U = Jc^T Jc, gc = Jc^T r, point blocks V_p, g_p and the coupling blocks Wm = Jo^T Jp. The
    camera-side Jacobian row is [d/d intrinsics (5), d/d rotation (3), d/d center (3)]; columns -1
    are fixed. Same quantities as building Jc as a sparse matrix, without the sparse matrix."""
    M = len(obs_img)
    U = np.zeros((n_c, n_c))
    gc = np.zeros(n_c)
    V = np.zeros((P, 3, 3))
    gp = np.zeros((P, 3))
    Wm = np.zeros((M, 11, 3))
    co = np.empty((M, 11), np.int64)
    Jo = np.empty((2, 11))
    Jp = np.empty((2, 3))
    for m in range(M):
        i, p, kk = obs_img[m], obs_pt[m], img_model[obs_img[m]]
        f, k1, k2 = intr[kk, 0], intr[kk, 3], intr[kk, 4]
        Ri = R[i]
        a0, a1, a2 = X[p, 0] - C[i, 0], X[p, 1] - C[i, 1], X[p, 2] - C[i, 2]
        x = Ri[0, 0] * a0 + Ri[0, 1] * a1 + Ri[0, 2] * a2
        y = Ri[1, 0] * a0 + Ri[1, 1] * a1 + Ri[1, 2] * a2
        z = Ri[2, 0] * a0 + Ri[2, 1] * a1 + Ri[2, 2] * a2
        u, v = x / z, y / z
        r2 = u * u + v * v
        d = 1 + k1 * r2 + k2 * r2 * r2
        g = 2 * (k1 + 2 * k2 * r2)
        # d pixel / d x_c = f [[d + g u^2, g u v], [g u v, d + g v^2]] [[1/z, 0, -u/z], [0, 1/z, -v/z]]
        j00, j01, j11 = f * (d + g * u * u), f * g * u * v, f * (d + g * v * v)
        Jx = np.empty((2, 3))
        Jx[0, 0], Jx[0, 1], Jx[0, 2] = j00 / z, j01 / z, -(j00 * u + j01 * v) / z
        Jx[1, 0], Jx[1, 1], Jx[1, 2] = j01 / z, j11 / z, -(j01 * u + j11 * v) / z
        s = sw[m]
        for r in range(2):
            uu = u if r == 0 else v
            Jo[r, 0] = d * uu * s
            Jo[r, 1] = s if r == 0 else 0.0
            Jo[r, 2] = 0.0 if r == 0 else s
            Jo[r, 3] = f * r2 * uu * s
            Jo[r, 4] = f * r2 * r2 * uu * s
            # rotation: -Jx [x_c]x
            Jo[r, 5] = -(Jx[r, 1] * z - Jx[r, 2] * y) * s
            Jo[r, 6] = -(-Jx[r, 0] * z + Jx[r, 2] * x) * s
            Jo[r, 7] = -(Jx[r, 0] * y - Jx[r, 1] * x) * s
            for c in range(3):
                jp = (Jx[r, 0] * Ri[0, c] + Jx[r, 1] * Ri[1, c] + Jx[r, 2] * Ri[2, c]) * s
                Jp[r, c] = jp
                Jo[r, 8 + c] = -jp
        for a in range(5):
            co[m, a] = idx_intr[kk, a]
        for a in range(6):
            co[m, 5 + a] = idx_pose[i, a]
        rw0, rw1 = r_obs[m, 0] * s, r_obs[m, 1] * s
        for a in range(11):
            for c in range(3):
                Wm[m, a, c] = Jo[0, a] * Jp[0, c] + Jo[1, a] * Jp[1, c]
            ca = co[m, a]
            if ca < 0:
                continue
            gc[ca] += Jo[0, a] * rw0 + Jo[1, a] * rw1
            for b in range(11):
                cb = co[m, b]
                if cb >= 0:
                    U[ca, cb] += Jo[0, a] * Jo[0, b] + Jo[1, a] * Jo[1, b]
        for a in range(3):
            gp[p, a] += Jp[0, a] * rw0 + Jp[1, a] * rw1
            for b in range(3):
                V[p, a, b] += Jp[0, a] * Jp[0, b] + Jp[1, a] * Jp[1, b]
    return U, gc, V, gp, Wm, co


@njit(nogil=True, fastmath=True, cache=True)
def _damped_inverse(V, lam):
    """(V_p + lam diag(max(diag V_p, 1e-9)))^-1 for every 3x3 point block (adjugate formula)."""
    out = np.empty_like(V)
    for p in range(len(V)):
        a = V[p].copy()
        for k in range(3):
            a[k, k] += lam * max(a[k, k], 1e-9)
        c00 = a[1, 1] * a[2, 2] - a[1, 2] * a[2, 1]
        c01 = a[1, 2] * a[2, 0] - a[1, 0] * a[2, 2]
        c02 = a[1, 0] * a[2, 1] - a[1, 1] * a[2, 0]
        det = a[0, 0] * c00 + a[0, 1] * c01 + a[0, 2] * c02
        inv = 1.0 / det
        out[p, 0, 0], out[p, 1, 0], out[p, 2, 0] = c00 * inv, c01 * inv, c02 * inv
        out[p, 0, 1] = (a[0, 2] * a[2, 1] - a[0, 1] * a[2, 2]) * inv
        out[p, 0, 2] = (a[0, 1] * a[1, 2] - a[0, 2] * a[1, 1]) * inv
        out[p, 1, 1] = (a[0, 0] * a[2, 2] - a[0, 2] * a[2, 0]) * inv
        out[p, 1, 2] = (a[0, 2] * a[1, 0] - a[0, 0] * a[1, 2]) * inv
        out[p, 2, 1] = (a[0, 1] * a[2, 0] - a[0, 0] * a[2, 1]) * inv
        out[p, 2, 2] = (a[0, 0] * a[1, 1] - a[0, 1] * a[1, 0]) * inv
    return out


@njit(nogil=True, fastmath=True, cache=True)
def _reduced_rhs(Wm, co, obs_pt, Vinv, gp, gc):
    """b = gc - sum_m E_m^T Wm[m] Vinv_p g_p (right-hand side of the reduced camera system)."""
    b = gc.copy()
    for m in range(len(Wm)):
        p = obs_pt[m]
        q0 = Vinv[p, 0, 0] * gp[p, 0] + Vinv[p, 0, 1] * gp[p, 1] + Vinv[p, 0, 2] * gp[p, 2]
        q1 = Vinv[p, 1, 0] * gp[p, 0] + Vinv[p, 1, 1] * gp[p, 1] + Vinv[p, 1, 2] * gp[p, 2]
        q2 = Vinv[p, 2, 0] * gp[p, 0] + Vinv[p, 2, 1] * gp[p, 1] + Vinv[p, 2, 2] * gp[p, 2]
        for a in range(11):
            if co[m, a] >= 0:
                b[co[m, a]] -= Wm[m, a, 0] * q0 + Wm[m, a, 1] * q1 + Wm[m, a, 2] * q2
    return b


@njit(nogil=True, fastmath=True, cache=True)
def _point_step(Wm, co, obs_pt, Vinv, gp, dc):
    """dp_p = -Vinv_p (g_p + sum_m Wm[m]^T dc[cols of m]) (back-substitution)."""
    acc = gp.copy()
    for m in range(len(Wm)):
        p = obs_pt[m]
        for a in range(11):
            if co[m, a] >= 0:
                x = dc[co[m, a]]
                acc[p, 0] += Wm[m, a, 0] * x
                acc[p, 1] += Wm[m, a, 1] * x
                acc[p, 2] += Wm[m, a, 2] * x
    dp = np.empty_like(gp)
    for p in range(len(gp)):
        for k in range(3):
            dp[p, k] = -(Vinv[p, k, 0] * acc[p, 0] + Vinv[p, k, 1] * acc[p, 1] + Vinv[p, k, 2] * acc[p, 2])
    return dp


@njit(fastmath=True, cache=True)
def _schur_reduce(cols, Wm, Vinv, order, bounds, n_c):
    """sum_p W_p Vinv_p W_p^T, the points' share of the Schur complement, summed over pairs of
    observations of each point: W_p = sum_m E_m^T Wm[m], cols[m] the global camera columns of
    observation m (-1 = fixed). Same flops as the sparse product, without its bookkeeping."""
    S = np.zeros((n_c, n_c))
    k = cols.shape[1]
    for p in range(len(bounds) - 1):
        for a in range(bounds[p], bounds[p + 1]):
            ma = order[a]
            T = Wm[ma] @ Vinv[p]
            for b in range(a, bounds[p + 1]):
                mb = order[b]
                for i in range(k):
                    ci = cols[ma, i]
                    if ci < 0:
                        continue
                    for j in range(k):
                        cj = cols[mb, j]
                        if cj < 0:
                            continue
                        v = T[i, 0] * Wm[mb, j, 0] + T[i, 1] * Wm[mb, j, 1] + T[i, 2] * Wm[mb, j, 2]
                        S[ci, cj] += v
                        if b != a:
                            S[cj, ci] += v
    return S


def adjust(intr: np.ndarray, rvecs: np.ndarray, centers: np.ndarray, points: np.ndarray,
           obs_img: np.ndarray, obs_pt: np.ndarray, obs_xy: np.ndarray, img_model: np.ndarray, *,
           refine=("f", "k1", "k2"), fixed_images=(), gps=None, gps_sigma=None, intr_prior=None,
           point_prior=None, trusted=None, loss: str = "soft_l1", f_scale: float = 1.0, max_iter: int = 50,
           tol: float = 1e-6) -> dict:
    """Levenberg-Marquardt with the Schur complement (Triggs et al. 2000 §6; Hartley & Zisserman
    A6.3): points are eliminated per 3x3 block, the small dense camera system is solved directly.
    intr (K,5) per camera model; rvecs, centers (N,3); points (P,3); observations obs_img, obs_pt
    (M,), obs_xy (M,2) pixels; img_model (N,). gps (N,3) (NaN = none) + gps_sigma (N,3) add priors
    |C - gps| / sigma; intr_prior {name: (value (K,), sigma)}; point_prior (indices (G,), values (G,3),
    sigmas (G,3)) ties points to surveyed positions (ground control). Robust loss on observations:
    soft_l1 (pseudo-Huber) by iteratively reweighted least squares, scale f_scale pixels, except
    `trusted` (M,) observations (hand-placed GCP marks), which stay quadratic: their large initial
    residuals are what must pull the block into place, not outliers to ignore."""
    K, N, P, M = len(intr), len(rvecs), len(points), len(obs_img)
    free_img = np.ones(N, bool)
    free_img[list(fixed_images)] = False
    cols = [INTRINSICS.index(n) for n in refine]
    n_i = K * len(cols)
    idx_intr = np.full((K, 5), -1)
    idx_intr[:, cols] = np.arange(n_i).reshape(K, len(cols))
    idx_pose = np.full((N, 6), -1)
    idx_pose[free_img] = n_i + np.arange(6 * free_img.sum()).reshape(-1, 6)
    n_c = n_i + 6 * int(free_img.sum())
    has_gps = np.zeros(N, bool) if gps is None else (np.isfinite(gps).all(1) & free_img)
    g_idx = np.flatnonzero(has_gps)
    priors = list((intr_prior or {}).items())
    it, R, C, X = intr.astype(float).copy(), rotmat(rvecs), centers.astype(float).copy(), points.astype(float).copy()

    pp_idx, pp_val, pp_sig = point_prior if point_prior is not None else (np.zeros(0, int), np.zeros((0, 3)), np.ones((0, 3)))

    def residuals(it, R, C, X):
        r_obs = _reproject(it, img_model, obs_img, obs_pt, obs_xy, R, C, X)
        r_gps = (C[g_idx] - gps[g_idx]) / gps_sigma[g_idx] if len(g_idx) else np.zeros((0, 3))
        r_int = np.concatenate([(it[:, INTRINSICS.index(n)] - v) / sg for n, (v, sg) in priors]) if priors else np.zeros(0)
        return r_obs, r_gps, r_int

    def weights(r_obs, r_gps):  # IRLS weights rho'(z) and robust cost (scipy's soft_l1 convention)
        z = (r_obs ** 2).sum(1) / f_scale ** 2
        zg = (r_gps ** 2).sum(1) / 9.0  # GPS priors: pseudo-Huber at 3 sigma, so one bad fix cannot drag
        if loss == "linear":
            return np.ones(M), np.ones(len(zg)), 0.5 * f_scale ** 2 * z.sum() + 4.5 * zg.sum()
        rho = 2 * (np.sqrt(1 + z) - 1) * f_scale ** 2
        w = 1 / np.sqrt(1 + z)
        if trusted is not None:
            rho, w = np.where(trusted, z * f_scale ** 2, rho), np.where(trusted, 1.0, w)
        rhog = 2 * (np.sqrt(1 + zg) - 1) * 9.0
        return w, 1 / np.sqrt(1 + zg), 0.5 * (rho.sum() + rhog.sum())

    def cost(it, R, C, X):
        r_obs, r_gps, r_int = residuals(it, R, C, X)
        r_pp = (X[pp_idx] - pp_val) / pp_sig
        return weights(r_obs, r_gps)[2] + 0.5 * float((r_int ** 2).sum()) + 0.5 * float((r_pp ** 2).sum())

    order = np.argsort(obs_pt, kind="stable")  # observations grouped by point for block sums
    bounds = np.searchsorted(obs_pt[order], np.arange(P + 1))
    lam, current = 1e-3, cost(it, R, C, X)
    n_iter = 0
    for n_iter in range(1, max_iter + 1):
        r_obs, r_gps, r_int = residuals(it, R, C, X)
        w, wg, _ = weights(r_obs, r_gps)
        sw = np.sqrt(w)
        U, gc, V, gp, Wm, co = _linearize(it, img_model, obs_img, obs_pt, R, C, X, sw, r_obs, idx_intr, idx_pose, n_c, P)
        if len(g_idx):  # GPS priors: J = sqrt(w)/sigma on the center coordinates
            sg = np.sqrt(wg)[:, None] / gps_sigma[g_idx]
            c = idx_pose[g_idx, 3:].ravel()
            np.add.at(U, (c, c), sg.ravel() ** 2)
            np.add.at(gc, c, (sg * r_gps * np.sqrt(wg)[:, None]).ravel())
        n_r = 0
        for name, (_, sigma) in priors:  # intrinsics priors: J = 1/sigma
            c = idx_intr[:, INTRINSICS.index(name)]
            inv_s = np.broadcast_to(1 / np.asarray(sigma, float), (K,))
            np.add.at(U, (c[c >= 0], c[c >= 0]), inv_s[c >= 0] ** 2)
            np.add.at(gc, c[c >= 0], (inv_s * r_int[n_r:n_r + K])[c >= 0])
            n_r += K
        if len(pp_idx):  # ground control: J = diag(1/sigma) on the point, residual (X - surveyed)/sigma
            V[pp_idx] += np.eye(3) * (1 / pp_sig ** 2)[:, :, None]
            gp[pp_idx] += (X[pp_idx] - pp_val) / pp_sig ** 2
        improved = False
        for _ in range(10):
            Vinv = _damped_inverse(V, lam)
            S = U + lam * np.diag(np.maximum(np.diag(U), 1e-9)) - _schur_reduce(co, Wm, Vinv, order, bounds, n_c)
            b = _reduced_rhs(Wm, co, obs_pt, Vinv, gp, gc)
            try:
                dc = -np.linalg.solve(S, b)
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            dp = _point_step(Wm, co, obs_pt, Vinv, gp, dc)
            it2 = it.copy()
            it2[:, cols] += dc[:n_i].reshape(K, len(cols))
            dpose = np.zeros((N, 6))
            dpose[free_img] = dc[n_i:].reshape(-1, 6)
            R2, C2, X2 = rotmat(dpose[:, :3]) @ R, C + dpose[:, 3:], X + dp
            new = cost(it2, R2, C2, X2)
            if new < current:
                done = (current - new) < tol * current
                it, R, C, X, current, improved = it2, R2, C2, X2, new, True
                lam = max(lam / 10, 1e-12)
                break
            lam *= 10
        if not improved or done:
            break
    return {"intr": it, "rvecs": rotvec(R), "centers": C, "points": X, "cost": float(current), "iterations": n_iter}


def reprojection_errors(intr, rvecs, centers, points, obs_img, obs_pt, obs_xy, img_model) -> np.ndarray:
    p = project(intr[img_model[obs_img]], rotmat(rvecs)[obs_img], centers[obs_img], points[obs_pt])
    return np.linalg.norm(p - obs_xy, axis=1)


# --------------------------------------------------------------------------------------------
# Stage 5 — global bundle with self-calibration, GPS georeferencing, exports.


def similarity(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """s, R, t minimizing |dst - (s R src + t)|^2 (Umeyama 1991)."""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    U, S, Vt = np.linalg.svd(b.T @ a / len(src))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = float(np.trace(np.diag(S) @ D) / (a ** 2).sum(1).mean())
    return s, R, md - s * R @ ms


def robust_similarity(src, dst, iters: int = 5):
    """Umeyama with iterative rejection of points beyond 3x the median residual (bad GPS fixes)."""
    keep = np.ones(len(src), bool)
    for _ in range(iters):
        s, R, t = similarity(src[keep], dst[keep])
        res = np.linalg.norm(dst - (s * src @ R.T + t), axis=1)
        new = res <= max(3 * np.median(res[keep]), 1e-9)
        if new.sum() < 3 or (new == keep).all():
            break
        keep = new
    return s, R, t, keep


def transform(model, s, R, t) -> None:
    """Apply X' = s R X + t to a model in place (rotations: R_cam' = R_cam R^T)."""
    model.X = s * model.X @ R.T + t
    model.C = s * model.C @ R.T + t
    model.R = model.R @ R.T


def _gcp_frame(crs, points) -> tuple[list, int]:
    """Photos without GPS: the ground control defines the frame (ENU origin at its centroid; its own
    projected CRS for the products, else the UTM zone)."""
    from pyproj import Transformer
    from . import geo
    xyz = np.array([p["xyz"] for p in points], float)
    lon, lat = Transformer.from_crs(crs, 4326, always_xy=True).transform(xyz[:, 0], xyz[:, 1])
    epsg = crs.to_epsg() if crs.is_projected and crs.to_epsg() else geo.utm_epsg(float(lat.mean()), float(lon.mean()))
    return [float(lat.mean()), float(lon.mean()), float(xyz[:, 2].mean())], int(epsg)


def _ground_control(folder, origin, model, names, gcp_sigma, max_px: float = 5.0):
    """Surveyed points from <project>/gcp_list.txt, located with the current cameras. A point marked
    in 2+ photos whose marks disagree (its triangulation reprojects > max_px from a mark) is
    'inconsistent': a mislabeled mark, left out of the adjustment and reported."""
    from . import gcp
    crs, points = gcp.parse(folder / "gcp_list.txt")
    surveyed = gcp.to_enu(crs, points, origin)
    img, pt, xy = gcp.observations(points, names, model)
    located, ok = gcp.locate(model, img, pt, xy, len(points))
    bad = np.zeros(len(points), bool)
    if len(img):
        px = project(model.intr[model.img_model[img]], model.R[img], model.C[img], np.nan_to_num(located[pt]))
        far = ~(np.linalg.norm(px - xy, axis=1) <= max_px) & ok[pt]
        bad[pt[far]] = True
    check = np.array([p["check"] for p in points])
    return {"points": points, "surveyed": surveyed, "img": img, "pt": pt, "xy": xy, "located": located,
            "ok": ok & ~bad, "inconsistent": bad, "check": check, "sigma": np.asarray(gcp_sigma, float)}


def _gcp_report(model, gc) -> dict:
    """RMSE from points re-triangulated with the final cameras (2+ observations); every point also
    gets the mean reprojection error of its surveyed position (catches badly placed marks)."""
    from . import gcp
    located, ok = gcp.locate(model, gc["img"], gc["pt"], gc["xy"], len(gc["points"]))
    d = located - gc["surveyed"]
    i, k = gc["img"], gc["pt"]
    px = project(model.intr[model.img_model[i]], model.R[i], model.C[i], gc["surveyed"][k]) if len(i) else np.zeros((0, 2))
    err = np.linalg.norm(px - gc["xy"], axis=1)
    ok &= ~gc["inconsistent"]
    pts = [{"name": p["name"], "type": "check" if c else "control", "observations": int((k == n).sum()),
            "residual_m": np.round(d[n], 4).tolist() if ok[n] else None,
            "reproj_px": round(float(err[k == n].mean()), 2) if (k == n).any() else None,
            "inconsistent_marks": bool(gc["inconsistent"][n])}
           for n, (p, c) in enumerate(zip(gc["points"], gc["check"]))]
    return {"control": gcp.rmse(d[ok & ~gc["check"]]), "check": gcp.rmse(d[ok & gc["check"]]), "points": pts,
            "inconsistent": [p["name"] for p, b in zip(gc["points"], gc["inconsistent"]) if b]}


def run(project, max_err_px: float = 4.0, refine=("f", "cx", "cy", "k1", "k2"),
        gcp_sigma=(0.02, 0.02, 0.03)) -> dict:
    """Stage 5: georeference with GPS (similarity + GPS priors) and, when <project>/gcp_list.txt
    exists, ground control points (similarity + surveyed-position priors; they alone georeference
    photos without GPS); self-calibrate; export."""
    import time
    from pathlib import Path

    from . import gcp, geo, ply, sfm
    from .project import check, read_json, write_stage
    started = time.time()
    project = Path(project)
    data = read_json(project / "images.json")
    model = sfm.load_model(project)
    names = [im["name"] for im in data["images"]]
    origin, epsg = data["origin"], data["epsg"]
    gps = np.array([im["enu"] if im["enu"] else [np.nan] * 3 for im in data["images"]], float)
    sigma = np.array([[im["gps_sigma"][0]] * 2 + [im["gps_sigma"][1]] if im["gps_sigma"] else [1.0] * 3
                      for im in data["images"]], float)
    reg = np.flatnonzero(model.reg & np.isfinite(gps).all(1))
    georef = len(reg) >= 3 and np.linalg.svd(gps[reg] - gps[reg].mean(0), compute_uv=False)[1] > 1.0
    by_gps = bool(georef)
    first = int(np.flatnonzero(model.reg)[0])
    if georef:
        s, R, t, inl = robust_similarity(model.C[reg], gps[reg])
        transform(model, s, R, t)
    extra, gc = None, None
    if (project / "gcp_list.txt").exists():
        if origin is None:  # no photo GPS: the ground control defines the frame
            origin, epsg = _gcp_frame(*gcp.parse(project / "gcp_list.txt"))
        gc = _ground_control(project, origin, model, names, gcp_sigma)
        located = gc["ok"] & ~gc["check"]
        if located.sum() >= 3:  # surveyed control beats consumer GPS: re-anchor, keep GPS only as a weak prior
            s, R, t, _ = robust_similarity(gc["located"][located], gc["surveyed"][located])
            transform(model, s, R, t)
            sigma, georef = sigma * 10, True
        n_obs = np.bincount(gc["pt"], minlength=len(gc["points"]))
        seen = ~gc["check"] & ~gc["inconsistent"] & (n_obs >= 1)
        if georef and seen.any():
            again, ok = gcp.locate(model, gc["img"], gc["pt"], gc["xy"], len(gc["points"]))
            start = np.where(ok[:, None], again, gc["surveyed"])  # points seen once start at their surveyed spot
            ids = np.flatnonzero(seen)
            remap = np.full(len(gc["points"]), -1)
            remap[ids] = np.arange(len(ids))
            sel = seen[gc["pt"]]
            # marks verified by a second photo pull at full weight; a lone mark keeps the robust loss
            extra = {"X": start[ids], "img": gc["img"][sel], "pt": remap[gc["pt"][sel]], "xy": gc["xy"][sel],
                     "prior": gc["surveyed"][ids], "sigma": np.tile(gc["sigma"], (len(ids), 1)),
                     "trusted": (n_obs >= 2)[gc["pt"][sel]]}
    use_gps = by_gps
    prior = {n: (model.intr[:, i], 0.02 * 2 * model.intr[:, i]) for n, i in (("cx", 1), ("cy", 2))}  # ±2 % of size
    for iters in (100, 50, 30):
        model.adjust(refine=refine, fixed=() if georef else [first], max_iter=iters,
                     gps=gps if use_gps else None, gps_sigma=sigma, intr_prior=prior, extra=extra)
        model.filter(max_err_px)
        if iters != 30:
            model.triangulate(max_err_px)
    sfm.save_model(project, model, data, frame="enu" if georef else "local", origin=origin, epsg=epsg)
    metrics, checks = sfm.summary(model, names, max_reproj_px=1.0)  # the final model must stay under 1 px
    sparse = project / "sparse"
    X, rgb = model.X[model.tri], model.rgb[model.tri]
    if by_gps:
        res = model.C[reg] - gps[reg]
        metrics["gps_rmse_m"] = {"horizontal": round(float(np.sqrt((res[:, :2] ** 2).sum(1).mean())), 3),
                                 "vertical": round(float(np.sqrt((res[:, 2] ** 2).mean())), 3)}
    if georef:
        X = geo.enu_to_crs(origin, X, epsg)
    ply.write_ply(sparse / "sparse.ply", X, rgb, comments=[f"crs EPSG:{epsg}" if georef else "crs local"])
    export_colmap(model, data, sparse / "colmap")
    metrics["georeferenced"] = bool(georef)
    metrics["georeference"] = "gcp" if georef and gc is not None and not by_gps else "gps+gcp" if gc is not None \
        and extra is not None else "gps" if by_gps else "none"
    checks.append(check("georeferenced", bool(georef), True, bool(georef),
                        "no GPS on the photos and fewer than 3 usable GCPs: output stays in a local frame"))
    if gc is not None:
        metrics["gcp"] = _gcp_report(model, gc)
        allreg = np.flatnonzero(model.reg)
        gsd = float(np.median(model.C[allreg, 2] - np.median(model.X[model.tri, 2])) / np.median(model.intr[:, 0]))
        key = "check" if metrics["gcp"]["check"]["count"] else "control"
        total = metrics["gcp"][key].get("total")
        if total is not None:
            checks.append(check(f"gcp_{key}_rmse_m", total, round(3 * gsd, 3), total < 3 * gsd,
                                "GCP residuals above 3x GSD: check GCP coordinates, CRS, vertical datum and pixel marks"))
        else:  # every GCP seen in one photo only: no 3D residual, judge by reprojection of the surveyed points
            reproj = [p_["reproj_px"] for p_ in metrics["gcp"]["points"] if p_["reproj_px"] is not None]
            med = round(float(np.median(reproj)), 2) if reproj else None
            checks.append(check("gcp_reproj_px", med, 3.0, med is not None and med < 3.0,
                                "GCP marks disagree with the photos (wrong image, pixel or coordinates); mark each "
                                "GCP in 3+ photos to get a 3D RMSE"))
    return write_stage(project, "bundle", started, metrics, checks)


def export_colmap(model, data: dict, folder) -> None:
    """COLMAP text model (cameras/images/points3D.txt), RADIAL camera. COLMAP puts pixel centers at
    +0.5 (OpenCV at integers), so principal points and keypoints shift by half a pixel."""
    folder.mkdir(parents=True, exist_ok=True)
    cams = list(data["cameras"].values())
    with open(folder / "cameras.txt", "w") as f:
        f.write("# CAMERA_ID MODEL WIDTH HEIGHT PARAMS[]\n")
        for k, (c, (fl, cx, cy, k1, k2)) in enumerate(zip(cams, model.intr)):
            f.write(f"{k + 1} RADIAL {c['width']} {c['height']} {fl:.17g} {cx + 0.5:.17g} {cy + 0.5:.17g} {k1:.17g} {k2:.17g}\n")
    s = model.used()
    img, trk = model.t["img"][s], model.t["track"][s]
    order = np.lexsort((trk, img))
    s, img, trk = s[order], img[order], trk[order]
    idx2d = np.arange(len(s)) - np.searchsorted(img, img, side="left")  # POINT2D_IDX within its image
    quat = Rotation.from_matrix(model.R).as_quat()  # x, y, z, w
    with open(folder / "images.txt", "w") as f:
        f.write("# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME\n# POINTS2D[] as (X Y POINT3D_ID)\n")
        for i in np.flatnonzero(model.reg):
            q, t = quat[i], -model.R[i] @ model.C[i]
            f.write(f"{i + 1} {q[3]:.17g} {q[0]:.17g} {q[1]:.17g} {q[2]:.17g} {t[0]:.17g} {t[1]:.17g} {t[2]:.17g} "
                    f"{model.img_model[i] + 1} {data['images'][i]['name']}\n")
            sel = img == i
            f.write(" ".join(f"{x + 0.5:.3f} {y + 0.5:.3f} {p + 1}" for (x, y), p in zip(model.xy[s[sel]], trk[sel])) + "\n")
    err = model.errors(s)
    with open(folder / "points3D.txt", "w") as f:
        f.write("# POINT3D_ID X Y Z R G B ERROR TRACK[] as (IMAGE_ID POINT2D_IDX)\n")
        by_pt = np.lexsort((img, trk))
        bounds = np.flatnonzero(np.diff(trk[by_pt])) + 1
        for grp in np.split(by_pt, bounds):
            p = trk[grp[0]]
            x, y, z = model.X[p]
            r, g, b = model.rgb[p]
            f.write(f"{p + 1} {x:.17g} {y:.17g} {z:.17g} {r} {g} {b} {err[grp].mean():.4f} "
                    + " ".join(f"{img[o] + 1} {idx2d[o]}" for o in grp) + "\n")
