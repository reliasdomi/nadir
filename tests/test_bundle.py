import numpy as np
import synthetic

from nadir import bundle


def make_problem(seed=0, noise=0.0, n_pts=400):
    """Grid of nadir cameras over hilly ground; true intrinsics with radial distortion."""
    rng = np.random.default_rng(seed)
    intr = np.array([[1200.0, 640.0, 480.0, -0.08, 0.02]])
    C = np.array([[x, y, 60.0 + rng.normal(0, 1)] for y in (-15, 0, 15) for x in (-20, -5, 10, 25)])
    R = np.stack([synthetic.look_down(rng.normal(0, 5), rng.normal(0, 2, 2)) for _ in C])
    X = rng.uniform([-35, -25, 0], [40, 25, 0], (n_pts, 3))
    X[:, 2] = synthetic.height(X[:, 0], X[:, 1])
    img, pt = np.meshgrid(np.arange(len(C)), np.arange(n_pts), indexing="ij")
    img, pt = img.ravel(), pt.ravel()
    xy = bundle.project(intr[np.zeros(len(img), int)], R[img], C[img], X[pt])
    keep = ((xy > [0, 0]) & (xy < [1279, 959])).all(1)
    img, pt, xy = img[keep], pt[keep], xy[keep] + rng.normal(0, noise, (keep.sum(), 2))
    return intr, R, C, X, img, pt, xy


def test_intrinsics_jacobian_matches_finite_differences():
    intr, R, C, X, img, pt, xy = make_problem(n_pts=30)
    m = np.zeros(len(img), int)
    _, J_intr, J_xc = bundle.project(intr[m], R[img], C[img], X[pt], jac=True)
    eps = 1e-6
    for k in range(5):
        d = np.zeros(5)
        d[k] = eps * max(1, abs(intr[0, k]))
        num = (bundle.project(intr[m] + d, R[img], C[img], X[pt]) - bundle.project(intr[m] - d, R[img], C[img], X[pt])) / (2 * d[k])
        assert np.abs(J_intr[:, :, k] - num).max() < 1e-4
    for k in range(3):  # d(pixel)/d(point) = J_xc R
        d = np.zeros(3)
        d[k] = 1e-5
        num = (bundle.project(intr[m], R[img], C[img], X[pt] + d) - bundle.project(intr[m], R[img], C[img], X[pt] - d)) / 2e-5
        assert np.abs((J_xc @ R[img])[:, :, k] - num).max() < 1e-3


def test_bundle_recovers_calibration_and_structure():
    intr, R, C, X, img, pt, xy = make_problem(noise=0.0)
    rng = np.random.default_rng(1)
    start = intr * [1.05, 1, 1, 0, 0]  # 5 % focal error, no distortion
    w0 = bundle.rotvec(R) + rng.normal(0, 0.01, (len(R), 3))
    C0 = C + rng.normal(0, 0.5, C.shape)
    X0 = X + rng.normal(0, 0.5, X.shape)
    out = bundle.adjust(start, w0, C0, X0, img, pt, xy, np.zeros(len(C), int), gps=C, gps_sigma=np.full(C.shape, 0.01),
                        loss="linear", max_iter=200)
    err = bundle.reprojection_errors(out["intr"], out["rvecs"], out["centers"], out["points"], img, pt, xy,
                                     np.zeros(len(C), int))
    assert err.mean() < 1e-3
    assert abs(out["intr"][0, 0] / intr[0, 0] - 1) < 1e-4
    assert np.abs(out["intr"][0, 3:] - intr[0, 3:]).max() < 1e-3
    assert np.abs(out["points"] - X).max() < 1e-2


def test_schur_reduce_matches_the_dense_product():
    rng = np.random.default_rng(0)
    M, P, n_c = 40, 12, 9
    obs_pt = np.sort(rng.integers(0, P, M))
    cols = rng.integers(-1, n_c, (M, 4))  # -1 = fixed parameter, repeats = shared intrinsics
    Wm = rng.normal(size=(M, 4, 3))
    A = rng.normal(size=(P, 3, 3))
    Vinv = A @ A.transpose(0, 2, 1)
    W = np.zeros((n_c + 1, 3 * P))  # dense W, last row collects the fixed columns
    for m in range(M):
        for i in range(4):
            W[cols[m, i], 3 * obs_pt[m]:3 * obs_pt[m] + 3] += Wm[m, i]
    W = W[:n_c]
    Vb = np.zeros((3 * P, 3 * P))
    for p in range(P):
        Vb[3 * p:3 * p + 3, 3 * p:3 * p + 3] = Vinv[p]
    bounds = np.searchsorted(obs_pt, np.arange(P + 1))
    S = bundle._schur_reduce(cols, Wm, Vinv, np.arange(M), bounds, n_c)
    assert np.allclose(S, W @ Vb @ W.T)


def test_normal_equations_match_finite_differences():
    """_linearize's U, gc, V, gp, W equal J^T J, J^T r, ... of a numerical Jacobian."""
    rng = np.random.default_rng(3)
    N, P = 3, 6
    intr = np.array([[1000.0, 500.0, 400.0, -0.05, 0.01]])
    R = bundle.rotmat(rng.normal(0, 0.05, (N, 3))) * np.array([1, -1, -1])[:, None]  # looking down
    C = np.column_stack([rng.uniform(-5, 5, (N, 2)), np.full(N, 50.0)])
    X = np.column_stack([rng.uniform(-10, 10, (P, 2)), rng.uniform(-1, 1, P)])
    obs_img, obs_pt = np.repeat(np.arange(N), P), np.tile(np.arange(P), N)
    img_model = np.zeros(N, np.int64)
    xy = bundle.project(intr[img_model[obs_img]], R[obs_img], C[obs_img], X[obs_pt]) + rng.normal(0, 2, (N * P, 2))
    idx_intr = np.array([[0, -1, -1, 1, 2]])
    idx_pose = np.vstack([np.full(6, -1), 3 + np.arange(12).reshape(2, 6)])  # camera 0 fixed
    n_c = 15
    sw = rng.uniform(0.5, 1.0, N * P)

    def res(theta, Xp):
        it = intr.copy()
        it[0, [0, 3, 4]] += theta[:3]
        d = np.zeros((N, 6))
        d[1:] = theta[3:].reshape(2, 6)
        r = bundle._reproject(it, img_model, obs_img, obs_pt, xy, bundle.rotmat(d[:, :3]) @ R, C + d[:, 3:], Xp)
        return (r * sw[:, None]).ravel()

    r0 = res(np.zeros(n_c), X)
    eps = 1e-6
    Jc = np.column_stack([(res(e * eps, X) - res(-e * eps, X)) / (2 * eps) for e in np.eye(n_c)])
    U, gc, V, gp, W, co = bundle._linearize(intr, img_model, obs_img, obs_pt, R, C, X, sw,
                                            bundle._reproject(intr, img_model, obs_img, obs_pt, xy, R, C, X),
                                            idx_intr, idx_pose, n_c, P)
    assert np.allclose(U, Jc.T @ Jc, rtol=1e-5, atol=1e-6 * abs(U).max())
    assert np.allclose(gc, Jc.T @ r0, rtol=1e-5, atol=1e-6 * abs(gc).max())
    p = 2
    Jp = np.column_stack([(res(np.zeros(n_c), X + np.outer(np.arange(P) == p, e) * eps)
                           - res(np.zeros(n_c), X - np.outer(np.arange(P) == p, e) * eps)) / (2 * eps) for e in np.eye(3)])
    assert np.allclose(V[p], Jp.T @ Jp, rtol=1e-5) and np.allclose(gp[p], Jp.T @ r0, rtol=1e-5)
