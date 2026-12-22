import cv2
import numpy as np
import pytest
import synthetic

from nadir import features, match_gpu, matching


def _corner_error(H_est, H, w, h):
    c = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])[None]
    return np.abs(cv2.perspectiveTransform(c, H_est) - cv2.perspectiveTransform(c, H)).max()


def test_sift_matches_recover_known_homography(tmp_path):
    w, h = 800, 600
    img = synthetic.texture(1024, seed=3)[:h, :w]
    H = cv2.getRotationMatrix2D((w / 2, h / 2), 25, 0.9)
    H = np.vstack([H, [0, 0, 1]]) @ np.array([[1, 0, 30], [0, 1, -20], [0, 0, 1.0]])
    cv2.imwrite(str(tmp_path / "a.png"), img)
    cv2.imwrite(str(tmp_path / "b.png"), cv2.warpPerspective(img, H, (w, h)))
    for max_size, tol in [(2048, 0.5), (400, 1.5)]:  # downscaled detection must map back to full-res pixels
        fa, fb = features.extract(tmp_path / "a.png", max_size), features.extract(tmp_path / "b.png", max_size)
        m = matching.match_descriptors(matching.root_sift(fa["desc"]), matching.root_sift(fb["desc"]))
        _, inl = matching.verify(fa["xy"][m[:, 0]], fb["xy"][m[:, 1]], 2.0)
        assert inl.sum() > 100
        H_est, _ = cv2.findHomography(fa["xy"][m[inl, 0]], fb["xy"][m[inl, 1]], cv2.RANSAC, 1.0)
        assert _corner_error(H_est, H, w, h) < tol, max_size


def test_ransac_fundamental_rejects_outliers():
    rng = np.random.default_rng(0)
    X = rng.uniform([-30, -30, -8], [30, 30, 8], (600, 3))
    K = np.array([[700, 0, 400], [0, 700, 300], [0, 0, 1.0]])
    poses = [(synthetic.look_down(0, (1, -2)), np.array([0, 0, 60.0])),
             (synthetic.look_down(4, (-2, 1)), np.array([15, 3, 61.0]))]
    xs = []
    for R, C in poses:
        p = (X - C) @ R.T @ K.T
        xs.append(p[:, :2] / p[:, 2:] + rng.normal(0, 0.3, (len(X), 2)))
    outlier = rng.random(len(X)) < 0.3
    xs[1][outlier] = rng.uniform([0, 0], [800, 600], (outlier.sum(), 2))
    _, inl = matching.verify(xs[0], xs[1], 2.0)
    assert (inl & ~outlier).sum() / inl.sum() > 0.97  # precision (a few outliers land near epipolar lines)
    assert (inl & ~outlier).sum() / (~outlier).sum() > 0.97  # recall


def test_candidate_pairs_gps_neighbors_and_no_gps():
    grid = [{"enu": [x * 10.0, y * 10.0, 50.0]} for y in range(4) for x in range(5)]
    pairs = set(matching.candidate_pairs(grid, neighbors=4))
    assert {(0, 1), (0, 5), (0, 6), (6, 7), (6, 11)} <= pairs  # corner's 4 nearest include the 14 m diagonal
    assert (0, 19) not in pairs and (0, 12) not in pairs  # far photos are not tried
    grid.append({"enu": None})
    pairs = set(matching.candidate_pairs(grid, neighbors=4))
    assert all((i, 20) in pairs for i in range(20))  # no GPS: try everything


def test_grid_select_spreads_features():
    rng = np.random.default_rng(0)
    xy = rng.uniform([0, 0], [800, 600], (5000, 2))
    response = np.where(xy[:, 0] < 200, 10.0, 1.0) + rng.random(5000)  # strong corner region, weak elsewhere
    keep = features.grid_select(xy, response, (600, 800), n=800, cells=48)
    assert len(keep) <= 800
    assert (xy[keep, 0] >= 200).mean() > 0.6  # plain top-800 by response would all sit at x < 200


@pytest.mark.skipif(not match_gpu.available(), reason="no GPU adapter")
def test_gpu_matcher_gives_the_same_matches_as_opencv_brute_force():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 256, (3000, 128))
    noisy = a[rng.permutation(3000)[:2000]] + rng.integers(-8, 9, (2000, 128))  # same features, other photo
    b = np.vstack([np.clip(noisy, 0, 255), rng.integers(0, 256, (1500, 128))])  # plus unrelated ones
    da, db = matching.root_sift(a.astype(np.uint8)), matching.root_sift(b.astype(np.uint8))
    want = matching.match_descriptors(da, db)
    got = match_gpu.Matcher([da, db]).match(0, 1)
    assert len(want) > 1500 and set(map(tuple, got.tolist())) == set(map(tuple, want.tolist()))
    sub = np.array([5, 17, 2999], np.uint32)  # a subset of query rows, as the mutual check uses
    nn, d1, d2 = match_gpu.Matcher([da, db]).knn2(0, 1, sub)
    dist = np.linalg.norm(da[sub, None] - db[None], axis=2)
    assert (nn == dist.argmin(1)).all() and np.allclose(d1, np.sort(dist, 1)[:, 0], atol=1e-4)
    assert np.allclose(d2, np.sort(dist, 1)[:, 1], atol=1e-4)


def test_memory_is_known_and_positive():
    from nadir import features
    assert 2 ** 28 < features.memory_bytes() < 2 ** 50
