import cv2
import numpy as np
import rasterio
import synthetic
from conftest import assert_schema

from nadir import dem, dense, geo, ortho
from nadir.project import read_json


def test_ortho_matches_true_texture_in_place(reconstructed):
    project, truth, _ = reconstructed
    if not (project / "dsm.tif").exists():
        if not (project / "dense.ply").exists():
            dense.run(project, max_size=800, sources=5)
        dem.run(project)
    report = ortho.run(project, resolution=0.1)
    assert_schema(report)
    data = read_json(project / "images.json")
    with rasterio.open(project / "ortho.tif") as src:
        assert src.crs.to_epsg() == data["epsg"] and src.count == 4
        win = rasterio.windows.from_bounds(*_box(data, -15, -10, 15, 10), transform=src.transform)
        a = src.read(window=win.round_offsets().round_lengths())
        t = src.window_transform(win.round_offsets().round_lengths())
    assert (a[3] == 255).all()  # center of the block fully covered
    # the texture the scene was rendered from, sampled at the same ortho cell centers
    rows, cols = np.mgrid[0:a.shape[1], 0:a.shape[2]]
    x, y = rasterio.transform.xy(t, rows.ravel(), cols.ravel())
    enu = geo.crs_to_enu(synthetic.ORIGIN, np.column_stack([x, y, np.zeros(len(x))]), data["epsg"])
    tex = synthetic.texture(seed=4)
    n = tex.shape[0]
    mx = ((enu[:, 0] + synthetic.EXTENT / 2) / synthetic.EXTENT * n - 0.5).reshape(rows.shape).astype(np.float32)
    my = ((synthetic.EXTENT / 2 - enu[:, 1]) / synthetic.EXTENT * n - 0.5).reshape(rows.shape).astype(np.float32)
    k = 2 * int(0.1 / (synthetic.EXTENT / n)) + 1  # blur the texture to ~the ortho cell size
    expected = cv2.remap(cv2.GaussianBlur(tex, (k, k), 0), mx, my, cv2.INTER_LINEAR)
    got = np.moveaxis(a[:3], 0, -1)[..., ::-1]  # RGB -> BGR like the texture
    g1 = cv2.cvtColor(got, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g2 = cv2.cvtColor(expected, cv2.COLOR_BGR2GRAY).astype(np.float32)
    assert np.corrcoef(g1.ravel(), g2.ravel())[0, 1] > 0.9
    (dx, dy), _ = cv2.phaseCorrelate(g1, g2)
    assert np.hypot(dx, dy) < 0.5  # geolocated to better than half a 10 cm cell (measured: 0.18)


def _box(data, e0, n0, e1, n1):
    """UTM bounds of an ENU box (scene frame)."""
    corners = geo.enu_to_crs(synthetic.ORIGIN, np.array([[e0, n0, 0], [e1, n1, 0]], float), data["epsg"])
    return corners[0, 0], corners[0, 1], corners[1, 0], corners[1, 1]


def test_projection_kernel_matches_the_camera_model():
    from types import SimpleNamespace
    from nadir import bundle, ortho
    rng = np.random.default_rng(1)
    R = np.diag([1.0, -1.0, -1.0]) @ bundle.rotmat(rng.normal(0, 0.1, 3))[0]  # looking down
    C = np.array([1.0, -2.0, 80.0])
    intr = np.array([[3000.0, 2000.0, 1500.0, -0.02, 0.01]])
    model = SimpleNamespace(R=R[None], C=C[None], intr=intr, img_model=np.array([0]))
    enu = np.column_stack([rng.uniform(-60, 60, (500, 2)), rng.uniform(-5, 5, 500)])
    px, ok, r2 = ortho.to_image(model, 0, enu, (4000, 3000))
    xc = (enu - C) @ R.T
    xn = xc[:, :2] / xc[:, 2:]
    ref = intr[0, 0] * bundle.distort(xn, -0.02, 0.01) + intr[0, 1:3]
    inb = (ref >= 0).all(1) & (ref[:, 0] <= 3999) & (ref[:, 1] <= 2999)
    assert np.allclose(px, ref, atol=1e-4) and np.array_equal(ok, inb) and np.allclose(r2, (xn ** 2).sum(1))
