import numpy as np
import pytest
import synthetic
from conftest import assert_schema

from nadir import dense, dense_gpu, geo, ply
from nadir.project import read_json


def _views():
    size, f = (320, 240), 280.0
    tex = synthetic.texture(1024, seed=2)
    cams = [(synthetic.look_down(0, (1, -1)), np.array([0.0, 0, 55])),
            (synthetic.look_down(3, (-1, 1)), np.array([16.0, 2, 55])),
            (synthetic.look_down(-2, (0, 1)), np.array([-15.0, -3, 56])),
            (synthetic.look_down(180, (1, 0)), np.array([1.0, 18, 54]))]
    gray = [synthetic.render(tex, R, C, f, size).mean(-1).astype(np.float32) / 255 for R, C in cams]
    K = np.array([f, (size[0] - 1) / 2, (size[1] - 1) / 2])
    (R0, C0), rel = cams[0], [(R @ cams[0][0].T, R @ (cams[0][1] - C)) for R, C in cams[1:]]
    # true depth by casting each pixel's ray onto the analytic terrain
    u, v = np.meshgrid(np.arange(size[0], dtype=float), np.arange(size[1], dtype=float))
    d = np.stack([(u - K[1]) / f, (v - K[2]) / f, np.ones_like(u)], -1) @ R0
    z = np.zeros(u.shape)
    for _ in range(40):
        lam = (C0[2] - z) / -d[..., 2]
        z = synthetic.height(C0[0] + lam * d[..., 0], C0[1] + lam * d[..., 1])
    truth = ((lam[..., None] * d) @ R0.T)[..., 2]
    args = (gray[0], np.stack(gray[1:]), K, np.tile(K, (3, 1)), np.stack([a for a, _ in rel]),
            np.stack([b for _, b in rel]), truth.min() * 0.7, truth.max() * 1.3)
    return args, truth


def test_patchmatch_recovers_true_depth():
    args, truth = _views()
    depth, normal, cost = dense.patchmatch(*args)
    ok = cost < 0.5
    assert ok.mean() > 0.6  # borders are seen by fewer than 2 of the 3 sources
    assert np.median(np.abs(depth - truth)[ok] / truth[ok]) < 0.002


@pytest.mark.skipif(not dense_gpu.available(), reason="no WebGPU adapter")
def test_gpu_patchmatch_matches_cpu_accuracy():
    args, truth = _views()
    depth, normal, cost = dense_gpu.patchmatch(*args)
    ok = cost < 0.5
    assert ok.mean() > 0.6
    assert np.median(np.abs(depth - truth)[ok] / truth[ok]) < 0.002
    d_cpu, _, c_cpu = dense.patchmatch(*args)
    both = ok & (c_cpu < 0.5)
    assert np.median(np.abs(depth - d_cpu)[both] / d_cpu[both]) < 0.001


def test_dense_cloud_lies_on_the_true_surface(reconstructed):
    project, truth, _ = reconstructed
    report = dense.run(project, max_size=800, sources=5)
    assert_schema(report)
    data = read_json(project / "images.json")
    v = ply.read_ply(project / "dense.ply")
    xyz = np.column_stack([v["x"], v["y"], v["z"]])
    enu = geo.crs_to_enu(synthetic.ORIGIN, xyz, data["epsg"])  # back to the scene's own frame
    dz = enu[:, 2] - synthetic.height(enu[:, 0], enu[:, 1])
    assert len(xyz) > 100_000
    assert np.median(np.abs(dz)) < 0.05 and np.percentile(np.abs(dz), 90) < 0.20  # GSD here is ~8 cm
    # coverage: the 3 x 4 photo block is ~ 54 x 44 m around the origin
    inner = (np.abs(enu[:, 0]) < 25) & (np.abs(enu[:, 1]) < 18)
    cells = np.unique(np.floor(enu[inner, :2]).astype(int), axis=0)
    assert len(cells) > 0.9 * 50 * 36


def test_depth_maps_are_recomputed_when_cameras_change(processed, monkeypatch):
    project = processed[0]
    calls = []
    real = dense.patchmatch
    monkeypatch.setattr(dense, "dense_gpu", None, raising=False)
    monkeypatch.setattr(dense, "patchmatch", lambda *a, **k: calls.append(1) or real(*a, **k))
    dense.run(project, max_size=800, sources=5, device="cpu")
    assert not calls  # same cameras and settings: every map reused
    from nadir import sfm
    model = sfm.load_model(project)
    model.C[model.reg] += [0.0, 0.0, 0.01]  # the bundle moved the cameras (e.g. after add_gcp)
    sfm.save_model(project, model, read_json(project / "images.json"), frame="enu")
    try:
        dense.run(project, max_size=800, sources=5, device="cpu")
        assert len(calls) == int(model.reg.sum())  # every map recomputed for the new cameras
    finally:
        model.C[model.reg] -= [0.0, 0.0, 0.01]
        sfm.save_model(project, model, read_json(project / "images.json"), frame="enu")
        dense.run(project, max_size=800, sources=5)
