import shutil

import numpy as np
import synthetic
from conftest import K_TRUE, assert_schema

from nadir import bundle, features, geo, ingest, matching, sfm
from nadir.project import read_json

def test_incremental_registers_everything(reconstructed):
    _, _, reports = reconstructed
    m = reports["sfm"]["metrics"]
    assert m["registered"] == 12 and m["reproj_mean_px"] < 0.5 and m["points"] > 3000
    assert_schema(reports["sfm"])


def test_bundle_self_calibrates_and_georeferences(reconstructed):
    project, truth, reports = reconstructed
    assert_schema(reports["bundle"])
    m = reports["bundle"]["metrics"]
    assert m["georeferenced"] and m["reproj_mean_px"] < 0.3
    intr = m["intrinsics"][0]
    assert abs(intr["f"] / truth["f"] - 1) < 0.005  # started 5 % off
    assert abs(intr["k1"] - K_TRUE[0]) < 0.01
    # camera centers vs truth, both in the ENU frame centered on the photos' GPS centroid
    data = read_json(project / "images.json")
    rec = read_json(project / "sparse" / "reconstruction.json")
    lla = geo.enu_to_lla(synthetic.ORIGIN, np.array([c["C"] for c in truth["cameras"]]))
    expected = geo.lla_to_enu(data["origin"], lla[:, 0], lla[:, 1], lla[:, 2])
    got = {im["name"]: im["C"] for im in rec["images"]}
    err = np.linalg.norm(np.array([got[c["name"]] for c in truth["cameras"]]) - expected, axis=1)
    assert err.max() < 0.05
    assert (project / "sparse" / "sparse.ply").exists()
    assert (project / "sparse" / "colmap" / "points3D.txt").exists()


def test_similarity_recovers_known_transform():
    rng = np.random.default_rng(0)
    src = rng.normal(size=(20, 3)) * 10
    R = bundle.rotmat(np.array([[0.3, -0.2, 1.1]]))[0]
    dst = 2.5 * src @ R.T + [100, -50, 7]
    dst[3] += 40  # a bad GPS fix
    s, R_est, t, keep = bundle.robust_similarity(src, dst)
    assert abs(s - 2.5) < 1e-9 and np.abs(R_est - R).max() < 1e-9 and not keep[3] and keep.sum() == 19


def test_relative_pose_fallback_registers_photo_pnp_cannot(reconstructed, tmp_path, monkeypatch):
    project, truth, _ = reconstructed
    for f in ["images.json", "matches.npz", "features"]:
        (shutil.copytree if f == "features" else shutil.copy)(project / f, tmp_path / f)
    target = 5
    pnp = sfm.Model.register
    monkeypatch.setattr(sfm.Model, "register", lambda self, i, *a: False if i == target else pnp(self, i, *a))
    m = sfm.run(tmp_path)["metrics"]
    data = read_json(tmp_path / "images.json")
    assert m["registered"] == 12 and m["registered_by_pair"] == [data["images"][target]["name"]]
    bundle.run(tmp_path)
    rec = read_json(tmp_path / "sparse" / "reconstruction.json")
    name = data["images"][target]["name"]
    cam = next(c for c in truth["cameras"] if c["name"] == name)
    lla = geo.enu_to_lla(synthetic.ORIGIN, cam["C"][None])
    expected = geo.lla_to_enu(data["origin"], lla[:, 0], lla[:, 1], lla[:, 2])[0]
    assert np.linalg.norm(np.array(rec["images"][target]["C"]) - expected) < 0.05
