import numpy as np
import synthetic
from conftest import DENSE, assert_schema

from nadir import blocks, bundle, features, geo, ingest, matching, ply, sfm
from nadir.project import read_json


def test_near_cell_is_the_voronoi_cell_grown_by_the_margin():
    centers = np.array([[0.0, 0.0], [10.0, 0.0]])
    xy = np.array([[4.0, 3.0], [6.0, -2.0], [7.5, 0.0], [5.0, 50.0]])
    assert blocks.owner(xy, centers).tolist() == [0, 1, 1, 0]
    assert blocks.near_cell(xy, centers, 0, 2.0).tolist() == [True, True, False, True]


def test_split_merge_reconstructs_the_whole_flight(tmp_path):
    truth = synthetic.flight(tmp_path / "photos", rows=4, cols=6, seed=7)
    project = tmp_path / "project"
    ingest.run(project, tmp_path / "photos")
    features.run(project)
    matching.run(project)
    rep = sfm.run(project, block_size=8)
    assert rep["metrics"]["blocks"] == 3 and rep["metrics"]["blocks_merged"] == 3
    assert rep["metrics"]["registered"] == 24 and rep["metrics"]["reproj_mean_px"] < 0.5
    assert_schema(rep)
    part = blocks.load(project)["blocks"]
    assert sum(len(b["core"]) for b in part) == 24 and all(len(b["members"]) > len(b["core"]) for b in part)
    m = bundle.run(project)["metrics"]
    assert m["registered"] == 24 and m["reproj_mean_px"] < 0.5
    data = read_json(project / "images.json")
    rec = read_json(project / "sparse" / "reconstruction.json")
    lla = geo.enu_to_lla(synthetic.ORIGIN, np.array([c["C"] for c in truth["cameras"]]))
    expected = geo.lla_to_enu(data["origin"], lla[:, 0], lla[:, 1], lla[:, 2])
    got = {im["name"]: im["C"] for im in rec["images"]}
    err = np.linalg.norm(np.array([got[c["name"]] for c in truth["cameras"]]) - expected, axis=1)
    assert err.max() < 0.1
    # dense fusion and the DEM block by block, assembled on one grid
    from nadir import dem, dense
    d = dense.run(project, **{**DENSE, "max_size": DENSE["max_size"] * 3 // 4})
    assert d["metrics"]["blocks"] == 3 and (project / "blocks" / "b00" / "cell.ply").exists()
    whole = len(ply.read_ply(project / "dense.ply"))
    assert whole == d["metrics"]["points"] == sum(len(ply.read_ply(project / "blocks" / b["name"] / "cell.ply"))
                                                  for b in part)
    rep = dem.run(project)
    assert rep["metrics"]["blocks"] == 3 and rep["metrics"]["gap_fraction"] < 0.2
    z, x0, y1, res, epsg, nodata = dem.read_geotiff(project / "dsm.tif")
    rows, cols = np.nonzero(z[0] != nodata)
    pick = np.random.default_rng(0).choice(len(rows), 3000, replace=False)
    utm = np.column_stack([x0 + (cols[pick] + 0.5) * res, y1 - (rows[pick] + 0.5) * res, np.zeros(len(pick))])
    enu = geo.crs_to_enu(data["origin"], utm, epsg)
    lla = geo.enu_to_lla(data["origin"], np.column_stack([enu[:, :2], np.zeros(len(pick))]))
    scene = geo.lla_to_enu(synthetic.ORIGIN, lla[:, 0], lla[:, 1], lla[:, 2])
    truth_z = synthetic.height(scene[:, 0], scene[:, 1])
    got = geo.lla_to_enu(synthetic.ORIGIN, *geo.enu_to_lla(data["origin"], geo.crs_to_enu(
        data["origin"], np.column_stack([utm[:, :2], z[0][rows[pick], cols[pick]]]), epsg)).T)[:, 2]
    inner = (np.abs(scene[:, 0]) < 40) & (np.abs(scene[:, 1]) < 30)
    assert np.median(np.abs(got - truth_z)[inner]) < 0.15
