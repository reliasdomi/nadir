import numpy as np
import pytest
import synthetic

from nadir import bundle, features, gcp, geo, ingest, matching, sfm
from nadir.project import NadirError, read_json

K = (-0.04, 0.01)


@pytest.fixture(scope="module")
def biased_flight(tmp_path_factory):
    """12 photos whose GPS is off by (1.5, -2, 3) m plus 0.5 m noise, and a GCP file."""
    root = tmp_path_factory.mktemp("gcp")
    truth = synthetic.flight(root / "photos", rows=3, cols=4, k=K, seed=7, gps_noise=0.5, gps_bias=(1.5, -2.0, 3.0))
    project = root / "project"
    ingest.run(project, root / "photos")
    features.run(project)
    matching.run(project)
    sfm.run(project)
    rng = np.random.default_rng(3)
    xy = np.array([[-20, -12], [18, -10], [0, 0], [-15, 12], [20, 11], [-6, -4], [8, 6], [-12, 2.0]])
    X = np.column_stack([xy, synthetic.height(xy[:, 0], xy[:, 1])])
    epsg = geo.utm_epsg(*synthetic.ORIGIN[:2])
    utm = geo.enu_to_crs(synthetic.ORIGIN, X, epsg)
    lines = [f"EPSG:{epsg}"]
    for n, (x, u) in enumerate(zip(X, utm)):
        name = f"gcp{n}" if n < 5 else f"chk{n}"
        for cam in truth["cameras"]:
            px, inside = synthetic.project(cam, x[None], truth["f"], truth["size"], K)
            if inside[0]:
                px = px[0] + rng.normal(0, 0.3, 2)
                lines.append(f"{u[0]:.4f} {u[1]:.4f} {u[2]:.4f} {px[0]:.2f} {px[1]:.2f} {cam['name']} {name}")
    (root / "gcp_list.txt").write_text("\n".join(lines) + "\n")
    return root, project, truth


def _camera_error(project, truth):
    data = read_json(project / "images.json")
    rec = {im["name"]: im["C"] for im in read_json(project / "sparse" / "reconstruction.json")["images"]}
    lla = geo.enu_to_lla(synthetic.ORIGIN, np.array([c["C"] for c in truth["cameras"]]))
    expected = geo.lla_to_enu(data["origin"], lla[:, 0], lla[:, 1], lla[:, 2])
    return np.linalg.norm(np.array([rec[c["name"]] for c in truth["cameras"]]) - expected, axis=1)


def test_gcps_fix_a_biased_gps_and_report_rmse(biased_flight):
    root, project, truth = biased_flight
    without = bundle.run(project)
    err_gps = _camera_error(project, truth)
    assert err_gps.mean() > 1.0  # GPS-only: the 2-3 m bias stays
    (project / "gcp_list.txt").write_text((root / "gcp_list.txt").read_text())
    report = bundle.run(project)
    g = report["metrics"]["gcp"]
    assert g["control"]["count"] == 5 and g["check"]["count"] == 3
    assert g["check"]["total"] < 0.05 and g["control"]["total"] < 0.05  # GSD is ~8 cm
    # cameras land within ~10 cm (a common 0.1 deg tilt trades against a horizontal shift in a block of
    # parallel nadir views); the ground, which the GCPs control, is within 5 cm
    assert _camera_error(project, truth).max() < 0.15
    assert any(c["name"] == "gcp_check_rmse_m" and c["pass"] for c in report["checks"])
    assert "gcp" not in without["metrics"]


def test_gcp_file_parsing(tmp_path):
    f = tmp_path / "g.txt"
    f.write_text("WGS84 UTM 14N\n# comment\n500000 2150000 2240.5 100.5 200.25 a.jpg p1\n500000 2150000 2240.5 10 20 b.jpg p1\n"
                 "500010 2150010 2241 1 2 a.jpg chk_2\n")
    crs, pts = gcp.parse(f)
    assert crs.to_epsg() == 32614
    assert [p["name"] for p in pts] == ["p1", "chk_2"] and [p["check"] for p in pts] == [False, True]
    assert pts[0]["obs"] == [("a.jpg", 100.5, 200.25), ("b.jpg", 10.0, 20.0)]
    f.write_text("EPSG:32614\n500000 2150000 oops\n")
    with pytest.raises(NadirError) as e:
        gcp.parse(f)
    assert e.value.code == "bad_gcp_line" and e.value.exit_code == 1


def test_add_gcp_cli_merges_and_readjusts(biased_flight, tmp_path, capsys):
    import json
    import shutil

    from conftest import assert_schema

    from nadir import cli
    root, project, truth = biased_flight
    p = tmp_path / "p"
    shutil.copytree(project, p)
    (p / "gcp_list.txt").unlink(missing_ok=True)
    lines = (root / "gcp_list.txt").read_text().splitlines()
    first = tmp_path / "a.txt"
    first.write_text("\n".join([lines[0]] + [ln for ln in lines[1:] if " gcp" in ln]) + "\n")
    second = tmp_path / "b.txt"
    second.write_text("\n".join([lines[0]] + [ln for ln in lines[1:] if " chk" in ln]) + "\n")
    code = cli.main(["add-gcp", str(p), str(first), "--json"])
    out = json.loads(capsys.readouterr().out)
    assert code == 0 and out["gcp"]["control"] == 5 and out["gcp"]["check"] == 0
    assert_schema(out["gcp"])
    code = cli.main(["add-gcp", str(p), str(second), "--json"])
    out = json.loads(capsys.readouterr().out)
    assert out["gcp"]["points"] == 8 and out["gcp"]["check"] == 3  # merged, not replaced
    assert out["metrics"]["bundle"]["gcp"]["check"]["total"] < 0.05


def test_locate_predicts_where_a_gcp_appears(biased_flight, capsys):
    """Before the bundle the model is in a local frame; after it, the prediction lands within a few
    pixels of the hand marks (the GPS bias is 3.6 m, so a few px is what a 0.5 m georeference gives)."""
    from nadir import cli
    root, project, truth = biased_flight
    bundle.run(project)
    crs, points = gcp.parse(root / "gcp_list.txt")
    p = points[2]
    assert cli.main(["gcp-locate", str(project), *map(str, p["xyz"]), "--crs", crs.to_string(), "--json"]) == 0
    import json
    out = json.loads(capsys.readouterr().out)
    from conftest import assert_schema
    assert_schema(out)
    marks = {img: (px, py) for img, px, py in p["obs"]}
    got = {r["image"]: (r["px"], r["py"]) for r in out["photos"]}
    assert set(marks) <= set(got)
    err = [np.hypot(got[k][0] - marks[k][0], got[k][1] - marks[k][1]) for k in marks]
    assert max(err) < 60
