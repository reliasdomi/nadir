"""Definition of done #1: one command from photos to every product."""

import json

import jsonschema
import rasterio
from conftest import assert_schema

from nadir import cli
from nadir.project import read_json
from nadir.schemas import SCHEMAS


def test_one_command_produces_every_product(reconstructed, tmp_path, capsys):
    photos = reconstructed[0].parent / "photos"
    out = tmp_path / "out"
    code = cli.main(["run", str(photos), "-o", str(out), "--json"])
    run = json.loads(capsys.readouterr().out)
    assert code == 0 and run["ok"], [c for c in run["checks"]]
    assert_schema(run)
    for name in ["ortho.tif", "dsm.tif", "dtm.tif", "dense.ply", "report.html", "report.json"]:
        assert (out / name).exists(), name
    rep = read_json(out / "report.json")
    jsonschema.validate(rep, SCHEMAS["nadir.report/1"])
    assert rep["summary"]["registered"] == 12 and rep["summary"]["ok"]
    assert all(c["pass"] for c in rep["checks"])
    html = (out / "report.html").read_text(encoding="utf-8")
    assert "All checks passed" in html and "data:image/png;base64," in html
    with rasterio.open(out / "ortho.tif") as src:
        assert src.count == 4 and src.crs.to_epsg() == read_json(out / "images.json")["epsg"]
    for png in ["ortho", "dsm", "dtm", "dense", "sparse", "cameras"]:
        assert (out / "previews" / f"{png}.png").exists(), png
    # rerun: everything is reused, only the report is rebuilt
    code = cli.main(["run", str(photos), "-o", str(out), "--json"])
    again = json.loads(capsys.readouterr().out)
    assert [k for k, s in again["stages"].items() if not s["skipped"]] == ["report"]
