import json

import numpy as np
import pytest
from conftest import assert_schema

from nadir import dem, irrigation
from nadir.project import NadirError

X0, Y1, RES = 500000.0, 2150000.0, 0.25


@pytest.fixture
def field(tmp_path):
    """A 100 x 80 m field rising 2 % to the east and 1 % to the north, with a 1 m mound."""
    rows, cols = np.mgrid[0:320, 0:400]
    x, y = (cols + 0.5) * RES, (Y1 - (rows + 0.5) * RES) - (Y1 - 80)
    z = 100 + 0.02 * x + 0.01 * y
    mound = np.exp(-((x - 50) ** 2 + (y - 40) ** 2) / 50.0)  # at the field centroid: no slope bias
    for name, surface in (("dtm", z + mound), ("dsm", z + mound), ("plane", z)):
        dem.write_geotiff(tmp_path / f"{name}.tif", surface.astype(np.float32), X0, Y1, RES, 32614, dem.NODATA)
    poly = [[X0 + 10, Y1 - 70], [X0 + 90, Y1 - 70], [X0 + 90, Y1 - 10], [X0 + 10, Y1 - 10]]
    return tmp_path, poly


def test_leveling_imposed_slope_and_balance(field):
    project, poly = field
    # design plane equal to the terrain's own slopes: only the mound must be cut (and spread as fill)
    out = irrigation.leveling(project, poly, slope_x_pct=2.0, slope_y_pct=1.0, res=0.5)
    assert_schema(out)
    assert out["design_plane"]["slope_east_pct"] == 2.0 and out["design_plane"]["fitted"] == []
    assert abs(out["cut_m3"] - out["fill_m3"]) < 0.5  # balanced at ratio 1
    assert abs(out["max_cut_m"] - (1 - out["mean_depth_m"])) < 0.2
    ratio = irrigation.leveling(project, poly, slope_x_pct=2.0, slope_y_pct=1.0, cut_fill_ratio=1.3, res=0.5)
    assert abs(ratio["cut_fill_ratio"] - 1.3) < 0.01
    fitted = irrigation.leveling(project, poly, res=0.5)  # least squares recovers the terrain's slopes
    assert abs(fitted["design_plane"]["slope_east_pct"] - 2.0) < 0.05
    assert abs(fitted["design_plane"]["slope_north_pct"] - 1.0) < 0.05
    assert (project / "cutfill.tif").exists()


def test_furrows_fall_at_the_target_grade(field):
    project, poly = field
    (project / "dtm.tif").write_bytes((project / "plane.tif").read_bytes())  # no mound: an exact plane
    out = irrigation.furrows(project, poly, grade_pct=0.5, spacing_m=10)
    assert_schema(out)
    assert abs(out["field_slope_pct"] - np.hypot(2, 1)) < 1e-3
    assert out["furrows"] >= 5
    assert abs(out["grade_on_dtm_pct"]["mean"] - 0.5) < 0.01 and out["grade_on_dtm_pct"]["max"] - out["grade_on_dtm_pct"]["min"] < 0.02
    assert abs(out["cross_slope_pct"] - np.sqrt(5 - 0.25)) < 1e-3
    lines = json.loads((project / "furrows.geojson").read_text())["features"]
    assert len(lines) == out["furrows"]
    with pytest.raises(NadirError) as e:
        irrigation.furrows(project, poly, grade_pct=5.0)  # steeper than the field itself
    assert e.value.code == "field_too_flat"
