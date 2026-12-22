import json

import numpy as np
from conftest import assert_schema

from nadir import terrain


def test_slope_of_a_tilted_plane_is_exact():
    y, x = np.mgrid[0:50, 0:60].astype(float) * 0.5
    z = 0.03 * x - 0.04 * y  # rows go south: dz/dnorth = +0.04
    s = terrain.slope_percent(z, 0.5)
    assert np.allclose(s[1:-1, 1:-1], 5.0, atol=1e-9)


def test_contours_of_a_plane_sit_where_the_plane_crosses_the_level():
    res, x0, y1 = 0.5, 1000.0, 2000.0
    rows, cols = np.mgrid[0:40, 0:80]
    xs = x0 + (cols + 0.5) * res
    z = 0.1 * (xs - x0)  # rises 0.1 m per m to the east
    lines = terrain.contours(z, x0, y1, res, interval=1.0)
    levels = sorted({lv for lv, _ in lines})
    assert levels == [float(k) for k in range(1, 4)]  # z spans 0.025 .. 3.975
    for level, xy in lines:
        assert np.allclose(xy[:, 0], x0 + level / 0.1, atol=1e-6)


def test_ponding_and_flow_on_a_bowl_in_a_slope():
    res = 1.0
    y, x = np.mgrid[0:60, 0:60].astype(float)
    bowl = 2.0 * np.exp(-((x - 30) ** 2 + (y - 30) ** 2) / 50)  # 2 m deep, sigma 5 m
    z = 0.01 * x - bowl  # a 1 % slope draining west
    acc, pond = terrain.hydrology(z, res)
    # the bowl fills up to its spill point on the downhill (west) rim
    assert 1.6 < pond[30, 30] < 2.0 and pond[5, 5] == 0
    # everything drains west: the west edge collects more than the east edge
    assert acc[:, 0].sum() > 10 * acc[:, -1].sum()
    assert acc.max() >= 60  # a whole row of 1 m2 cells reaches the west edge


def test_terrain_stage_on_synthetic_project(processed):
    project = processed[0]
    report = terrain.run(project, interval=0.5)
    assert_schema(report)
    for name in ["slope.tif", "flow_accumulation.tif", "ponding.tif"]:
        assert (project / name).exists()
    gj = json.loads((project / "contours.geojson").read_text())
    assert gj["type"] == "FeatureCollection" and len(gj["features"]) == report["metrics"]["contour_lines"] > 0
    lon, lat = gj["features"][0]["geometry"]["coordinates"][0]
    assert -100 < lon < -98 and 19 < lat < 20  # WGS84 around the synthetic origin (Texcoco)
    assert 0 < report["metrics"]["slope_median_pct"] < 60  # the synthetic hills
