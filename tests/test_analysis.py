import json

import numpy as np
import synthetic
from conftest import assert_schema

from nadir import analysis, cli, geo, mcp, pipeline
from nadir.project import read_json


def _utm(project, enu):
    return geo.enu_to_crs(synthetic.ORIGIN, np.asarray(enu, float), read_json(project / "images.json")["epsg"])


def test_query_heights_match_true_terrain(processed):
    project = processed[0]
    pts = np.array([[0, 0, 0], [10, -5, 0], [-12, 8, 0], [15, 10, 0.0]])
    utm = _utm(project, pts)
    q = analysis.query(project, at=utm[:, :2].tolist(), profile=utm[:2, :2].tolist(), samples=50)
    assert_schema(q)
    truth = synthetic.height(pts[:, 0], pts[:, 1])
    got = np.array([p["dsm"] for p in q["points"]])
    enu_z = geo.crs_to_enu(synthetic.ORIGIN, np.column_stack([utm[:, :2], got]), int(q["crs"].split(":")[1]))[:, 2]
    assert np.abs(enu_z - truth).max() < 0.15  # DSM vs analytic terrain (GSD ~8 cm)
    assert abs(q["profile"]["length_m"] - np.linalg.norm(utm[1, :2] - utm[0, :2])) < 1e-3
    lonlat = analysis.query(project, at=[[q["points"][0]["lon"], q["points"][0]["lat"]]], crs="EPSG:4326")
    assert abs(lonlat["points"][0]["dsm"] - q["points"][0]["dsm"]) < 1e-3


def test_measure_area_length_and_volume(processed):
    project = processed[0]
    sq = _utm(project, [[-5, -5, 0], [5, -5, 0], [5, 5, 0], [-5, 5, 0]])[:, :2]
    m = analysis.measure(project, sq.tolist())
    assert_schema(m)
    ring = np.vstack([sq, sq[:1]])  # measures are in the CRS grid: a 10 m ENU square is 99.85 m2 in UTM here
    grid_area = 0.5 * abs(np.dot(ring[:-1, 0], ring[1:, 1]) - np.dot(ring[1:, 0], ring[:-1, 1]))
    assert abs(m["area_m2"] - grid_area) < 1e-3 and abs(m["area_m2"] - 100) < 0.2
    assert m["volume"]["cut_m3"] >= 0 and m["volume"]["fill_m3"] >= 0
    flat = analysis.measure(project, sq.tolist(), base=-1000.0)  # base far below: all cut, ~area x mean height
    assert flat["volume"]["fill_m3"] == 0 and flat["volume"]["cut_m3"] > 100 * 1000
    line = analysis.measure(project, sq[:2].tolist(), kind="line")
    assert abs(line["length_m"] - np.linalg.norm(sq[1] - sq[0])) < 1e-3 and line["length_3d_m"] >= line["length_m"] - 0.01


def test_estimate_guide_and_report_through_cli(processed, capsys):
    project, truth, _ = processed
    photos = project.parent / "photos"
    for argv in (["estimate", str(photos)], ["agent-guide"], ["report", str(project)]):
        assert cli.main([*argv, "--json"]) == 0
        obj = json.loads(capsys.readouterr().out)
        assert_schema(obj)
    est = pipeline.estimate(photos)
    assert est["photos"] == 12 and est["time_s"]["total"] > 0


def test_mcp_lists_every_tool_in_the_agent_interface(processed):
    tools = {t["name"] for t in mcp.tool_list()}
    assert {"inspect_photos", "estimate", "run", "run_stage", "job_status", "quality_report", "preview", "query",
            "measure", "add_gcp", "agent_guide"} <= tools
    res = mcp.call_tool("quality_report", {"project": str(processed[0])})
    assert not res["isError"] and [c["type"] for c in res["content"]] == ["text", "text", "image"]
    assert "camera positions" in res["content"][1]["text"]
    assert_schema(res["structuredContent"])
