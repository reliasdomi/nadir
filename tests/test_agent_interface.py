"""Agent contract (docs/AGENT_INTERFACE.md): --json outputs, exit codes, MCP server, previews, stage reports."""

import json
import shutil
import subprocess
import sys

import jsonschema
import numpy as np
import synthetic
from conftest import assert_schema

from nadir import cli, mcp
from nadir.project import read_json
from nadir.schemas import SCHEMAS


def run_cli(capsys, *argv):
    code = cli.main([*argv, "--json"])
    out = capsys.readouterr().out
    assert out.count("\n") == 1, "exactly one JSON object on stdout"
    obj = json.loads(out)
    assert_schema(obj)
    return code, obj


def test_inspect_json(flight, capsys):
    code, obj = run_cli(capsys, "inspect", str(flight[0]))
    assert code == 0 and obj["photos"] == 6 and obj["gps"]["with_gps"] == 6
    assert obj["overlap"]["front_median"] > 0.6 and not obj["problems"]
    agl = np.mean([c["C"][2] - synthetic.height(c["C"][0], c["C"][1]) for c in flight[1]["cameras"]])
    assert abs(obj["height_agl_m"] - agl) < 0.15 * agl  # estimated from GPS spacing vs image shift


def test_exit_codes(flight, tmp_path, capsys):
    assert run_cli(capsys, "inspect", str(tmp_path / "missing"))[0] == 1  # usage
    assert run_cli(capsys, "bogus")[0] == 1
    one = tmp_path / "one"
    one.mkdir()
    shutil.copy(next(flight[0].iterdir()), one)
    code, obj = run_cli(capsys, "inspect", str(one))
    assert code == 2 and obj["error"] == "too_few_photos" and obj["fix"]  # insufficient data


def test_two_view_matches_ground_truth(flight, tmp_path, capsys):
    photos, truth = flight
    a, b = truth["cameras"][0], truth["cameras"][1]
    code, dry = run_cli(capsys, "two-view", str(photos / a["name"]), str(photos / b["name"]), "-o",
                        str(tmp_path / "dry"), "--dry-run")
    assert code == 0 and dry["dry_run"] and not (tmp_path / "dry").exists()
    code, obj = run_cli(capsys, "two-view", str(photos / a["name"]), str(photos / b["name"]), "-o", str(tmp_path))
    assert code == 0 and obj["ok"], obj["checks"]
    m = obj["metrics"]
    assert m["points"] > 500 and m["reproj_mean_px"] < 0.5
    R_true = b["R"] @ a["R"].T
    assert np.degrees(np.arccos((np.trace(np.array(m["R"]).T @ R_true) - 1) / 2)) < 0.1
    assert abs(m["baseline_m"] - np.linalg.norm(a["C"] - b["C"])) < 1e-3
    for stage in ["ingest", "features", "matching", "two_view"]:
        assert_schema(read_json(tmp_path / f"{stage}.json"))
    assert (tmp_path / "sparse.ply").exists() and (tmp_path / "previews" / "sparse.png").exists()


def test_preview_cli(flight, tmp_path, capsys):
    photo = next(flight[0].iterdir())
    code, obj = run_cli(capsys, "preview", str(photo), "-o", str(tmp_path / "p.png"), "--max-size", "300")
    assert code == 0 and max(obj["width"], obj["height"]) == 300 and (tmp_path / "p.png").exists()


def test_mcp_tools_share_schemas(flight, tmp_path):
    init = mcp.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                       "params": {"protocolVersion": "2025-03-26", "capabilities": {}}})
    assert init["result"]["protocolVersion"] == "2025-03-26" and "tools" in init["result"]["capabilities"]
    assert mcp.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    tools = {t["name"]: t for t in mcp.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})["result"]["tools"]}
    assert {"inspect_photos", "preview"} <= set(tools)
    for t in tools.values():
        jsonschema.Draft202012Validator.check_schema(t["inputSchema"])
        jsonschema.Draft202012Validator.check_schema(t["outputSchema"])

    res = mcp.handle({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                      "params": {"name": "inspect_photos", "arguments": {"path": str(flight[0])}}})["result"]
    assert not res["isError"]
    jsonschema.validate(res["structuredContent"], tools["inspect_photos"]["outputSchema"])

    photo = next(flight[0].iterdir())
    res = mcp.handle({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {
        "name": "preview", "arguments": {"path": str(photo), "out": str(tmp_path / "x.png"), "max_size": 64}}})["result"]
    assert [c["type"] for c in res["content"]] == ["text", "text", "image"]  # JSON, caption, PNG

    bad = mcp.handle({"jsonrpc": "2.0", "id": 5, "method": "tools/call",
                      "params": {"name": "inspect_photos", "arguments": {"path": str(tmp_path / "nope")}}})["result"]
    assert bad["isError"] and json.loads(bad["content"][0]["text"])["error"] == "not_found"
    assert mcp.handle({"jsonrpc": "2.0", "id": 6, "method": "nope"})["error"]["code"] == -32601


def test_mcp_stdio_framing():
    msgs = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}]
    out = subprocess.run([sys.executable, "-m", "nadir", "mcp"], input="\n".join(map(json.dumps, msgs)) + "\n",
                         capture_output=True, text=True, timeout=60).stdout.splitlines()
    assert [json.loads(line)["id"] for line in out] == [1, 2]
    assert SCHEMAS  # tools/list parsed above; schemas importable in a fresh process too


def test_run_resumes_and_reruns_from_a_stage(flight, tmp_path, capsys):
    photos, _ = flight
    out = str(tmp_path / "p")
    code, obj = run_cli(capsys, "run", str(photos), "-o", out, "--until", "matching")
    assert code == 0 and set(obj["stages"]) == {"ingest", "features", "matching"}
    assert not any(s["skipped"] for s in obj["stages"].values())
    code, obj = run_cli(capsys, "run", str(photos), "-o", out, "--until", "matching")
    assert all(s["skipped"] for s in obj["stages"].values())  # resumed: nothing to do
    code, obj = run_cli(capsys, "run", "-o", out, "--from", "features", "--until", "matching")  # photos from project
    assert [k for k, s in obj["stages"].items() if not s["skipped"]] == ["features", "matching"]
    code, job = run_cli(capsys, "status", out)
    assert code == 0 and job["state"] == "done" and job["progress"] == 1.0
    code, err = run_cli(capsys, "run", str(photos), "-o", out, "--from", "sfm", "--until", "features")
    assert code == 1 and err["error"] == "bad_range"


def test_mcp_run_is_async_and_pollable(flight, tmp_path):
    def call(name, args):
        res = mcp.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": args}})
        assert not res["result"]["isError"], res["result"]["content"][0]["text"]
        assert_schema(res["result"]["structuredContent"])
        return res["result"]["structuredContent"]

    job = call("run", {"photos": str(flight[0]), "out": str(tmp_path / "job"), "until": "features"})
    assert job["state"] in ("running", "done") and job["job_id"]
    import time
    deadline = time.time() + 120
    while job["state"] == "running" and time.time() < deadline:
        time.sleep(0.5)
        job = call("job_status", {"job_id": job["job_id"], "wait_s": 5})
    assert job["state"] == "done" and job["stages"] == {"ingest": "done", "features": "done"}
    job = call("run_stage", {"project": job["job_id"], "stage": "features"})
    while job["state"] == "running" and time.time() < deadline:
        time.sleep(0.5)
        job = call("job_status", {"job_id": job["job_id"], "wait_s": 5})
    assert job["stages"] == {"ingest": "skipped", "features": "done"}


def test_status_notices_a_dead_run(tmp_path, capsys):
    (tmp_path / "job.json").write_text(json.dumps({
        "schema": "nadir.job/1", "job_id": str(tmp_path), "project": str(tmp_path), "photos": None, "state": "running",
        "stage": "sfm", "stages": {"sfm": "running"}, "progress": 0.5, "elapsed_s": 3.0, "eta_s": 3.0,
        "pid": 2 ** 22 + 12345, "error": None, "events": []}))
    code, job = run_cli(capsys, "status", str(tmp_path))
    assert job["state"] == "failed" and job["error"]["error"] == "process_died"


def test_every_writing_command_has_dry_run(flight, tmp_path, capsys):
    photo = next(flight[0].iterdir())
    code, obj = run_cli(capsys, "preview", str(photo), "-o", str(tmp_path / "x.png"), "--dry-run")
    assert code == 0 and obj["dry_run"] and not (tmp_path / "x.png").exists()
    sub = cli.build_parser()._subparsers._group_actions[0].choices
    writers = {"run", "two-view", "preview", "add-gcp"}
    assert all("--dry-run" in sub[c].format_help() for c in writers)


def test_preview_of_a_raster_reports_its_color_scale(tmp_path):
    from nadir import api, dem
    from nadir.schemas import SCHEMAS
    z = np.linspace(100, 120, 64 * 64).reshape(64, 64).astype(np.float32)
    dem.write_geotiff(tmp_path / "dsm.tif", z, 500000.0, 4000000.0, 0.5, 32617, nodata=dem.NODATA)
    r = api.preview(tmp_path / "dsm.tif", tmp_path / "dsm.png")
    lg = r["legend"]
    assert lg["colormap"] == "turbo" and lg["unit"] == "m" and 100 < lg["min"] < 101 and 119 < lg["max"] < 120
    jsonschema.validate(r, SCHEMAS["nadir.preview/1"])
