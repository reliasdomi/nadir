"""`nadir mcp`: Model Context Protocol server over stdio (JSON-RPC 2.0, one message per line).

Spec: https://modelcontextprotocol.io/specification/2025-06-18 (older 2025-03-26 and 2024-11-05
clients are answered in their own version). Each tool calls the same function as the CLI
command (api.py), so results follow the same versioned schemas (schemas.py)."""

import base64
import json
import logging
import sys
from importlib.metadata import version
from pathlib import Path

from . import analysis, api, gcp, guide, irrigation, pipeline
from .project import EXIT_STAGE, NadirError, dumps
from .schemas import SCHEMAS

log = logging.getLogger("nadir")
PROTOCOLS = ("2025-06-18", "2025-03-26", "2024-11-05")
INSTRUCTIONS = ("Nadir turns drone photos into an orthomosaic, DSM/DTM, dense point cloud and quality report. "
                "Typical session: inspect_photos -> estimate -> run (returns a job) -> job_status until done -> "
                "quality_report -> preview / query / measure. Every failed check carries a 'fix'. "
                "Call agent_guide for the full guide.")


def _s(type_, desc, **kw) -> dict:
    return {"type": type_, "description": desc, **kw}


# name -> (description, input properties, required, output schema, handler)
TOOLS = {
    "inspect_photos": (
        "Check a folder of drone photos before processing: cameras, GPS, measured front/side overlap, "
        "GSD and flight height, blurry or badly exposed photos. Returns pass/fail checks with fixes.",
        {"path": _s("string", "folder with the photos")}, ["path"], "nadir.inspect/1",
        lambda a: api.inspect_photos(a["path"])),
    "preview": (
        "Render a PNG (max side <= 1024 px) of an artifact so you can look at it: point cloud (.ply, top view), "
        "raster (.tif) or photo. Returns the image.",
        {"path": _s("string", "artifact path"), "max_size": _s("integer", "max side in px", minimum=16, maximum=1024),
         "out": _s("string", "PNG path (default <project>/previews/<name>.png)")}, ["path"], "nadir.preview/1",
        lambda a: api.preview(a["path"], a.get("out"), a.get("max_size", 1024))),
    "run": (
        "Start processing a flight in the background (photos -> georeferenced outputs) and return a job right "
        "away; poll job_status. Finished stages are reused if the same output folder is run again.",
        {"photos": _s("string", "folder with the photos"), "out": _s("string", "project/output folder"),
         "until": _s("string", "stop after this stage", enum=list(pipeline.STAGES)),
         "config": _s("object", 'stage options, e.g. {"features": {"n_features": 12000}}'),
         "gcp_file": _s("string", "optional ground control file (see add_gcp)")},
        ["photos", "out"], "nadir.job/1",
        lambda a: pipeline.start_background(a["photos"], a["out"], a.get("until"), None, a.get("config"),
                                            a.get("gcp_file"))),
    "add_gcp": (
        "Register ground control points (text file: first line CRS like 'EPSG:32614', then "
        "'x y z px py image [name]' per observation; names starting with chk/check are checkpoints) and "
        "re-adjust in the background from the bundle stage on. Returns a job; poll job_status. The GCP "
        "RMSE appears in quality_report under accuracy.gcp.",
        {"project": _s("string", "project/output folder"), "gcp_file": _s("string", "GCP text file"),
         "replace": _s("boolean", "replace existing GCPs instead of merging")},
        ["project", "gcp_file"], "nadir.job/1",
        lambda a: _add_gcp(a["project"], a["gcp_file"], a.get("replace", False))),
    "locate_gcp": (
        "Where a surveyed ground control point should appear in each registered photo, most central first "
        "(pixel x, y with the current cameras). Use it to find the target in the photos before writing the "
        "precise marks into a GCP file for add_gcp.",
        {"project": _s("string", "project/output folder"),
         "xyz": _s("array", "[x, y, z] of the surveyed point", items={"type": "number"}),
         "crs": _s("string", "CRS of xyz, e.g. EPSG:32617"),
         "max_photos": _s("integer", "how many photos to return (default 20)", minimum=1)},
        ["project", "xyz", "crs"], "nadir.gcp_locate/1",
        lambda a: gcp.locate_in_photos(a["project"], a["xyz"], a["crs"], a.get("max_photos", 20))),
    "run_stage": (
        "Rerun one stage of an existing project in the background (e.g. after add_gcp or new options); "
        "later stages are not run. Returns a job; poll job_status.",
        {"project": _s("string", "project/output folder"), "stage": _s("string", "stage", enum=list(pipeline.STAGES)),
         "config": _s("object", "stage options")},
        ["project", "stage"], "nadir.job/1",
        lambda a: pipeline.start_background(None, a["project"], a["stage"], a["stage"], a.get("config"))),
    "job_status": (
        "Progress of a run: state (running/done/failed/cancelled), current stage, progress 0-1, ETA, last log "
        "events, and the error with a suggested fix if it failed.",
        {"job_id": _s("string", "job_id returned by run (the project folder)"),
         "wait_s": _s("number", "wait up to this many seconds (max 50) for the job to finish or change stage",
                      minimum=0, maximum=50)}, ["job_id"], "nadir.job/1",
        lambda a: pipeline.status(a["job_id"], a.get("wait_s", 0))),
    "estimate": (
        "Time, RAM and disk needed to process a photo folder, from EXIF only (fast). Call before run.",
        {"photos": _s("string", "folder with the photos")}, ["photos"], "nadir.estimate/1",
        lambda a: pipeline.estimate(a["photos"])),
    "quality_report": (
        "Quality report of a project: summary, every check (pass/fail with suggested fix), accuracy "
        "(reprojection error, GPS residuals, GCP RMSE), outputs and previews. Includes the orthomosaic preview image.",
        {"project": _s("string", "project/output folder")}, ["project"], "nadir.report/1",
        lambda a: api.quality_report(a["project"])),
    "query": (
        "Heights from the DSM and DTM (and height above ground) at points and/or along a profile with its "
        "mean slope; points also get slope_pct and, in multispectral projects, ndvi/ndre. Coordinates in the "
        "project CRS unless crs is given (EPSG:4326 = [lon, lat]).",
        {"project": _s("string", "project/output folder"),
         "at": _s("array", "points [[x, y], ...]", items={"type": "array", "items": {"type": "number"}}),
         "profile": _s("array", "two points [[x1, y1], [x2, y2]]", items={"type": "array", "items": {"type": "number"}}),
         "samples": _s("integer", "profile samples (default 100)", minimum=2, maximum=10000),
         "crs": _s("string", "CRS of the coordinates")},
        ["project"], "nadir.query/1",
        lambda a: analysis.query(a["project"], a.get("at"), a.get("profile"), a.get("samples", 100), a.get("crs"))),
    "measure": (
        "Measure on the products: kind 'line' -> 2D and 3D length; kind 'polygon' -> area, perimeter and "
        "cut/fill volume of the DSM (or DTM) against a base ('boundary' plane through the edge, 'lowest', or an elevation); "
        "in multispectral projects also NDVI/NDRE statistics inside the polygon (vegetation).",
        {"project": _s("string", "project/output folder"),
         "coords": _s("array", "vertices [[x, y], ...]", items={"type": "array", "items": {"type": "number"}}),
         "kind": _s("string", "polygon or line", enum=["polygon", "line"]),
         "surface": _s("string", "dsm or dtm", enum=["dsm", "dtm"]),
         "base": _s(["string", "number"], "boundary | lowest | elevation in m"),
         "crs": _s("string", "CRS of the coordinates")},
        ["project", "coords"], "nadir.measure/1",
        lambda a: analysis.measure(a["project"], a["coords"], a.get("kind", "polygon"), a.get("surface", "dsm"),
                                   a.get("base", "boundary"), a.get("crs"))),
    "leveling": (
        "Land leveling for irrigation: design plane over a field polygon (least squares = minimum earthwork, or "
        "imposed slopes toward east/north in percent), balanced to a cut/fill ratio; returns cut and fill volumes, "
        "max cut/fill and writes cutfill.tif (+ cut, - fill). Uses the DTM.",
        {"project": _s("string", "project/output folder"),
         "coords": _s("array", "field polygon [[x, y], ...]", items={"type": "array", "items": {"type": "number"}}),
         "slope_east_pct": _s("number", "imposed rise toward east, percent"),
         "slope_north_pct": _s("number", "imposed rise toward north, percent"),
         "cut_fill_ratio": _s("number", "cut/fill ratio to balance, e.g. 1.2 (default 1)"),
         "crs": _s("string", "CRS of the coordinates")},
        ["project", "coords"], "nadir.leveling/1",
        lambda a: irrigation.leveling(a["project"], a["coords"], a.get("crs"), a.get("slope_east_pct"),
                                      a.get("slope_north_pct"), a.get("cut_fill_ratio", 1.0))),
    "furrows": (
        "Furrow layout: the azimuths at which furrows fall at the target grade on the field's fitted plane, the "
        "cross slope, and parallel furrow lines (furrows.geojson) with the grade each has on the DTM.",
        {"project": _s("string", "project/output folder"),
         "coords": _s("array", "field polygon [[x, y], ...]", items={"type": "array", "items": {"type": "number"}}),
         "grade_pct": _s("number", "target grade along furrows, percent (default 0.3)"),
         "spacing_m": _s("number", "distance between furrow lines, m (default 5)"),
         "crs": _s("string", "CRS of the coordinates")},
        ["project", "coords"], "nadir.furrows/1",
        lambda a: irrigation.furrows(a["project"], a["coords"], a.get("crs"), a.get("grade_pct", 0.3),
                                     a.get("spacing_m", 5.0))),
    "agent_guide": (
        "The full guide for agents: typical session, how to read each check, GCP format, common errors.",
        {}, [], "nadir.guide/1", lambda a: guide.agent_guide()),
    "two_view": (
        "Reconstruct a 3D point cloud (sparse.ply) from two overlapping photos. Takes seconds.",
        {"image_a": _s("string", "first photo"), "image_b": _s("string", "second photo"),
         "out": _s("string", "output folder"), "dry_run": _s("boolean", "only list what would be written")},
        ["image_a", "image_b", "out"], "nadir.two_view/1",
        lambda a: api.two_view(a["image_a"], a["image_b"], a["out"], a.get("dry_run", False))),
}


def _add_gcp(project, gcp_file, replace):
    gcp.register(project, gcp_file, replace=replace)
    return pipeline.start_background(None, project, start="bundle")


def tool_list() -> list[dict]:
    return [{"name": n, "description": d, "outputSchema": SCHEMAS[schema],
             "inputSchema": {"type": "object", "properties": props, "required": req, "additionalProperties": False}}
            for n, (d, props, req, schema, _) in TOOLS.items()]


def call_tool(name: str, args: dict) -> dict:
    try:
        out = TOOLS[name][4](args)
    except NadirError as e:
        return {"content": [{"type": "text", "text": dumps(e.to_json())}], "isError": True}
    except Exception as e:  # noqa: BLE001 — the agent gets a machine-readable error instead of a dead server
        log.exception("tool %s failed", name)
        err = NadirError("stage_failed", f"{type(e).__name__}: {e}", "check the arguments; see server stderr",
                         exit_code=EXIT_STAGE)
        return {"content": [{"type": "text", "text": dumps(err.to_json())}], "isError": True}
    content = [{"type": "text", "text": dumps(out)}]
    png = out.get("png") or (out.get("outputs") or {}).get("preview_png") or (out.get("previews") or {}).get("cameras")
    if png and Path(png).is_file():
        caption = ("Image: orthomosaic preview with camera positions drawn on top (white dots = registered photos, "
                   "red = not registered); the dots are not in ortho.tif." if Path(png).name == "cameras.png"
                   else f"Image: preview of {out.get('source', png)} (max side {max(out.get('width', 0), out.get('height', 0)) or '<=1024'} px).")
        content += [{"type": "text", "text": caption},
                    {"type": "image", "mimeType": "image/png", "data": base64.b64encode(Path(png).read_bytes()).decode()}]
    return {"content": content, "structuredContent": json.loads(dumps(out)), "isError": False}


def _error(mid, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": mid, "error": {"code": code, "message": message}}


def handle(msg) -> dict | None:
    if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
        return _error(msg.get("id") if isinstance(msg, dict) else None, -32600, "invalid request")
    if "id" not in msg:  # notification (initialized, cancelled, ...): never answered
        return None
    mid, method, params = msg["id"], msg.get("method"), msg.get("params") or {}
    if method == "initialize":
        asked = params.get("protocolVersion")
        result = {"protocolVersion": asked if asked in PROTOCOLS else PROTOCOLS[0],
                  "capabilities": {"tools": {"listChanged": False}},
                  "serverInfo": {"name": "nadir", "version": version("nadir")}, "instructions": INSTRUCTIONS}
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": tool_list()}
    elif method == "tools/call":
        name, args = params.get("name"), params.get("arguments") or {}
        if name not in TOOLS:
            return _error(mid, -32602, f"unknown tool: {name}")
        missing = [k for k in TOOLS[name][2] if k not in args]
        if missing:
            return _error(mid, -32602, f"{name}: missing arguments {missing}")
        result = call_tool(name, args)
    else:
        return _error(mid, -32601, f"method not found: {method}")
    return {"jsonrpc": "2.0", "id": mid, "result": result}


def serve(stdin=None, stdout=None) -> None:
    stdin, out = stdin or sys.stdin, stdout or sys.stdout
    sys.stdout = sys.stderr  # a stray print() must never corrupt the protocol stream
    for line in stdin:
        if not line.strip():
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            reply = _error(None, -32700, "parse error")
        else:
            reply = [r for r in map(handle, msg) if r] if isinstance(msg, list) else handle(msg)
        if reply:
            out.write(dumps(reply) + "\n")
            out.flush()
