"""`nadir` command line. With --json every command prints exactly one JSON object on stdout
(logs go to stderr). Exit codes: 0 ok, 1 usage, 2 insufficient data, 3 stage failed, 4 cancelled."""

import argparse
import logging
import sys
from importlib.metadata import version

from . import analysis, api, guide, irrigation, pipeline
from .project import EXIT_CANCELLED, EXIT_OK, EXIT_STAGE, EXIT_USAGE, NadirError, dumps, read_json


class _Parser(argparse.ArgumentParser):
    def error(self, message):  # argparse would exit(2), which means "insufficient data" here
        raise NadirError("usage", message, f"run `{self.prog} --help`", exit_code=EXIT_USAGE)


def _human(obj: dict, pad: str = "") -> None:
    for k, v in obj.items():
        if k == "schema":
            continue
        if k == "checks":
            for c in v:
                print(f"{pad}{'✓' if c['pass'] else '✗'} {c['name']}: {c['value']}" + ("" if c["pass"] else f" — {c['fix']}"))
        elif isinstance(v, dict):
            print(f"{pad}{k}:")
            _human(v, pad + "  ")
        else:
            print(f"{pad}{k}: {v}")


def build_parser() -> argparse.ArgumentParser:
    p = _Parser(prog="nadir", description="Open source drone photogrammetry: photos -> point cloud, DSM/DTM, orthomosaic.")
    p.add_argument("--version", action="version", version=version("nadir"))
    sub = p.add_subparsers(dest="cmd", required=True, parser_class=_Parser)

    def cmd(name, help_, func):
        s = sub.add_parser(name, help=help_, description=help_)
        s.add_argument("--json", action="store_true", help="print one JSON object on stdout")
        s.add_argument("-v", "--verbose", action="store_true", help="debug logs on stderr")
        s.set_defaults(func=func)
        return s

    s = cmd("inspect", "Check photos before processing: cameras, GPS, overlap, GSD, problem photos.",
            lambda a: api.inspect_photos(a.photos))
    s.add_argument("photos", help="folder with photos")

    s = cmd("two-view", "Reconstruct a 3D point cloud from two overlapping photos.",
            lambda a: api.two_view(a.image_a, a.image_b, a.out, dry_run=a.dry_run))
    s.add_argument("image_a")
    s.add_argument("image_b")
    s.add_argument("-o", "--out", default="nadir_two_view", help="output folder (default: ./nadir_two_view)")
    s.add_argument("--dry-run", action="store_true", help="list what would be written, write nothing")

    def _run(a):
        config = read_json(a.config) if a.config else None
        if a.panel:  # multispectral reflectance panel: albedo "0.5" for every band or "red=0.5,nir=0.53"
            if not a.albedo:
                raise NadirError("usage", "--panel needs --albedo", "pass the panel's albedo, e.g. --albedo 0.5",
                                 exit_code=EXIT_USAGE)
            albedo = float(a.albedo) if "=" not in a.albedo else \
                {k.strip(): float(v) for k, v in (kv.split("=") for kv in a.albedo.split(","))}
            config = {**(config or {})}
            config["ortho"] = {**config.get("ortho", {}), "panel": {"images": a.panel, "albedo": albedo}}
        return pipeline.run(a.photos, a.out, until=a.until, start=a.start, config=config, dry_run=a.dry_run,
                            gcp_file=a.gcp)
    s = cmd("run", "Process a flight: photos -> georeferenced outputs. Resumes finished stages.", _run)
    s.add_argument("photos", nargs="?", help="folder with photos (default: the one recorded in the project)")
    s.add_argument("-o", "--out", required=True, help="project/output folder")
    s.add_argument("--until", choices=list(pipeline.STAGES), help="stop after this stage")
    s.add_argument("--from", dest="start", choices=list(pipeline.STAGES), help="rerun from this stage")
    s.add_argument("--config", help='JSON file with stage options, e.g. {"features": {"n_features": 12000}}')
    s.add_argument("--dry-run", action="store_true", help="show which stages would run, write nothing")
    s.add_argument("--gcp", help="ground control file (ODM gcp_list.txt layout; names chk*/check* = checkpoints)")
    s.add_argument("--panel", nargs="+", metavar="IMAGE", help="band images of one reflectance-panel capture")
    s.add_argument("--albedo", help='panel albedo: one value ("0.5") or per band ("red=0.50,nir=0.53")')

    def _add_gcp(a):
        from . import gcp
        if a.dry_run:  # parse and validate only; write nothing
            crs, pts = gcp.parse(a.gcp_file)
            return {**pipeline.run(None, a.project, start="bundle", dry_run=True),
                    "gcp": {"crs": crs.to_string(), "points": len(pts), "control": sum(not p["check"] for p in pts),
                            "check": sum(p["check"] for p in pts)}}
        info = gcp.register(a.project, a.gcp_file, replace=a.replace)
        result = pipeline.run(None, a.project, start="bundle")
        return {**result, "gcp": info}
    s = cmd("add-gcp", "Add ground control points to a project and re-adjust (bundle and later stages).", _add_gcp)
    s.add_argument("project")
    s.add_argument("gcp_file")
    s.add_argument("--replace", action="store_true", help="replace the project's GCPs instead of merging")
    s.add_argument("--dry-run", action="store_true", help="validate the file and show the stages that would rerun")

    def _locate(a):
        from . import gcp
        return gcp.locate_in_photos(a.project, a.xyz, a.crs, a.max_photos)
    s = cmd("gcp-locate", "Where a surveyed point should appear in each photo (to find and mark a GCP).", _locate)
    s.add_argument("project")
    s.add_argument("xyz", nargs=3, type=float, metavar=("X", "Y", "Z"))
    s.add_argument("--crs", required=True, help="CRS of the coordinates, e.g. EPSG:32617")
    s.add_argument("--max-photos", type=int, default=20)

    s = cmd("estimate", "Time, RAM and disk needed to process a photo folder (from EXIF, seconds).",
            lambda a: pipeline.estimate(a.photos))
    s.add_argument("photos")

    s = cmd("report", "Quality report of a project (same content as report.html).",
            lambda a: api.quality_report(a.project))
    s.add_argument("project")

    def _xy(values):
        if len(values) % 2:
            raise NadirError("usage", "coordinates come in x y pairs", "pass an even number of numbers",
                             exit_code=EXIT_USAGE)
        return [values[k:k + 2] for k in range(0, len(values), 2)]

    s = cmd("query", "Heights (DSM, DTM, above ground), slope and NDVI/NDRE at points; profiles.",
            lambda a: analysis.query(a.project, _xy(a.at) if a.at else None, _xy(a.profile) if a.profile else None,
                                     a.samples, a.crs))
    s.add_argument("project")
    s.add_argument("--at", nargs="+", type=float, metavar="X Y", help="one or more x y pairs")
    s.add_argument("--profile", nargs=4, type=float, metavar=("X1", "Y1", "X2", "Y2"))
    s.add_argument("--samples", type=int, default=100)
    s.add_argument("--crs", help="CRS of the coordinates (default: project CRS); EPSG:4326 = lon lat")

    s = cmd("measure", "Length of a line, or area, perimeter, cut/fill volume (and NDVI stats) of a polygon.",
            lambda a: analysis.measure(a.project, _xy(a.coords), a.kind, a.surface,
                                       float(a.base) if a.base not in ("boundary", "lowest") else a.base, a.crs))
    s.add_argument("project")
    s.add_argument("coords", nargs="+", type=float, help="x y pairs")
    s.add_argument("--kind", choices=["polygon", "line"], default="polygon")
    s.add_argument("--surface", choices=["dsm", "dtm"], default="dsm")
    s.add_argument("--base", default="boundary", help="volume base: boundary (plane), lowest, or an elevation")
    s.add_argument("--crs")

    s = cmd("level", "Land leveling: design plane over a field polygon, cut/fill volumes and cutfill.tif.",
            lambda a: irrigation.leveling(a.project, _xy(a.coords), a.crs, a.slope_east, a.slope_north, a.ratio, a.res))
    s.add_argument("project")
    s.add_argument("coords", nargs="+", type=float, help="field polygon as x y pairs")
    s.add_argument("--slope-east", type=float, help="impose the plane's rise toward east, percent")
    s.add_argument("--slope-north", type=float, help="impose the plane's rise toward north, percent")
    s.add_argument("--ratio", type=float, default=1.0, help="cut/fill ratio to balance (e.g. 1.2)")
    s.add_argument("--res", type=float, default=1.0, help="grid size in meters")
    s.add_argument("--crs")

    s = cmd("furrows", "Furrow direction for a target grade and furrow lines with their grade on the DTM.",
            lambda a: irrigation.furrows(a.project, _xy(a.coords), a.crs, a.grade, a.spacing, a.res))
    s.add_argument("project")
    s.add_argument("coords", nargs="+", type=float, help="field polygon as x y pairs")
    s.add_argument("--grade", type=float, default=0.3, help="target grade along the furrows, percent")
    s.add_argument("--spacing", type=float, default=5.0, help="distance between furrow lines, meters")
    s.add_argument("--res", type=float, default=1.0)
    s.add_argument("--crs")

    s = cmd("agent-guide", "How an AI agent should use Nadir (workflow, checks, errors).",
            lambda a: guide.agent_guide())

    s = cmd("status", "Progress of a run (job.json): stage, progress, ETA, last events.",
            lambda a: pipeline.status(a.project, a.wait))
    s.add_argument("project", help="project/output folder of the run")
    s.add_argument("--wait", type=float, default=0, help="wait up to N s (max 50) for the job to finish or move on")

    s = cmd("preview", "Render a PNG (<=1024 px) of an artifact: point cloud, raster or photo.",
            lambda a: api.preview(a.artifact, a.out, a.max_size, a.dry_run))
    s.add_argument("artifact")
    s.add_argument("-o", "--out", help="PNG path (default: <project>/previews/<name>.png)")
    s.add_argument("--max-size", type=int, default=1024)
    s.add_argument("--dry-run", action="store_true", help="only say where the PNG would go")

    def _gui(a):
        from . import gui
        gui.main(browser=a.browser, port=a.port)
    s = cmd("gui", "Open the desktop app (every action also shows its CLI command).", _gui)
    s.add_argument("--browser", action="store_true", help="open in the default browser instead of a window")
    s.add_argument("--port", type=int, default=0, help="local port (default: any free one)")

    def _mcp(_):
        from . import mcp
        mcp.serve()
    cmd("mcp", "Run the MCP server on stdio (for AI agents).", _mcp)
    return p


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    as_json = "--json" in argv
    try:
        args = build_parser().parse_args(argv)
        logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, stream=sys.stderr,
                            format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
        result = args.func(args)
    except NadirError as e:
        out, code = e.to_json(), e.exit_code
    except KeyboardInterrupt:
        out, code = NadirError("cancelled", "interrupted", "rerun; finished stages are reused",
                               exit_code=EXIT_CANCELLED).to_json(), EXIT_CANCELLED
    except Exception as e:  # noqa: BLE001 — every failure leaves a machine-readable error
        logging.getLogger("nadir").exception("unexpected failure")
        out, code = NadirError("stage_failed", f"{type(e).__name__}: {e}", "rerun with -v and report the log",
                               exit_code=EXIT_STAGE).to_json(), EXIT_STAGE
    else:
        if result is None:
            return EXIT_OK
        out, code = result, EXIT_OK
    if as_json:
        print(dumps(out))
    elif code == EXIT_OK and out.get("schema") == "nadir.guide/1":
        print(out["text"])
    else:
        _human(out) if code == EXIT_OK else print(f"error: {out['message']}\nfix: {out['fix']}", file=sys.stderr)
    return code
