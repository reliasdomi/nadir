"""Stage 9 — report: quality report for people (report.html) and agents (report.json), same
content. Every number comes from the stage reports (<stage>.json); previews are PNGs <= 1024 px."""

import base64
import html
import time
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np

from . import preview as _preview
from .project import check, read_json, write_json

STAGE_ORDER = ["ingest", "features", "matching", "sfm", "bundle", "dense", "dem", "terrain", "ortho", "indices"]
OUTPUTS = {"ortho": "ortho.tif", "dsm": "dsm.tif", "dtm": "dtm.tif", "dense_cloud": "dense.ply",
           "slope": "slope.tif", "contours": "contours.geojson", "ponding": "ponding.tif",
           "flow_accumulation": "flow_accumulation.tif", "ground_mask": "ground.tif",
           "reflectance": "reflectance.tif", "ndvi": "ndvi.tif", "ndre": "ndre.tif",
           "sparse_cloud": "sparse/sparse.ply", "colmap_model": "sparse/colmap", "cameras": "sparse/reconstruction.json"}


def _cameras_on_ortho(project: Path, png: Path) -> None:
    """Draw camera positions (registered: white, not: red) on the ortho preview."""
    import rasterio
    from . import geo
    data, rec = read_json(project / "images.json"), read_json(project / "sparse" / "reconstruction.json")
    origin, epsg = rec["origin"], rec["epsg"]
    img = cv2.imread(str(png))
    with rasterio.open(project / "ortho.tif") as src:
        sx, sy = img.shape[1] / src.width, img.shape[0] / src.height
        for im, r in zip(data["images"], rec["images"]):
            enu = r["C"] if r["registered"] else im["enu"]
            if enu is None or rec["frame"] != "enu":
                continue
            x, y, _ = geo.enu_to_crs(origin, np.array([enu]), epsg)[0]
            row, col = src.index(x, y)
            cv2.circle(img, (int(col * sx), int(row * sy)), 4, (255, 255, 255) if r["registered"] else (0, 0, 255), -1)
            cv2.circle(img, (int(col * sx), int(row * sy)), 4, (0, 0, 0), 1)
    cv2.imwrite(str(png.with_name("cameras.png")), img)


def build(project: Path) -> dict:
    """report.json content from the stage files present in the project."""
    project = Path(project)
    stages = {s: read_json(project / f"{s}.json") for s in STAGE_ORDER if (project / f"{s}.json").exists()}
    m = {s: r["metrics"] for s, r in stages.items()}
    ba = m.get("bundle", m.get("sfm", {}))
    ingest = m.get("ingest", {})
    summary = {"photos": ingest.get("images"), "registered": ba.get("registered"),
               "area_m2": m.get("dem", {}).get("area_m2"), "ortho_resolution_m": m.get("ortho", {}).get("resolution_m"),
               "photo_gsd_m": m.get("ortho", {}).get("photo_gsd_m"),
               "crs": f"EPSG:{m['dem']['epsg']}" if "dem" in m else None,
               "processing_s": round(sum(r["elapsed_s"] for r in stages.values()), 1),
               "ok": all(r["ok"] for r in stages.values())}
    t = m.get("terrain", {})
    summary["terrain"] = {k: t.get(k) for k in ("slope_median_pct", "slope_p90_pct", "ponding_area_m2",
                                                "ponding_volume_m3", "ponding_max_depth_m", "contour_interval_m")} if t else None
    v = m.get("indices", {})
    summary["vegetation"] = {"calibration": v["calibration"], "bands": v["bands"],
                             **{f"{n}_{k}": v[n][k] for n in v["computed"] for k in ("mean", "p10", "p50", "p90")},
                             "vegetation_fraction": v.get("vegetation_fraction")} if v.get("computed") else None
    accuracy = {"reproj_mean_px": ba.get("reproj_mean_px"), "reproj_median_px": ba.get("reproj_median_px"),
                "gps_rmse_m": ba.get("gps_rmse_m"), "gcp": ba.get("gcp"),
                "points_sparse": ba.get("points"), "points_dense": m.get("dense", {}).get("points")}
    return {"schema": "nadir.report/1", "project": str(project), "nadir_version": version("nadir"),
            "generated": time.strftime("%Y-%m-%dT%H:%M:%S"), "summary": summary, "accuracy": accuracy,
            "camera": (ba.get("intrinsics") or [None])[0],
            "checks": [{"stage": s, **c} for s, r in stages.items() for c in r["checks"]],
            "stages": {s: {"ok": r["ok"], "elapsed_s": r["elapsed_s"], "metrics": r["metrics"]} for s, r in stages.items()},
            "outputs": {k: str(project / v) for k, v in OUTPUTS.items() if (project / v).exists()},
            "previews": {}}


# ---------------------------------------------------------------- words for people
# report.json keeps the raw names and values; report.html and the desktop app show these.

STAGE_NAME = {"ingest": "Read photos", "features": "Features", "matching": "Matching", "sfm": "Alignment",
              "bundle": "Adjustment", "dense": "Dense cloud", "dem": "Elevation", "terrain": "Terrain",
              "ortho": "Orthomosaic", "indices": "Indices"}
CHECKS = {  # check name: (what it measures, how to write its value, ">=" / "<=" for its threshold or None)
    "all_geotagged": ("Photos with GPS", "count", ">="), "focal_known": ("Focal length", "focal", None),
    "upright_orientation": ("Photo orientation", "orientation", None),
    "multispectral_complete": ("Photos left out for missing bands", "count", "<="),
    "front_overlap": ("Front overlap", "pct", ">="), "side_overlap": ("Side overlap", "pct", ">="),
    "no_problem_photos": ("Problems found in photos", "count", "<="), "single_camera": ("Cameras in the flight", "count", "<="),
    "min_features": ("Fewest features in a photo", "count", ">="), "pairs_verified": ("Photo pairs matched", "count", ">="),
    "no_isolated_images": ("Photos that match no other", "count", "<="), "registered_fraction": ("Photos aligned", "pct", ">="),
    "reproj_mean_px": ("Mean reprojection error", "px", "<="), "points": ("3D points", "count", ">="),
    "georeferenced": ("Georeferenced", "bool", None), "gcp_control_rmse_m": ("Control point error (RMSE)", "m", "<="),
    "gcp_check_rmse_m": ("Checkpoint error (RMSE)", "m", "<="), "gcp_reproj_px": ("Control point error in the photos", "px", "<="),
    "gap_fraction": ("Surface filled by interpolation", "pct", "<="), "ground_found": ("Surface classified as ground", "pct", ">="),
    "contours": ("Contour lines", "count", ">="), "coverage_m2": ("Mapped area", "area", ">="),
    "calibrated_bands": ("Band calibration", "calibration", None), "ndvi_computed": ("NDVI computed", "bool", None)}
WORDS = {"focal": {"exif_sensor": "from the photo and the sensor size", "exif_35mm": "from the 35 mm equivalent",
                   "default": "unknown, estimated"},
         "calibration": {"relative": "relative", "band_balanced": "balanced between bands", "reflectance": "absolute reflectance"}}
NEEDED = {"focal": "known", "orientation": "upright", "calibration": "balanced or absolute", "bool": "yes"}


def area_text(m2: float) -> str:
    return f"{m2 / 1e4:,.2f} ha" if m2 >= 1e4 else f"{m2:,.0f} m²"


def _shown(v, kind: str) -> str:
    if v is None:
        return "unknown"
    if kind == "bool":
        return "yes" if v else "no"
    if kind == "orientation":
        return "upright" if v == [1] else "rotated in EXIF"
    if kind in WORDS:
        return ", ".join(WORDS[kind].get(x, str(x)) for x in (v if isinstance(v, list) else [v]))
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return _fmt(v)
    if kind == "pct":
        return f"{100 * v:.1f}".removesuffix(".0") + " %"
    if kind == "area":
        return area_text(v)
    return f"{v:,.0f}" if kind == "count" else f"{v:,.{2 if kind == 'px' else 3}f} {kind}"


def describe(c: dict) -> dict:
    """{label, shown, needs}: a check in plain words. Unknown names fall back to the raw ones."""
    label, kind, op = CHECKS.get(c["name"], (c["name"].replace("_", " ").capitalize(), "raw", None))
    if kind == "raw":
        return {"label": label, "shown": _fmt(c["value"]), "needs": _fmt(c["threshold"])}
    if op is None:
        return {"label": label, "shown": _shown(c["value"], kind), "needs": NEEDED[kind]}
    limit = _shown(c["threshold"], kind)
    word = {"all_geotagged": "all ", "single_camera": ""}.get(c["name"], "at least " if op == ">=" else "at most ")
    return {"label": label, "shown": _shown(c["value"], kind), "needs": limit if c["threshold"] == 0 else word + limit}


FIGURES = {  # preview name: (title, one line for someone reading the map)
    "ortho": ("Orthomosaic", "The photos stitched into one map, corrected for terrain."),
    "cameras": ("Camera positions", "Where each photo was taken: white aligned, red left out."),
    "dsm": ("Surface (DSM)", "Height of the top surface: canopy, buildings and ground."),
    "dtm": ("Terrain (DTM)", "Bare-ground height, vegetation and buildings removed."),
    "ndvi": ("NDVI", "Vegetation vigor: higher values mean denser, more active canopy."),
    "ndre": ("NDRE", "Red-edge vigor: sensitive to nitrogen in dense canopy."),
    "slope": ("Slope", "Ground slope from the terrain model."),
    "ponding": ("Ponding", "Low spots where water would collect, by depth."),
    "dense": ("Dense point cloud", "Seen from above."), "sparse": ("Sparse point cloud", "The points used to align the photos, seen from above.")}
FILES = {"ortho": "Orthomosaic", "dsm": "Surface (DSM)", "dtm": "Terrain (DTM)", "ndvi": "NDVI", "ndre": "NDRE",
         "colmap_model": "COLMAP model"}
RAMP = {"turbo": "#30123b,#4662d7,#36aaf9,#1ae4b6,#72fe5e,#c8ef34,#faba39,#f66b19,#ca2a04,#7a0403",  # as in preview.py
        "rdylgn": "#d73027,#fc8d59,#fee08b,#d9ef8b,#91cf60,#1a9850"}


def _fmt(v) -> str:
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:,.3f}".rstrip("0").rstrip(".")
    if isinstance(v, int):
        return f"{v:,}"
    if isinstance(v, dict):
        return ", ".join(f"{k}: {_fmt(x)}" for k, x in v.items())
    if isinstance(v, list):
        return ", ".join(_fmt(x) for x in v) if len(v) <= 8 else f"{len(v)} items"
    return str(v) if v is not None else "—"


def _sentence(s: str | None) -> str:
    s = (s or "").strip().replace(">=", "≥").replace("<=", "≤")
    return s[:1].upper() + s[1:] + ("" if not s or s[-1] in ".!?" else ".")


def _figure(name: str, path: Path, legend: dict | None) -> str:
    title, what = FIGURES.get(name, (name, ""))
    data = base64.b64encode(Path(path).read_bytes()).decode()
    scale = ""
    if legend:
        unit = f" {legend['unit']}" if legend["unit"] else ""
        scale = (f"<div class=\"scale\"><span>{legend['min']:,.2f}{unit}</span>"
                 f"<i style=\"background:linear-gradient(90deg,{RAMP[legend['colormap']]})\"></i><span>{legend['max']:,.2f}{unit}</span></div>")
    return (f'<figure><div class="map"><img src="data:image/png;base64,{data}" alt="{html.escape(title)}: {html.escape(what)}"></div>'
            f"<figcaption><b>{html.escape(title)}</b> {html.escape(what)}{scale}</figcaption></figure>")


def _facts(rows: list[tuple[str, str | None]]) -> str:
    return "".join(f"<div><dt>{html.escape(k)}</dt><dd>{html.escape(v)}</dd></div>" for k, v in rows if v is not None)


def _table(label: str, head: list[str], rows: list[list], num: set[int] = frozenset()) -> str:
    """Escaped cells; the columns in num are aligned as numbers. Scrolls sideways on narrow screens."""
    cls = [' class="n"' if k in num else "" for k in range(len(head))]
    th = "".join(f'<th scope="col"{cls[k]}>{html.escape(h)}</th>' for k, h in enumerate(head))
    tr = "".join("<tr>" + "".join(f"<td{cls[k]}>{html.escape(str(c))}</td>" for k, c in enumerate(r)) + "</tr>" for r in rows)
    return f'<div class="scroll"><table aria-label="{html.escape(label)}"><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table></div>'


def _gcp_table(points: list[dict]) -> str:
    rows = []
    for p in points:
        r = p["residual_m"]
        note = ("the marks disagree between photos" if p["inconsistent_marks"] else "" if r else "mark it in more photos")
        rows.append([p["name"], "checkpoint" if p["type"].startswith("check") else p["type"], p["observations"],
                     *([f"{x:+.3f}" for x in r] if r else ["—"] * 3),
                     "—" if p["reproj_px"] is None else f"{p['reproj_px']:,.1f}", note])
    return _table("Ground control points", ["Point", "Use", "Marks", "East (m)", "North (m)", "Height (m)", "In photos (px)", "Note"], rows,
                  {2, 3, 4, 5, 6})


def to_html(rep: dict, legends: dict | None = None) -> str:
    """The report page: verdict, what failed and its fix, maps, then the detail. One file, no scripts."""
    legends = legends or {}
    s, a, checks = rep["summary"], rep["accuracy"], [{**c, **describe(c)} for c in rep["checks"]]
    failed = [c for c in checks if not c["pass"]]
    n = f"{len(checks)} check{'' if len(checks) == 1 else 's'}"
    status = f"{len(failed)} of {n} failed" if failed else "All checks passed" if checks else "No checks yet"
    lead = ("The run finished with something to review. Read what failed before relying on the maps." if failed else
            "The flight is ready to use." if checks else "Process the flight to get its checks.")
    gps, gcp = a.get("gps_rmse_m") or {}, a.get("gcp") or {}

    def hv(d: dict, h: str, v: str) -> str | None:
        return f"{d[h]:.2f} m / {d[v]:.2f} m" if d.get(h) is not None and d.get(v) is not None else None

    control, checkp = gcp.get("control") or {}, gcp.get("check") or {}
    summary = _facts([
        ("Photos aligned", f"{s['registered']} of {s['photos']}" if s["registered"] is not None else None),
        ("Mapped area", area_text(s["area_m2"]) if s["area_m2"] is not None else None),
        ("Orthomosaic resolution", f"{100 * s['ortho_resolution_m']:.1f} cm/px" if s["ortho_resolution_m"] else None),
        ("Mean reprojection error", f"{a['reproj_mean_px']:.2f} px" if a["reproj_mean_px"] is not None else None),
        ("GPS fit, horizontal / vertical", hv(gps, "horizontal", "vertical")),
        ("Control error, horizontal / vertical", hv(control, "horizontal", "z")),
        ("Checkpoint error, horizontal / vertical", hv(checkp, "horizontal", "z")),
        ("Coordinate system", s["crs"]),
        ("Dense points", f"{a['points_dense']:,}" if a["points_dense"] is not None else None),
        ("Processing time", f"{s['processing_s']:,.0f} s" if s["processing_s"] < 120 else f"{s['processing_s'] / 60:,.1f} min")])
    fixes = "".join(
        f"<li><span class=\"bad\">FAIL</span><div><b>{html.escape(c['label'])}</b> {html.escape(c['shown'])}, needs {html.escape(c['needs'])}"
        f" <span class=\"muted\">({html.escape(STAGE_NAME.get(c['stage'], c['stage']))})</span><p>{html.escape(_sentence(c['fix']))}</p></div></li>"
        for c in failed)
    order = [k for k in FIGURES if k in rep["previews"]] + [k for k in rep["previews"] if k not in FIGURES]
    figs = "".join(_figure(k, rep["previews"][k], legends.get(k)) for k in order if Path(rep["previews"][k]).exists())
    t, v = s.get("terrain") or {}, s.get("vegetation") or {}

    def with_unit(x, unit: str, d: int = 1) -> str | None:
        return None if x is None else f"{x:,.{d}f} {unit}"

    field = _facts([
        ("Median slope", with_unit(t.get("slope_median_pct"), "%")), ("Steepest 10 % above", with_unit(t.get("slope_p90_pct"), "%")),
        ("Area that ponds", area_text(t["ponding_area_m2"]) if t.get("ponding_area_m2") is not None else None),
        ("Ponding volume", with_unit(t.get("ponding_volume_m3"), "m³", 0)), ("Deepest ponding", with_unit(t.get("ponding_max_depth_m"), "m", 2)),
        ("Contour interval", with_unit(t.get("contour_interval_m"), "m", 2)),
        *[(f"{i.upper()} mean (10th to 90th percentile)", f"{v[f'{i}_mean']:.2f} ({v[f'{i}_p10']:.2f} to {v[f'{i}_p90']:.2f})")
          for i in ("ndvi", "ndre") if v.get(f"{i}_mean") is not None],
        ("Vegetation cover", f"{100 * v['vegetation_fraction']:.0f} %" if v.get("vegetation_fraction") is not None else None),
        ("Band calibration", WORDS["calibration"].get(v["calibration"], v["calibration"]) if v.get("calibration") else None)])
    sections = [
        f'<section><h2>What needs attention</h2><ul class="fixes">{fixes}</ul></section>' if fixes else "",
        f'<section><h2>Maps</h2><p class="muted">Reduced previews. The full-resolution files are listed at the end.</p><div class="maps">{figs}</div></section>' if figs else "",
        f'<section><h2>Terrain and vegetation</h2><dl class="facts">{field}</dl></section>' if field else "",
        f"<section><h2>Ground control points</h2><p class=\"muted\">Difference between the surveyed position and the model.</p>{_gcp_table(gcp['points'])}</section>"
        if gcp.get("points") else "",
        "<section><h2>All checks</h2>" + _table("All checks", ["Result", "Stage", "Check", "Value", "Needed"], [
            ["PASS" if c["pass"] else "FAIL", STAGE_NAME.get(c["stage"], c["stage"]), c["label"], c["shown"], c["needs"]] for c in checks]) + "</section>"
        if checks else "",
        '<section class="two"><div><h2>Processing time</h2>' + _table("Processing time", ["Stage", "Time"], [
            [STAGE_NAME.get(k, k), f"{x['elapsed_s']:,.1f} s"] for k, x in rep["stages"].items()], {1}) + "</div>"
        "<div><h2>Camera calibration</h2>" + _table("Camera calibration", ["Parameter", "Value"], [
            [k, f"{x:,.6f}".rstrip("0").rstrip(".") if isinstance(x, float) else _fmt(x)] for k, x in (rep["camera"] or {}).items()], {1}) + "</div></section>",
        "<section><h2>Files</h2>" + _table("Files", ["Product", "Path"], [
            [FILES.get(k, k.replace("_", " ").capitalize()), p] for k, p in rep["outputs"].items()]) + "</section>" if rep["outputs"] else ""]
    body = "\n".join(x for x in sections if x).replace("<td>PASS</td>", '<td class="good">PASS</td>').replace("<td>FAIL</td>", '<td class="bad">FAIL</td>')
    name = Path(rep["project"]).name or rep["project"]
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(name)} · Nadir report</title>
<style>
:root{{color-scheme:light dark;--paper:#fff;--ink:#14202a;--muted:#56636e;--line:#d5dbdf;--pass:#1a7048;--fail:#b3261e;--fail-soft:#fbeceb;--accent:#2448c9}}
@media (prefers-color-scheme:dark){{:root{{--paper:#161c21;--ink:#e6ebee;--muted:#9aa6af;--line:#2f3941;--pass:#5cc994;--fail:#ff8a80;--fail-soft:#3a2220;--accent:#7c9bff}}}}
*{{box-sizing:border-box}} ::selection{{background:var(--accent);color:var(--paper)}}
body{{font:15px/1.5 system-ui,-apple-system,"Segoe UI",Ubuntu,sans-serif;font-variant-numeric:tabular-nums;margin:0 auto;max-width:1080px;padding:32px 24px 64px;color:var(--ink);background:var(--paper)}}
h1{{font-size:26px;line-height:1.25;letter-spacing:-.015em;margin:0;overflow-wrap:anywhere;text-wrap:balance}}
h2{{font-size:18px;letter-spacing:-.005em;margin:0 0 10px}} section{{margin-top:44px}} p{{margin:0}} h2+.muted{{margin:-6px 0 14px}}
.muted{{color:var(--muted)}} .good{{color:var(--pass)}} .bad{{color:var(--fail)}} td.good,td.bad,.fixes .bad{{font-size:12.5px;font-weight:700}}
header .muted{{margin-top:4px;overflow-wrap:anywhere}} .status{{font-size:20px;font-weight:600;margin-top:24px}}
dl.facts{{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:0 28px;margin:0}} header dl.facts{{margin-top:24px}}
dl.facts div{{border-top:1px solid var(--line);padding:9px 0 14px}} dl.facts dt{{font-size:13px;color:var(--muted)}} dl.facts dd{{margin:1px 0 0;font-size:17px;font-weight:600}}
.fixes{{list-style:none;margin:0;padding:0;border-radius:6px;background:var(--fail-soft)}} .fixes li{{display:grid;grid-template-columns:52px minmax(0,1fr);padding:13px 18px;align-items:baseline}}
.fixes li+li{{border-top:1px solid var(--line)}} .fixes p{{margin-top:3px;max-width:75ch}}
.maps{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:26px 20px}} figure{{margin:0;break-inside:avoid}}
.map{{background:#000;border-radius:4px;aspect-ratio:4/3;padding:8px;overflow:hidden}} .map img{{display:block;width:100%;height:100%;object-fit:contain}}
figcaption{{margin-top:8px;font-size:14px;color:var(--muted)}} figcaption b{{color:var(--ink);margin-right:4px}}
.scale{{display:grid;grid-template-columns:auto minmax(60px,180px) auto;gap:8px;align-items:center;margin-top:6px;font-size:13px;color:var(--ink);justify-content:start}} .scale i{{display:block;height:9px;border-radius:2px;width:100%;min-width:60px}}
.two{{display:grid;grid-template-columns:1fr 1fr;gap:44px 40px;align-items:start}}
.scroll{{overflow-x:auto}} table{{border-collapse:collapse;width:100%;font-size:14px}} th,td{{text-align:left;padding:6px 16px 6px 0;border-bottom:1px solid var(--line);vertical-align:top}}
th{{font-size:13px;font-weight:500;color:var(--muted);white-space:nowrap}} [aria-label=Files] td:last-child{{overflow-wrap:anywhere}} .n{{text-align:right;white-space:nowrap}} .n+td:not(.n),.n+th:not(.n){{padding-left:16px}} th:last-child,td:last-child{{padding-right:0}}
@media (max-width:700px){{body{{padding:20px 16px 48px}} .maps,.two{{grid-template-columns:minmax(0,1fr)}} dl.facts{{grid-template-columns:repeat(2,minmax(0,1fr));gap:0 18px}} }}
@media print{{:root{{--paper:#fff;--ink:#000;--muted:#444;--line:#bbb;--pass:#1a7048;--fail:#b3261e;--fail-soft:#fff}} body{{max-width:none;padding:0;font-size:11pt}} section{{margin-top:24px}} tr,.fixes li{{break-inside:avoid}} h2{{break-after:avoid}} .map,.scale i{{print-color-adjust:exact;-webkit-print-color-adjust:exact}}}}
</style></head><body>
<header><h1>{html.escape(name)}</h1>
<p class="muted">Nadir {html.escape(rep['nadir_version'])} quality report · {html.escape(rep['generated'].replace('T', ' '))}</p>
<p class="status {'bad' if failed else 'good' if checks else ''}">{status}</p><p>{lead}</p>
<dl class="facts">{summary}</dl></header>
{body}
</body></html>"""


def run(project: Path) -> dict:
    """Stage 9: previews/*.png, report.json and report.html."""
    started = time.time()
    project = Path(project)
    rep = build(project)
    previews, legends = {}, {}
    for name, rel in [("ortho", "ortho.tif"), ("dsm", "dsm.tif"), ("dtm", "dtm.tif"), ("slope", "slope.tif"),
                      ("ponding", "ponding.tif"), ("ndvi", "ndvi.tif"), ("ndre", "ndre.tif"), ("dense", "dense.ply"),
                      ("sparse", "sparse/sparse.ply")]:
        if (project / rel).exists():
            res = _preview.preview(project / rel, project / "previews" / f"{name}.png")
            previews[name], legends[name] = res["png"], res.get("legend")
    if "ortho" in previews and (project / "sparse" / "reconstruction.json").exists():
        _cameras_on_ortho(project, Path(previews["ortho"]))
        previews["cameras"] = str(project / "previews" / "cameras.png")
    rep["previews"] = previews
    write_json(project / "report.json", rep)
    (project / "report.html").write_text(to_html(rep, legends), encoding="utf-8")
    metrics = {"checks": len(rep["checks"]), "failed": sum(not c["pass"] for c in rep["checks"]),
               "previews": len(previews), "html": str(project / "report.html"), "json": str(project / "report.json")}
    checks = [check("all_outputs", sorted(rep["outputs"]), sorted(OUTPUTS),
                    set(rep["outputs"]) >= {"ortho", "dsm", "dtm", "dense_cloud"},
                    "some products are missing: rerun the pipeline")]
    # no <stage>.json here: report.json is the full machine-readable report (the report always reruns)
    return {"schema": "nadir.stage/1", "stage": "report", "ok": all(c["pass"] for c in checks),
            "elapsed_s": round(time.time() - started, 3), "metrics": metrics, "checks": checks}
