"""Operations shared by every access layer (CLI --json, MCP server, Python). Each returns a
JSON-able dict whose "schema" names a versioned contract in schemas.py."""

from pathlib import Path

from . import features, ingest, matching, sfm
from . import preview as _preview
from .project import EXIT_USAGE, NadirError


def inspect_photos(path) -> dict:
    return {"schema": "nadir.inspect/1", **ingest.inspect(path)}


def preview(path, out=None, max_size: int = 1024, dry_run: bool = False) -> dict:
    if not Path(path).exists():
        raise NadirError("not_found", f"{path} does not exist", "pass an artifact path (ply, tif, jpg, png)",
                         exit_code=EXIT_USAGE)
    if dry_run:
        return {"schema": "nadir.preview/1", "png": str(Path(out) if out else _preview.default_out(path)),
                "width": 0, "height": 0, "source": str(path), "dry_run": True}
    return {"schema": "nadir.preview/1", **_preview.preview(path, out, max_size)}


def _summary(schema: str, project: Path, stages: list[dict], outputs: dict) -> dict:
    return {"schema": schema, "project": str(project), "ok": all(s["ok"] for s in stages), "outputs": outputs,
            "metrics": stages[-1]["metrics"],
            "stages": {s["stage"]: {"ok": s["ok"], "elapsed_s": s["elapsed_s"]} for s in stages},
            "checks": [c for s in stages for c in s["checks"]]}


def two_view(a, b, out, dry_run: bool = False) -> dict:
    out = Path(out)
    files = ["images.json", "features/", "matches.npz", "sparse.ply", "previews/sparse.png",
             "ingest.json", "features.json", "matching.json", "two_view.json"]
    if dry_run:
        ingest.list_photos([a, b])
        return {"schema": "nadir.two_view/1", "project": str(out), "ok": True, "dry_run": True,
                "would_write": [str(out / f) for f in files]}
    stages = [ingest.run(out, [a, b]), features.run(out), matching.run(out), sfm.two_view(out)]
    png = _preview.preview(out / "sparse.ply", out / "previews" / "sparse.png")["png"]
    return _summary("nadir.two_view/1", out, stages, {"sparse_ply": str(out / "sparse.ply"), "preview_png": png})


def quality_report(project) -> dict:
    """report.json if the pipeline wrote it, else built now from whatever stages finished."""
    from . import report
    project = Path(project)
    if (project / "report.json").exists():
        from .project import read_json
        return read_json(project / "report.json")
    if not (project / "ingest.json").exists():
        raise NadirError("no_project", f"{project} is not a Nadir project", "run the pipeline first",
                         exit_code=EXIT_USAGE)
    return report.build(project)
