"""Ground control points from a text file (same layout as OpenDroneMap's gcp_list.txt):

    EPSG:32614                                   <- CRS: EPSG code, proj string or "WGS84 UTM 14N"
    x y z  px py  image.jpg  [name]              <- one line per observation, spaces or tabs

Pixels follow OpenCV (center of the top-left pixel = 0, 0). A point whose name starts with
"chk" or "check" is a checkpoint: left out of the adjustment, used only to measure accuracy.
Z must use the same vertical datum as the photos' GPS when both are present."""

import re
from pathlib import Path

import numpy as np
from pyproj import CRS, Transformer

from . import bundle, geo
from .project import EXIT_USAGE, NadirError
from .sfm import triangulate


def parse_crs(text: str) -> CRS:
    m = re.match(r"\s*WGS84 UTM (\d+)([NS])\s*$", text, re.I)  # ODM's short form
    if m:
        return CRS.from_epsg((32600 if m.group(2).upper() == "N" else 32700) + int(m.group(1)))
    try:
        return CRS.from_user_input(text.strip())
    except Exception as e:
        raise NadirError("bad_gcp_crs", f"cannot read the GCP CRS line {text.strip()!r}: {e}",
                         "first line must be e.g. 'EPSG:32614' or 'WGS84 UTM 14N'", exit_code=EXIT_USAGE)


def parse(path: Path) -> tuple[CRS, list[dict]]:
    """CRS and points [{name, xyz, check, obs: [(image, px, py)]}] grouped by name (or by xyz)."""
    lines = [ln.split("#")[0].strip() for ln in Path(path).read_text().splitlines()]
    lines = [ln for ln in lines if ln]
    if not lines:
        raise NadirError("empty_gcp_file", f"{path} is empty", "see the format in `nadir agent-guide`",
                         exit_code=EXIT_USAGE)
    crs, points = parse_crs(lines[0]), {}
    for n, ln in enumerate(lines[1:], start=2):
        f = ln.split()
        try:
            x, y, z, px, py = map(float, f[:5])
            image = f[5]
        except (ValueError, IndexError):
            raise NadirError("bad_gcp_line", f"{path}:{n}: expected 'x y z px py image [name]', got {ln!r}",
                             "fix that line", where=[f"{path}:{n}"], exit_code=EXIT_USAGE) from None
        name = f[6] if len(f) > 6 else f"{x:.3f}_{y:.3f}_{z:.3f}"
        pt = points.setdefault(name, {"name": name, "xyz": [x, y, z], "obs": [],
                                      "check": name.lower().startswith(("chk", "check"))})
        pt["obs"].append((image, px, py))
    return crs, list(points.values())


def to_enu(crs: CRS, points: list[dict], origin) -> np.ndarray:
    xyz = np.array([p["xyz"] for p in points], float)
    lon, lat = Transformer.from_crs(crs, 4326, always_xy=True).transform(xyz[:, 0], xyz[:, 1])
    return geo.lla_to_enu(origin, lat, lon, xyz[:, 2])


def observations(points: list[dict], names: list[str], model) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(image index, point index, pixel) for observations on registered photos."""
    index = {n: i for i, n in enumerate(names)}
    rows = [(index[img], k, px, py) for k, p in enumerate(points) for img, px, py in p["obs"]
            if img in index and model.reg[index[img]]]
    if not rows:
        return np.zeros(0, int), np.zeros(0, int), np.zeros((0, 2))
    a = np.array(rows, float)
    return a[:, 0].astype(int), a[:, 1].astype(int), a[:, 2:4]


def locate(model, img, pt, xy, n_points: int) -> tuple[np.ndarray, np.ndarray]:
    """Triangulate each point from its image observations with the model's current cameras."""
    X = np.full((n_points, 3), np.nan)
    counts = np.bincount(pt, minlength=n_points)
    for k in np.flatnonzero(counts >= 2):
        sel = pt == k
        i = img[sel]
        xn = bundle.pixel_to_normalized(xy[sel], model.intr[model.img_model[i]])
        P = np.concatenate([model.R[i], -np.einsum("vij,vj->vi", model.R[i], model.C[i])[:, :, None]], 2)
        X[k] = triangulate(P[None], xn[None])[0]
    return X, counts >= 2


def rmse(d: np.ndarray) -> dict:
    if not len(d):
        return {"count": 0}
    return {"count": len(d), "x": float(np.sqrt((d[:, 0] ** 2).mean())), "y": float(np.sqrt((d[:, 1] ** 2).mean())),
            "z": float(np.sqrt((d[:, 2] ** 2).mean())),
            "horizontal": float(np.sqrt((d[:, :2] ** 2).sum(1).mean())), "total": float(np.sqrt((d ** 2).sum(1).mean()))}


def register(project: Path, path: Path, replace: bool = False) -> dict:
    """Validate a GCP file and store it as <project>/gcp_list.txt (merged with the existing one
    unless `replace`). Returns a summary; the bundle stage applies it."""
    project, path = Path(project), Path(path)
    if not path.is_file():
        raise NadirError("not_found", f"{path} does not exist", "pass the GCP text file", exit_code=EXIT_USAGE)
    crs, points = parse(path)
    target = project / "gcp_list.txt"
    lines = [ln for ln in path.read_text().splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if target.exists() and not replace:
        old = [ln for ln in target.read_text().splitlines() if ln.strip() and not ln.strip().startswith("#")]
        if parse_crs(old[0]) != crs:
            raise NadirError("gcp_crs_mismatch", f"the project's GCPs use {old[0]!r}, the new file {lines[0]!r}",
                             "convert the file to the same CRS or pass replace", exit_code=EXIT_USAGE)
        lines = old + [ln for ln in lines[1:] if ln not in old]
    project.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n")
    crs, points = parse(target)
    unknown = []
    if (project / "images.json").exists():
        from .project import read_json
        names = {im["name"] for im in read_json(project / "images.json")["images"]}
        unknown = sorted({img for p in points for img, _, _ in p["obs"] if img not in names})
    return {"schema": "nadir.gcp/1", "project": str(project), "file": str(target), "crs": crs.to_string(),
            "points": len(points), "control": sum(not p["check"] for p in points),
            "check": sum(p["check"] for p in points), "observations": sum(len(p["obs"]) for p in points),
            "unknown_images": unknown}


def locate_in_photos(project: Path, xyz, crs: str, max_photos: int = 20) -> dict:
    """Where a surveyed point should appear in each registered photo (with the current cameras),
    most central first: lets a person or an agent find the target before marking it precisely."""
    from . import sfm
    project = Path(project)
    if not (project / "sparse" / "model.npz").exists():
        raise NadirError("no_model", f"{project} has no reconstruction yet", "run the pipeline through bundle first",
                         exit_code=EXIT_USAGE)
    from .project import read_json
    data = read_json(project / "images.json")
    model = sfm.load_model(project)
    origin = sfm.frame_of(project)[0]
    X = to_enu(parse_crs(crs), [{"xyz": list(map(float, xyz))}], origin)[0]
    reg = np.flatnonzero(model.reg)
    px = bundle.project(model.intr[model.img_model[reg]], model.R[reg], model.C[reg], np.tile(X, (len(reg), 1)))
    depth = np.einsum("mij,mj->mi", model.R[reg], X - model.C[reg])[:, 2]
    rows = []
    for k, i in enumerate(reg):
        im = data["images"][i]
        w, h = im["width"], im["height"]
        if depth[k] > 0 and 0 <= px[k, 0] <= w - 1 and 0 <= px[k, 1] <= h - 1:
            r = float(np.hypot((px[k, 0] - w / 2) / w, (px[k, 1] - h / 2) / h))
            rows.append({"image": im["name"], "px": round(float(px[k, 0]), 1), "py": round(float(px[k, 1]), 1),
                         "from_center": round(r, 3)})
    rows.sort(key=lambda r: r["from_center"])
    return {"schema": "nadir.gcp_locate/1", "project": str(project), "crs": crs, "xyz": list(map(float, xyz)),
            "photos": rows[:max_photos], "visible_in": len(rows)}
