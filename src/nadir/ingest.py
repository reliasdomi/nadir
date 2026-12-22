"""Stage 1 — ingest: EXIF/XMP of drone photos -> images.json (cameras, initial focal, GPS in local ENU)."""

import functools
import json
import re
import time
from datetime import datetime
from importlib import resources
from pathlib import Path

import numpy as np
from PIL import ExifTags, Image

from . import geo
from .project import EXIT_DATA, EXIT_USAGE, NadirError, check, write_json, write_stage

PHOTO_EXTS = {".jpg", ".jpeg", ".tif", ".tiff", ".png"}
GPS_SIGMA = (5.0, 10.0)  # m, consumer GNSS horizontal/vertical when the photo doesn't say


def list_photos(src) -> list[Path]:
    """A folder (non-recursive) or a list of files -> sorted photo paths."""
    if isinstance(src, (list, tuple)):
        paths = [Path(p) for p in src]
    else:
        src = Path(src)
        # hidden files skipped: macOS writes "._IMG_0001.JPG" metadata twins on FAT/exFAT cards and drives
        paths = sorted(p for p in src.iterdir() if p.suffix.lower() in PHOTO_EXTS and not p.name.startswith(".")) \
            if src.is_dir() else [src]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise NadirError("not_found", f"{len(missing)} path(s) not found", "check the photo paths",
                         where=missing, exit_code=EXIT_USAGE)
    return paths


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


@functools.cache
def _sensor_db() -> dict[str, float]:
    # Sensor widths (mm) from OpenSfM's sensor_data.json, BSD-2 (see data/LICENSE-OpenSfM-sensor-data.txt).
    raw = json.loads(resources.files("nadir").joinpath("data/sensor_data.json").read_text())
    return {_norm(k): v for k, v in raw.items()}


def sensor_width_mm(make: str, model: str) -> float | None:
    db, mk, md = _sensor_db(), _norm(make), _norm(model)
    if mk + md in db:
        return db[mk + md]
    # EXIF "SONY"/"DSC-WX220" vs database "Sony Cybershot DSC WX220": same make prefix, same model suffix.
    hits = {w for k, w in db.items() if md and k.startswith(mk) and k.endswith(md)}
    return hits.pop() if len(hits) == 1 else None


def _dms(v, ref) -> float:
    d = float(v[0]) + float(v[1]) / 60 + float(v[2]) / 3600
    return -d if ref in ("S", "W") else d


def _xmp(im: Image.Image) -> dict:
    """XMP properties as {"ns:Name": "value"}; rdf:Seq/Bag lists are joined with commas."""
    raw = im.info.get("xmp") or b""
    raw = raw.decode("utf-8", "ignore") if isinstance(raw, bytes) else str(raw)
    out = dict(re.findall(r'([\w-]+:\w+)="([^"]*)"', raw))  # [\w-]: namespaces like drone-dji
    out.update(re.findall(r"<([\w-]+:\w+)>([^<]*)</\1>", raw))
    for tag, body in re.findall(r"<([\w-]+:\w+)>\s*<rdf:(?:Seq|Bag|Alt)>(.*?)</rdf:(?:Seq|Bag|Alt)>\s*</\1>", raw, re.S):
        out[tag] = ",".join(v.strip() for v in re.findall(r"<rdf:li[^>]*>([^<]*)</rdf:li>", body))
    return out


def xmp_tag(xmp: dict, name: str):
    """Value of an XMP property by local name, whatever the namespace (Camera:, drone-dji:, ...)."""
    return next((v for k, v in xmp.items() if k.split(":", 1)[1] == name), None)


def band_name(raw: str | None) -> str | None:
    """Spectral band names of multispectral cameras (MicaSense, Parrot Sequoia, DJI) -> blue, green,
    red, rededge, nir, ... ; dual cameras keep the wavelength: 'Red edge-740' -> rededge740."""
    if not raw:
        return None
    s = re.sub(r"[^a-z0-9]", "", raw.lower())
    alias = {"gre": "green", "reg": "rededge", "re": "rededge", "nearinfrared": "nir", "pan": "panchro"}
    return alias.get(s, s)


def _float(d: dict, *keys):
    for k in keys:
        try:
            return float(d[k])
        except (KeyError, ValueError, TypeError):
            pass
    return None


def read_exif(path: Path) -> dict:
    """Metadata of one photo without decoding pixels."""
    with Image.open(path) as im:
        w, h = im.size
        exif = im.getexif()
        ex, gps, xmp = exif.get_ifd(ExifTags.IFD.Exif), exif.get_ifd(ExifTags.IFD.GPSInfo), _xmp(im)
    make, model = str(exif.get(271, "")).strip(" \x00"), str(exif.get(272, "")).strip(" \x00")
    meta = {"name": path.name, "path": str(path.resolve()), "width": w, "height": h, "make": make, "model": model,
            "focal_mm": _float(ex, 37386), "focal35_mm": _float(ex, 41989), "sensor_width_mm": None,
            "time": None, "gps": None, "gps_sigma": None, "orientation": int(exif.get(274, 1))}
    xres, unit = _float(ex, 41486), {2: 25.4, 3: 10.0, 4: 1.0}.get(ex.get(41488, 2))
    if xres and unit:
        meta["sensor_width_mm"] = float(ex.get(40962, w)) / xres * unit
    stamp = ex.get(36867) or exif.get(306)
    if stamp:
        try:
            t = datetime.strptime(str(stamp).strip(" \x00"), "%Y:%m:%d %H:%M:%S").timestamp()
            subsec = re.sub(r"\D", "", str(ex.get(37521, "")))
            meta["time"] = t + float("0." + (subsec or "0"))
        except ValueError:
            pass
    if 2 in gps and 4 in gps:
        alt = _float(gps, 6) or 0.0
        meta["gps"] = [_dms(gps[2], gps.get(1, "N")), _dms(gps[4], gps.get(3, "E")), -alt if gps.get(5) == 1 else alt]
        xy = _float(xmp, "Camera:GPSXYAccuracy", "drone-dji:RtkStdLon")
        z = _float(xmp, "Camera:GPSZAccuracy", "drone-dji:RtkStdHgt")
        meta["gps_sigma"] = [xy or GPS_SIGMA[0], z or GPS_SIGMA[1]]
    meta["rel_alt"] = _float(xmp, "drone-dji:RelativeAltitude")
    meta["band"] = band_name(xmp_tag(xmp, "BandName"))
    if meta["band"]:  # one capture = the simultaneous shots of all bands; else the name minus the band suffix
        meta["capture"] = xmp_tag(xmp, "CaptureUUID") or xmp_tag(xmp, "CaptureId") or path.stem.rsplit("_", 1)[0]
    return meta


def initial_focal(meta: dict) -> tuple[float, str]:
    """Focal length in pixels and where it came from. Self-calibration refines it later."""
    w, h = meta["width"], meta["height"]
    sw = meta["sensor_width_mm"] or sensor_width_mm(meta["make"], meta["model"])
    if meta["focal_mm"] and sw:
        return meta["focal_mm"] / sw * max(w, h), "exif_sensor"
    if meta["focal35_mm"]:  # 35 mm equivalent is defined on the 43.27 mm diagonal
        return meta["focal35_mm"] * np.hypot(w, h) / 43.27, "exif_35mm"
    return 1.2 * max(w, h), "default"  # COLMAP's prior (Schönberger & Frahm 2016)


def camera_key(meta: dict) -> str:
    return f"{meta['make']} {meta['model']} {meta['width']}x{meta['height']} {meta['focal_mm'] or 0:g}mm".strip()


BAND_ORDER = ["blue", "green", "red", "rededge", "nir"]


def _best_band(captures: list[dict], bands: list[str], pairs: int = 4) -> str:
    """Band with the most verified SIFT matches between consecutive captures in mid-flight. Which
    band matches best depends on the scene (red over bare soil and dormant grass, NIR over green
    canopy), so it is measured: ~1 s per band."""
    from .features import extract
    from .matching import match_descriptors, root_sift, verify
    mid = max(0, len(captures) // 2 - pairs // 2)
    sample = captures[mid:mid + pairs + 1]
    score = {}
    for b in bands:
        f = [extract(c[b]["path"], max_size=1224, n_features=4000) for c in sample]
        n = []
        for p, q in zip(f[:-1], f[1:]):
            m = match_descriptors(root_sift(p["desc"]), root_sift(q["desc"]))
            n.append(int(verify(p["xy"][m[:, 0]], q["xy"][m[:, 1]])[1].sum()) if len(m) else 0)
        score[b] = float(np.median(n)) if n else 0.0
    return max(bands, key=lambda b: score[b])


def multispectral(metas: list[dict], primary: str | None = None) -> tuple[list[dict], dict | None]:
    """Multispectral flights: geometry (SfM, dense, DSM) comes from one band, `primary` (default:
    the band that matches best, _best_band); each of its photos lists the other bands of the same
    capture. Photos without a band (a DJI M3M's RGB camera) and incomplete captures are left out."""
    banded = [m for m in metas if m.get("band")]
    if not banded:
        return metas, None
    caps: dict[str, dict] = {}
    for m in banded:
        caps.setdefault(m["capture"], {})[m["band"]] = m
    counts: dict[str, int] = {}
    for c in caps.values():
        for b in c:
            counts[b] = counts.get(b, 0) + 1
    rank = lambda b: (BAND_ORDER.index(b) if b in BAND_ORDER else len(BAND_ORDER), b)  # noqa: E731
    bands = sorted((b for b, n in counts.items() if n >= 0.5 * len(caps)), key=rank)
    full = [c for c in caps.values() if all(b in c for b in bands)]
    if primary and primary not in bands:
        raise NadirError("bad_config", f"band {primary!r} is not in this flight", f"bands: {bands}",
                         exit_code=EXIT_USAGE)
    primary = primary or (_best_band(full, bands) if len(bands) > 1 and len(full) > 1 else bands[0])
    images = [{**c[primary], "bands": {b: c[b]["path"] for b in bands}} for c in full]
    info = {"bands": bands, "primary": primary, "captures": len(full), "incomplete_captures": len(caps) - len(full),
            "ignored_photos": len(metas) - len(banded)}
    return sorted(images, key=lambda m: (m["time"] or 0, m["name"])), info


def run(project: Path, photos, primary_band: str | None = None) -> dict:
    """images.json; for multispectral photos, `primary_band` picks the band that builds the geometry."""
    started = time.time()
    project = Path(project)
    project.mkdir(parents=True, exist_ok=True)
    paths = list_photos(photos)
    if len(paths) < 2:
        raise NadirError("too_few_photos", f"need at least 2 photos, got {len(paths)}",
                         "point to the folder with the flight photos", exit_code=EXIT_DATA)
    metas = sorted((read_exif(p) for p in paths), key=lambda m: (m["time"] or 0, m["name"]))
    metas, ms = multispectral(metas, primary_band)
    if len(metas) < 2:
        raise NadirError("too_few_photos", f"need at least 2 complete captures, got {len(metas)}",
                         "point to the folder with the flight photos", exit_code=EXIT_DATA)
    cameras = {}
    for m in metas:
        key = m["camera"] = camera_key(m)
        if key not in cameras:
            f, src = initial_focal(m)
            cameras[key] = {"width": m["width"], "height": m["height"], "focal_px": f, "focal_source": src,
                            "cx": (m["width"] - 1) / 2, "cy": (m["height"] - 1) / 2, "k1": 0.0, "k2": 0.0}
    geo_ok = [m for m in metas if m["gps"]]
    origin, epsg = None, None
    if geo_ok:
        lla = np.array([m["gps"] for m in geo_ok])
        origin = [float(lla[:, 0].mean()), float(lla[:, 1].mean()), float(lla[:, 2].mean())]
        epsg = geo.utm_epsg(origin[0], origin[1])
        enu = geo.lla_to_enu(origin, lla[:, 0], lla[:, 1], lla[:, 2])
        for m, e in zip(geo_ok, enu):
            m["enu"] = e.tolist()
    for m in metas:
        m.setdefault("enu", None)
    write_json(project / "images.json", {"schema": "nadir.images/1", "origin": origin, "epsg": epsg,
                                         "cameras": cameras, "images": metas, "multispectral": ms,
                                         "inputs": sorted(str(p.resolve()) for p in paths)})
    extent = float(np.ptp(np.array([m["enu"] for m in geo_ok])[:, :2], axis=0).max()) if len(geo_ok) > 1 else 0.0
    metrics = {"images": len(metas), "with_gps": len(geo_ok), "cameras": len(cameras), "epsg": epsg,
               "gps_extent_m": round(extent, 2), "focal_sources": sorted({c["focal_source"] for c in cameras.values()}),
               "multispectral": ms}
    checks = [
        check("all_geotagged", len(geo_ok), len(metas), len(geo_ok) == len(metas),
              "photos without GPS cannot be georeferenced; add GCPs or geotag them"),
        check("focal_known", metrics["focal_sources"], "not default", "default" not in metrics["focal_sources"],
              "camera sensor size unknown; focal starts at 1.2*max(w,h) and relies on self-calibration"),
        check("upright_orientation", sorted({m["orientation"] for m in metas}), [1],
              all(m["orientation"] == 1 for m in metas), "EXIF orientation != 1 is not supported; export unrotated"),
    ]
    if ms:
        left = ms["incomplete_captures"] + ms["ignored_photos"]
        checks.append(check("multispectral_complete", left, 0, left == 0,
                            "photos without a spectral band (RGB camera) or captures missing a band were left out; "
                            "process RGB photos in their own run"))
    return write_stage(project, "ingest", started, metrics, checks)


def _quick_look(path: str) -> dict:
    """Quarter-resolution gray decode (JPEG shrinks in the DCT) -> sharpness, exposure, SIFT for overlap."""
    import cv2
    from .features import decode
    g = decode(path, 4, gray=True)
    kps, desc = cv2.SIFT_create(nfeatures=2000).detectAndCompute(g, None)
    return {"shape": g.shape, "sharpness": float(cv2.Laplacian(g, cv2.CV_32F).var()), "mean": float(g.mean()),
            "over": float((g >= 250).mean()), "under": float((g <= 5).mean()),
            "xy": np.array([k.pt for k in kps], np.float32).reshape(-1, 2), "desc": desc}


def _overlap(a: dict, b: dict) -> tuple[float, float | None]:
    """Fraction of photo b covered by photo a, through a RANSAC homography (flat-ground assumption),
    and the shift of a's center in b's pixels."""
    import cv2
    from .matching import match_descriptors, root_sift
    if a["desc"] is None or b["desc"] is None:
        return 0.0, None
    m = match_descriptors(root_sift(a["desc"]), root_sift(b["desc"]))
    if len(m) < 12:
        return 0.0, None
    H, inl = cv2.findHomography(a["xy"][m[:, 0]], b["xy"][m[:, 1]], cv2.USAC_MAGSAC, 3.0)
    if H is None or inl.sum() < 12:
        return 0.0, None
    h, w = b["shape"]
    rect = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    quad = cv2.perspectiveTransform(rect[None], H)[0]
    try:
        area, _ = cv2.intersectConvexConvex(quad, rect)
    except cv2.error:  # warped outline not convex: degenerate homography
        return 0.0, None
    center = cv2.perspectiveTransform(np.float32([[[w / 2, h / 2]]]), H)[0, 0]
    return float(np.clip(area / (w * h), 0, 1)), float(np.linalg.norm(center - [w / 2, h / 2]))


def inspect(src) -> dict:
    """Pre-flight check of a photo set: cameras, GPS, measured overlap, GSD/height, problem photos."""
    from concurrent.futures import ThreadPoolExecutor
    paths = list_photos(src)
    if len(paths) < 2:
        raise NadirError("too_few_photos", f"need at least 2 photos, got {len(paths)}",
                         "point to the folder with the flight photos", exit_code=EXIT_DATA)
    metas = sorted((read_exif(p) for p in paths), key=lambda m: (m["time"] or 0, m["name"]))
    # ponytail: looks at every photo (~15 ms each); sample past a few thousand
    with ThreadPoolExecutor(8) as pool:
        looks = list(pool.map(lambda m: _quick_look(m["path"]), metas))
    cams: dict[str, dict] = {}
    for m in metas:
        f, src_ = initial_focal(m)
        c = cams.setdefault(camera_key(m), {"key": camera_key(m), "make": m["make"], "model": m["model"],
                                             "width": m["width"], "height": m["height"], "focal_px": round(f, 1),
                                             "focal_source": src_, "count": 0})
        c["count"] += 1
    geo_ok = [k for k, m in enumerate(metas) if m["gps"]]
    enu = np.full((len(metas), 3), np.nan)
    gps = {"with_gps": len(geo_ok), "epsg": None, "extent_m": None, "altitude_m": None}
    if geo_ok:
        lla = np.array([metas[k]["gps"] for k in geo_ok])
        origin = lla.mean(0)
        enu[geo_ok] = geo.lla_to_enu(origin, lla[:, 0], lla[:, 1], lla[:, 2])
        gps.update(epsg=geo.utm_epsg(origin[0], origin[1]),
                   center=[round(float(origin[0]), 7), round(float(origin[1]), 7)],
                   extent_m=np.ptp(enu[geo_ok, :2], axis=0).round(1).tolist(),
                   altitude_m={"min": round(float(lla[:, 2].min()), 1), "max": round(float(lla[:, 2].max()), 1)})
    # front overlap: consecutive photos; side overlap: nearest photo that is not a sequence neighbor
    front, side, gsd = [], [], []
    for k in range(len(metas) - 1):
        ov, shift = _overlap(looks[k], looks[k + 1])
        front.append(ov)
        d = np.linalg.norm(enu[k + 1, :2] - enu[k, :2])
        if shift and shift > 20 and np.isfinite(d) and d > 3:
            gsd.append(d / (shift * metas[k]["width"] / looks[k]["shape"][1]))
    if geo_ok:
        for k in geo_ok:
            dist = np.linalg.norm(enu[:, :2] - enu[k, :2], axis=1)
            dist[max(0, k - 2):k + 3] = np.inf
            j = int(np.nanargmin(dist)) if np.isfinite(dist).any() else None
            if j is not None:
                side.append(_overlap(looks[k], looks[j])[0])
    sharp = np.array([lk["sharpness"] for lk in looks])
    problems = [{"photo": m["name"], "issue": "no_gps"} for m in metas if not m["gps"]]
    for m, lk in zip(metas, looks):
        if lk["sharpness"] < 0.35 * np.median(sharp):
            problems.append({"photo": m["name"], "issue": "blurry", "value": round(float(lk["sharpness"] / np.median(sharp)), 2)})
        if lk["over"] > 0.05 or lk["mean"] > 225:
            problems.append({"photo": m["name"], "issue": "overexposed", "value": round(lk["over"], 3)})
        if lk["under"] > 0.10 or lk["mean"] < 30:
            problems.append({"photo": m["name"], "issue": "underexposed", "value": round(lk["under"], 3)})
    med = lambda a: round(float(np.median(a)), 3) if len(a) else None  # noqa: E731
    overlap = {"front_median": med(front), "front_min": round(min(front), 3) if front else None,
               "side_median": med(side), "pairs_measured": len(front) + len(side)}
    gsd_m = float(np.median(gsd)) if gsd else None
    f0 = next(iter(cams.values()))["focal_px"]
    checks = [
        check("all_geotagged", len(geo_ok), len(metas), len(geo_ok) == len(metas),
              "photos without GPS cannot be georeferenced; add GCPs or geotag them"),
        check("front_overlap", overlap["front_median"], 0.6, (overlap["front_median"] or 0) >= 0.6,
              "low front overlap; re-fly with >=75% front overlap (some areas may not reconstruct)"),
        check("side_overlap", overlap["side_median"], 0.5, (overlap["side_median"] or 0) >= 0.5,
              "low side overlap; re-fly with >=65% side overlap"),
        check("no_problem_photos", len(problems), 0, not problems,
              "remove or reshoot the listed photos (blur, exposure, missing GPS)"),
        check("single_camera", len(cams), 1, len(cams) == 1, "mixed cameras are calibrated separately; fine if intended"),
    ]
    return {"photos": len(metas), "cameras": list(cams.values()), "gps": gps, "overlap": overlap,
            "gsd_cm": round(gsd_m * 100, 2) if gsd_m else None,
            "height_agl_m": round(gsd_m * f0, 1) if gsd_m else None,
            "problems": problems, "ok": all(c["pass"] for c in checks), "checks": checks}
