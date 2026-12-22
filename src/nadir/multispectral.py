"""Multispectral cameras: radiometric calibration, band alignment and the `indices` stage.

Geometry comes from one band (ingest picks it); the other bands of each capture are mapped onto
it by a homography, calibrated and orthorectified with the same seamlines (ortho stage), giving
reflectance.tif. This stage turns it into vegetation indices: ndvi.tif, ndre.tif.

Radiometric calibration, from each maker's public documentation:
- DJI (Mavic 3M Image Processing Guide v1.0, 2023): signal = (I - black) / (gain * exposure) with
  I and black normalized by 2^bits, vignetting x (1 + k0 r + ... + k5 r^6); reflectance is
  proportional to signal * SensorGainAdjustment / Irradiance (sunlight sensor) with one unknown
  factor common to all bands, so NDVI/NDRE are exact.
- MicaSense and Parrot Sequoia (Pix4D "Camera" XMP tags; MicaSense imageprocessing, MIT,
  micasense/image.py): radiance = a1 / 2^bits * (I - black) / (V(x, y) * gain * exposure *
  (1 + a2 y / exposure - a3 y)), V = radial or 2-D vignetting polynomial; reflectance =
  pi * radiance / horizontal irradiance (DLS). Sequoia files carry no a1 nor a documented
  irradiance: they stay relative.
Black level is subtracted before the vignetting correction (vignetting attenuates light; the
black level is an electronic offset).

Band alignment: ECC maximization (Evangelidis & Psarakis 2008) on gradient magnitudes, coarse to
fine, as in MicaSense's imageutils.align (MIT) and step 4 of DJI's guide; DJI's per-band
"CalibratedHMatrix" seeds it."""

import math
import time
from pathlib import Path

import cv2
import numpy as np
import rasterio
from PIL import ExifTags, Image

from . import dem, features  # noqa: F401  (features also quiets libtiff's warnings on vendor TIFF tags)
from .ingest import _float, _xmp, xmp_tag
from .project import check, log, read_json, write_json, write_stage

LEVELS = ("reflectance", "band_balanced", "relative")  # best first


def _floats(s) -> list[float]:
    return [float(v) for v in str(s).replace(",", " ").split()] if s not in (None, "") else []


def radiometry(path) -> dict:
    """Calibration parameters of one band image from its EXIF/XMP."""
    with Image.open(path) as im:
        exif, xmp = im.getexif(), _xmp(im)
        ex = exif.get_ifd(ExifTags.IFD.Exif)
        w, h = im.size
    bits = exif.get(258, 16)
    bits = int(bits[0] if isinstance(bits, tuple) else bits)
    black = _float(xmp, "drone-dji:BlackLevel")
    if black is None:
        bl = exif.get(50714) or ex.get(50714)
        black = float(np.mean(bl)) if bl is not None else 0.0
    exposure = _float(xmp, "drone-dji:ExposureTime")  # microseconds
    exposure = exposure / 1e6 if exposure else float(ex.get(33434) or exif.get(33434) or 1.0)
    gain = _float(xmp, "drone-dji:SensorGain")
    if gain is None:
        iso = ex.get(34867) or ex.get(34855) or exif.get(34867) or exif.get(34855)
        gain = float(iso[0] if isinstance(iso, tuple) else iso) / 100 if iso else 1.0
    p = {"size": (w, h), "bits": bits, "black": black, "exposure": exposure, "gain": gain, "vignetting": None,
         "scale": None, "absolute": False, "row": None, "irradiance": None, "H": None}
    dji_k = _floats(xmp_tag(xmp, "VignettingData"))
    if dji_k:  # DJI: multiply by the polynomial
        center = (_float(xmp, "drone-dji:CalibratedOpticalCenterX") or (w - 1) / 2,
                  _float(xmp, "drone-dji:CalibratedOpticalCenterY") or (h - 1) / 2)
        p["vignetting"] = ("dji", center, dji_k)
    elif xmp_tag(xmp, "VignettingPolynomial"):  # MicaSense radial: divide
        p["vignetting"] = ("radial", tuple(_floats(xmp_tag(xmp, "VignettingCenter"))),
                           _floats(xmp_tag(xmp, "VignettingPolynomial")))
    elif xmp_tag(xmp, "VignettingPolynomial2D"):  # Sequoia, MicaSense RedEdge-P: divide
        p["vignetting"] = ("2d", _floats(xmp_tag(xmp, "VignettingPolynomial2DName")),
                           _floats(xmp_tag(xmp, "VignettingPolynomial2D")))
    adjust = _float(xmp, "drone-dji:SensorGainAdjustment")
    if adjust is not None:  # DJI: bands balanced against the NIR module, sunlight sensor x its own balance
        p["scale"], p["irradiance"] = adjust, _float(xmp, "drone-dji:Irradiance")
        p["H"] = _floats(xmp_tag(xmp, "CalibratedHMatrix")) or None
    elif xmp_tag(xmp, "RadiometricCalibration"):  # MicaSense: absolute radiance
        a1, a2, a3 = _floats(xmp_tag(xmp, "RadiometricCalibration"))[:3]
        p["scale"], p["row"], p["absolute"] = a1 * math.pi, (a2, a3), True  # pi: radiance -> reflectance
        e = xmp_tag(xmp, "HorizontalIrradiance") or xmp_tag(xmp, "SpectralIrradiance") or xmp_tag(xmp, "Irradiance")
        if e:
            unit = xmp_tag(xmp, "IrradianceScaleToSIUnits")
            p["irradiance"] = float(e) * (float(unit) if unit else 0.01 if xmp_tag(xmp, "HorizontalIrradiance") else 1.0)
    return p


def level(params: list[dict]) -> str:
    """How far the calibration goes, for a set of band images."""
    if not all(p["scale"] is not None and p["irradiance"] for p in params):
        return "relative"
    return "reflectance" if all(p["absolute"] for p in params) else "band_balanced"


def vignetting(p: dict) -> np.ndarray | None:
    """Per-pixel factor that multiplies the black-subtracted signal (None: no model in the file)."""
    if p["vignetting"] is None:
        return None
    w, h = p["size"]
    x, y = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    kind, a, k = p["vignetting"]
    if kind == "2d":
        poly = sum(c * (x / w) ** a[2 * i] * (y / h) ** a[2 * i + 1] for i, c in enumerate(k))
        return (1 / poly).astype(np.float32)
    r = np.hypot(x - a[0], y - a[1])
    poly = 1 + sum(c * r ** (i + 1) for i, c in enumerate(k))
    return (poly if kind == "dji" else 1 / poly).astype(np.float32)


def calibrate(raw: np.ndarray, p: dict, vig: np.ndarray | None = None) -> np.ndarray:
    """Band image -> reflectance (level 'reflectance'), reflectance x a factor common to all bands
    ('band_balanced'), or exposure/vignetting-normalized signal ('relative')."""
    s = np.maximum(raw.astype(np.float32) - np.float32(p["black"]), 0) / np.float32(2 ** p["bits"])
    if vig is not None:
        s *= vig
    t = p["exposure"]
    if p["row"] is not None:  # MicaSense rows read out at different times
        a2, a3 = p["row"]
        y = np.arange(raw.shape[0], dtype=np.float32)[:, None]
        s /= 1 + a2 * y / t - a3 * y
    s /= np.float32(p["gain"] * t)
    if p["scale"] is not None:
        s *= np.float32(p["scale"])
    if p["irradiance"]:
        s /= np.float32(p["irradiance"])
    return s


def _gradient(img: np.ndarray) -> np.ndarray:
    """Gradient magnitude of a locally normalized image: edges match across bands even where the
    brightness order flips (vegetation: dark in red, bright in NIR)."""
    img = img.astype(np.float32)
    mean = cv2.GaussianBlur(img, (0, 0), 8)
    sd = np.sqrt(np.maximum(cv2.GaussianBlur(img * img, (0, 0), 8) - mean * mean, 1e-12))
    n = (img - mean) / sd
    return cv2.addWeighted(np.abs(cv2.Sobel(n, cv2.CV_32F, 1, 0, ksize=5)), 0.5,
                           np.abs(cv2.Sobel(n, cv2.CV_32F, 0, 1, ksize=5)), 0.5, 0)


def ecc_homography(ref: np.ndarray, img: np.ndarray, H0: np.ndarray | None = None,
                   levels: int | None = None) -> tuple[np.ndarray, float]:
    """Homography mapping ref pixels -> img pixels (img(H x) ~ ref(x)) and the final correlation.
    Coarse to fine: each level doubles the resolution (Evangelidis & Psarakis 2008). Without H0,
    starts from the translation found by phase correlation (Kuglin & Hines 1975): band offsets
    reach 150 px in close shots, beyond ECC's reach from identity."""
    levels = levels if levels is not None else max(0, int(math.log2(max(ref.shape) / 300)))
    if H0 is None:
        a, b = _gradient(ref), _gradient(img)
        if a.shape == b.shape:
            (dx, dy), _ = cv2.phaseCorrelate(a, b, cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F))
            H0 = np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1.0]])
    S = np.diag([2.0 ** levels, 2.0 ** levels, 1.0])
    H = np.linalg.inv(S) @ (np.eye(3) if H0 is None else H0) @ S
    pyr = [(ref.astype(np.float32), img.astype(np.float32))]
    for _ in range(levels):
        a, b = pyr[0]
        pyr.insert(0, (cv2.resize(a, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA),
                       cv2.resize(b, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)))
    cc = 0.0
    up = np.array([[1, 1, 2], [1, 1, 2], [0.5, 0.5, 1]])
    for k, (a, b) in enumerate(pyr):
        warp = (H / H[2, 2]).astype(np.float32)
        try:
            cc, warp = cv2.findTransformECC(_gradient(a), _gradient(b), warp, cv2.MOTION_HOMOGRAPHY,
                                            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6), None, 1)
            H = warp.astype(np.float64)
        except cv2.error:  # did not converge at this level: keep the previous estimate
            pass
        if k < levels:
            H = H * up
    return H, float(cc)


def panel_region(img: np.ndarray, frac: float = 1 / 14) -> np.ndarray:
    """Mask of the reflectance panel in a calibrated band image of a panel shot: the most uniform
    bright window (lowest coefficient of variation among windows brighter than the image median),
    then its pixels within 5 % of the window's median (drops the panel's edges and any glare)."""
    k = max(9, int(min(img.shape) * frac)) | 1
    f = img.astype(np.float64)
    mean = cv2.blur(f, (k, k))
    sd = np.sqrt(np.maximum(cv2.blur(f * f, (k, k)) - mean * mean, 0))
    cv = np.where(mean > np.median(f), sd / np.maximum(mean, 1e-12), np.inf)
    cv[:k // 2], cv[-(k // 2):], cv[:, :k // 2], cv[:, -(k // 2):] = np.inf, np.inf, np.inf, np.inf
    r, c = np.unravel_index(np.argmin(cv), cv.shape)
    win = f[r - k // 2:r + k // 2 + 1, c - k // 2:c + k // 2 + 1]
    med = np.median(win)
    mask = np.zeros(img.shape, bool)
    mask[r - k // 2:r + k // 2 + 1, c - k // 2:c + k // 2 + 1] = np.abs(win - med) <= 0.05 * med
    return mask


def panel_factors(panel: dict) -> dict:
    """Empirical line with one target (Smith & Milton 1999), the panel method MicaSense documents:
    per band, factor = panel albedo / calibrated value measured on the panel, so that
    factor x calibrated value = reflectance for the whole flight. panel: {"images": [band files of
    one panel capture], "albedo": {band: value} or one value for every band}."""
    from .ingest import read_exif
    albedo = panel["albedo"]
    out = {}
    for path in panel["images"]:
        band = read_exif(Path(path))["band"]
        a = albedo.get(band) if isinstance(albedo, dict) else float(albedo)
        if band is None or a is None:
            continue
        p = radiometry(path)
        img = calibrate(_read(path), p, vignetting(p))
        mask = panel_region(img)
        value = float(img[mask].mean())
        out[band] = {"factor": float(a) / value, "albedo": float(a), "panel_value": value,
                     "panel_pixels": int(mask.sum()), "image": str(path)}
    return out


def align(project: Path, samples: int = 8, panel: dict | None = None) -> dict:
    """bands.json: per band, the homography primary pixels -> band pixels (median over a few
    captures spread through the flight; the lenses are rigid and the scene is far, so one matrix
    per band holds), the calibration level and the 99th percentile of calibrated values (display
    scale). Reused while the photos don't change."""
    project = Path(project)
    data = read_json(project / "images.json")
    ms, images, out = data["multispectral"], data["images"], project / "bands.json"
    if out.exists() and read_json(out).get("inputs") == data.get("inputs") and read_json(out).get("panel_input") == panel:
        return read_json(out)
    factors = panel_factors(panel) if panel else {}
    primary = ms["primary"]
    picks = [images[i] for i in np.linspace(0, len(images) - 1, min(samples, len(images))).round().astype(int)]
    params = {b: [radiometry(im["bands"][b]) for im in picks] for b in ms["bands"]}
    result = {"schema": "nadir.bands/1", "primary": primary, "inputs": data.get("inputs"), "bands": {},
              "panel_input": panel}
    for b in ms["bands"]:
        Hs, ccs, p99 = [], [], []
        for im, p, pp in zip(picks, params[b], params[primary]):
            img = _read(im["bands"][b])
            p99.append(float(np.percentile(calibrate(img, p, vignetting(p))[::4, ::4], 99)))
            if b == primary:
                Hs.append(np.eye(3))
                ccs.append(1.0)
                continue
            H0 = None
            if p["H"] and pp["H"]:  # DJI: both map their real image plane to the designed one
                H0 = np.linalg.inv(np.reshape(p["H"], (3, 3))) @ np.reshape(pp["H"], (3, 3))
            H, cc = ecc_homography(_read(im["bands"][primary]), img, H0)
            Hs.append(H / H[2, 2])
            ccs.append(cc)
        good = [H for H, cc in zip(Hs, ccs) if cc >= 0.5 * max(ccs)]
        f = factors.get(b, {}).get("factor", 1.0)
        result["bands"][b] = {"H": np.median(np.stack(good), axis=0).tolist(),
                              "correlation": round(float(np.median(ccs)), 3), "level": level(params[b]),
                              "p99": float(np.median(p99)) * f, "factor": f, "panel": factors.get(b)}
    base = min((v["level"] for v in result["bands"].values()), key=LEVELS.index)
    # with a panel on every band the values are reflectance; light changes between photos are still
    # only corrected if a sunlight sensor recorded them (base level), so ortho keeps its relative gains then
    result["base_level"] = base
    result["level"] = "reflectance" if factors and set(factors) >= set(ms["bands"]) else base
    result["calibration_method"] = "panel" if result["level"] == "reflectance" and factors else "metadata"
    write_json(out, result)
    return result


def _read(path) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"cannot decode {path}")
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


class Stack:
    """Calibrated bands of capture i resampled onto its primary photo's pixel grid at 1/k scale
    (float32, H x W x bands), cached like ortho.Photos."""

    def __init__(self, images: list[dict], bands: dict, k: int, keep: int = 12):
        import threading
        self.images, self.k, self.keep, self.cache, self.vig = images, k, keep, {}, {}
        self.lock = threading.RLock()  # ortho renders tiles on threads; small photos, so just serialize
        self.names = list(bands["bands"])
        self.H = {b: np.array(v["H"]) for b, v in bands["bands"].items()}
        self.p99 = np.array([v["p99"] for v in bands["bands"].values()], np.float32)
        self.factor = {b: v.get("factor", 1.0) for b, v in bands["bands"].items()}

    def band(self, i: int, b: str) -> np.ndarray:
        path = self.images[i]["bands"][b]
        p = radiometry(path)
        key = (b, p["vignetting"] and str(p["vignetting"]))
        if key not in self.vig:  # same lens model for every photo of a band
            self.vig[key] = vignetting(p)
        return calibrate(_read(path), p, self.vig[key]) * np.float32(self.factor[b])

    def __getitem__(self, i: int) -> np.ndarray:
        with self.lock:
            return self._get(i)

    def _get(self, i: int) -> np.ndarray:
        if i in self.cache:
            self.cache[i] = self.cache.pop(i)
            return self.cache[i]
        if len(self.cache) >= self.keep:  # ponytail: LRU; float stacks are ~5x an RGB photo
            self.cache.pop(next(iter(self.cache)))
        w, h = self.images[i]["width"], self.images[i]["height"]
        size = (-(-w // self.k), -(-h // self.k))
        sx, sy = size[0] / w, size[1] / h  # full -> reduced pixels, centers at integers (ortho.Photos.to_reduced)
        S = np.array([[sx, 0, 0.5 * sx - 0.5], [0, sy, 0.5 * sy - 0.5], [0, 0, 1]])
        layers = []
        for b in self.names:
            M = self.H[b] @ np.linalg.inv(S)  # reduced primary pixel -> full band pixel
            layers.append(cv2.warpPerspective(self.band(i, b), M, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                              borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan))
        self.cache[i] = np.dstack(layers)
        return self.cache[i]

    def composite(self, i: int) -> np.ndarray:
        """8-bit false color for the RGB orthomosaic: color infrared (R = NIR, G = red, B = green)
        when those bands exist, else the first three; scaled by flight-wide 99th percentiles."""
        idx = [self.names.index(b) for b in ("green", "red", "nir") if b in self.names]
        if len(idx) < 3:
            idx = (list(range(len(self.names))) * 3)[:3]
        s = self[i][..., idx] / self.p99[idx]  # BGR order: green, red, nir
        return np.clip(np.nan_to_num(s) * 255, 0, 255).astype(np.uint8)


INDICES = {"ndvi": ("nir", "red"), "ndre": ("nir", "rededge")}  # normalized differences (a - b) / (a + b)


def run(project: Path, vegetation_ndvi: float = 0.4) -> dict:
    """Stage `indices`: ndvi.tif (Rouse et al. 1974) and ndre.tif (Gitelson & Merzlyak 1994) from
    reflectance.tif, block by block. Nothing to do for RGB flights."""
    started = time.time()
    project = Path(project)
    if not (project / "reflectance.tif").exists():
        return write_stage(project, "indices", started, {"computed": [], "note": "no multispectral bands"}, [])
    bands_info = read_json(project / "bands.json")
    level_ = bands_info["level"]
    with rasterio.open(project / "reflectance.tif") as src:
        names = list(src.descriptions)
        todo = {n: (names.index(a) + 1, names.index(b) + 1) for n, (a, b) in INDICES.items() if a in names and b in names}
        profile = {**src.profile, "count": 1, "nodata": dem.NODATA, "predictor": 3}
        dsts = {n: rasterio.open(project / f"{n}.tif", "w", **profile) for n in todo}
        sample = {n: [] for n in todo}
        try:
            for _, win in src.block_windows(1):
                for n, (a, b) in todo.items():
                    ra, rb = src.read(a, window=win), src.read(b, window=win)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        v = (ra - rb) / (ra + rb)
                    ok = np.isfinite(v)
                    sample[n].append(v[ok][::7])  # ponytail: statistics on every 7th valid cell
                    dsts[n].write(np.where(ok, v, dem.NODATA).astype(np.float32), 1, window=win)
        finally:
            for d in dsts.values():
                d.close()
    metrics: dict = {"computed": list(todo), "calibration": level_, "bands": names,
                     "calibration_method": bands_info.get("calibration_method", "metadata")}
    for n in todo:
        v = np.concatenate(sample[n]) if sample[n] else np.zeros(1)
        metrics[n] = {"mean": round(float(v.mean()), 3), "p10": round(float(np.percentile(v, 10)), 3),
                      "p50": round(float(np.percentile(v, 50)), 3), "p90": round(float(np.percentile(v, 90)), 3)}
        if n == "ndvi":
            metrics["vegetation_fraction"] = round(float((v > vegetation_ndvi).mean()), 3)
    log.info("indices: %s (%s calibration)", ", ".join(todo) or "none", level_)
    checks = [check("calibrated_bands", level_, "reflectance or band_balanced", level_ != "relative",
                    "values are relative (no irradiance sensor or calibration in the files): indices rank the "
                    "field correctly but are not comparable with other flights; fly with the sunlight/DLS sensor"),
              check("ndvi_computed", "ndvi" in todo, True, "ndvi" in todo, "NDVI needs red and NIR bands")]
    return write_stage(project, "indices", started, metrics, checks)
