"""Synthetic drone flights with a known answer: a textured heightfield seen by pinhole cameras
(optional radial distortion), saved as JPEGs with EXIF focal length and GPS."""

import functools
from pathlib import Path

import cv2
import numpy as np
from PIL import ExifTags, Image

from nadir import geo

ORIGIN = (19.4917, -98.8939, 2250.0)  # Chapingo, Texcoco: lat, lon, ellipsoidal height of the scene origin
EXTENT = 160.0  # m, side of the textured square centered on the origin


def height(x, y):
    """Gentle hills (max slope ~0.4) so a fixed-point ray cast converges."""
    return (3 * np.sin(x / 17) * np.cos(y / 23) + 6 * np.exp(-((x - 10) ** 2 + (y + 5) ** 2) / 450)
            + 1.5 * np.sin((x + y) / 9))


@functools.cache
def texture(n: int = 4096, seed: int = 0) -> np.ndarray:
    """Multi-octave color noise: blobs at every scale, which SIFT likes. Built in place (one
    temporary layer at a time) and cached: tests on small machines must fit in ~1.5 GB."""
    rng = np.random.default_rng(seed)
    img = np.zeros((n, n, 3), np.float32)
    for k in range(3, int(np.log2(n))):
        m = 2 ** k
        layer = cv2.resize(rng.random((m, m, 3), np.float32), (n, n), interpolation=cv2.INTER_CUBIC)
        layer *= k / 10
        img += layer
        del layer
    img -= img.min()
    img *= 255 / img.max()
    out = img.astype(np.uint8)
    out.flags.writeable = False  # shared by every test through the cache
    return out


def look_down(yaw_deg: float = 0.0, tilt_deg=(0.0, 0.0)) -> np.ndarray:
    """World->camera rotation of a nadir camera: image right = east, image up = north at yaw 0."""
    R = np.array([[1.0, 0, 0], [0, -1, 0], [0, 0, -1]])
    yaw = cv2.Rodrigues(np.array([0, 0, np.radians(yaw_deg)]))[0]  # about world up
    tilt = cv2.Rodrigues(np.radians([tilt_deg[0], tilt_deg[1], 0.0]))[0]  # about camera x, y
    return tilt @ R @ yaw.T


def undistort_normalized(xd, k1, k2, iters=20):
    xu = xd.copy()
    for _ in range(iters):
        r2 = (xu ** 2).sum(-1, keepdims=True)
        xu = xd / (1 + k1 * r2 + k2 * r2 ** 2)
    return xu


def render(tex, R, C, f, size=(800, 600), k=(0.0, 0.0), ss=2) -> np.ndarray:
    """BGR image of the heightfield from camera (R, C). Supersampled ss x ss, then area-averaged."""
    w, h = size
    u, v = np.meshgrid((np.arange(w * ss) + 0.5) / ss - 0.5, (np.arange(h * ss) + 0.5) / ss - 0.5)
    xd = np.stack([(u - (w - 1) / 2) / f, (v - (h - 1) / 2) / f], -1)
    xu = undistort_normalized(xd, *k) if any(k) else xd
    d = np.concatenate([xu, np.ones_like(xu[..., :1])], -1) @ R  # rays in world: R^T d_cam
    z = np.zeros(d.shape[:2])
    X = Y = z
    for _ in range(25):  # ray / heightfield intersection by fixed-point iteration on the height
        lam = (C[2] - z) / -d[..., 2]
        X, Y = C[0] + lam * d[..., 0], C[1] + lam * d[..., 1]
        z = height(X, Y)
    n = tex.shape[0]
    mx = ((X + EXTENT / 2) / EXTENT * n - 0.5).astype(np.float32)
    my = ((EXTENT / 2 - Y) / EXTENT * n - 0.5).astype(np.float32)
    img = cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def _dms(deg: float):
    deg = abs(deg)
    d, m = int(deg), int((deg - int(deg)) * 60)
    return (float(d), float(m), round((deg - d - m / 60) * 3600, 6))


def write_photo(path: Path, bgr, lla, focal_mm: float, sensor_w_mm: float, stamp: str,
                make="Nadir", model="SynthCam") -> None:
    img = Image.fromarray(np.ascontiguousarray(bgr[..., ::-1]))
    exif = Image.Exif()
    exif[271], exif[272] = make, model
    ex = exif.get_ifd(ExifTags.IFD.Exif)
    ex[37386], ex[41486], ex[41488], ex[40962], ex[36867] = focal_mm, img.width / sensor_w_mm, 4, img.width, stamp
    gps = exif.get_ifd(ExifTags.IFD.GPSInfo)
    lat, lon, alt = lla
    gps[1], gps[2], gps[3], gps[4] = ("N" if lat >= 0 else "S"), _dms(lat), ("E" if lon >= 0 else "W"), _dms(lon)
    gps[5], gps[6] = 0, float(alt)
    img.save(path, "JPEG", quality=95, exif=exif)


def flight(folder: Path, rows=3, cols=4, spacing=(18.0, 22.0), agl=55.0, f=700.0, size=(800, 600),
           k=(0.0, 0.0), tilt_deg=2.0, seed=0, gps_noise=0.0, exif_focal_scale=1.0, gps_bias=(0.0, 0.0, 0.0)) -> dict:
    """Lawnmower flight (alternating line direction). Returns the ground truth in the scene ENU frame."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    tex = texture(seed=seed)
    sensor_w, focal_mm = 6.0, f * exif_focal_scale * 6.0 / size[0]
    truth = []
    for r in range(rows):
        for c in (range(cols) if r % 2 == 0 else reversed(range(cols))):
            C = np.array([(c - (cols - 1) / 2) * spacing[0], (r - (rows - 1) / 2) * spacing[1], agl])
            R = look_down(180.0 * (r % 2) + rng.normal(0, 2), rng.normal(0, tilt_deg, 2))
            name = f"IMG_{len(truth):04d}.JPG"
            gps = C + np.asarray(gps_bias) + (rng.normal(0, gps_noise, 3) if gps_noise else 0)
            lla = geo.enu_to_lla(ORIGIN, gps)
            write_photo(folder / name, render(tex, R, C, f, size, k), lla, focal_mm, sensor_w,
                        f"2026:10:18 12:{len(truth) // 60:02d}:{len(truth) % 60:02d}")
            truth.append({"name": name, "R": R, "C": C})
    return {"cameras": truth, "f": f, "size": size, "k": k, "origin": ORIGIN}


def project(cam: dict, X: np.ndarray, f: float, size, k) -> tuple[np.ndarray, np.ndarray]:
    """True pixel coordinates (with radial distortion) of scene points and an in-image mask."""
    xc = (X - cam["C"]) @ cam["R"].T
    xn = xc[:, :2] / xc[:, 2:]
    r2 = (xn ** 2).sum(1, keepdims=True)
    px = f * xn * (1 + k[0] * r2 + k[1] * r2 ** 2) + [(size[0] - 1) / 2, (size[1] - 1) / 2]
    inside = (xc[:, 2] > 0) & (px > 20).all(1) & (px[:, 0] < size[0] - 20) & (px[:, 1] < size[1] - 20)
    return px, inside


# ----------------------------------------------------------------------------- multispectral

# Reflectance of bare soil and of full canopy per band: canopy is dark in red, bright in NIR.
REFLECTANCE = {"green": (0.12, 0.09), "red": (0.20, 0.04), "rededge": (0.24, 0.30), "nir": (0.28, 0.50)}
MS_BANDS = list(REFLECTANCE)


def cover(x, y):
    """Vegetation cover 0..1 over the scene (patches tens of meters across)."""
    return np.clip(0.5 + 0.6 * np.sin(x / 11 + 0.5) * np.cos(y / 14 - 0.3), 0, 1)


def true_index(x, y, a="nir", b="red"):
    """Normalized difference (a - b) / (a + b) of the scene at ground point (x, y): the texture
    multiplies every band alike, so it cancels."""
    v = cover(x, y)
    ra = REFLECTANCE[a][0] * (1 - v) + REFLECTANCE[a][1] * v
    rb = REFLECTANCE[b][0] * (1 - v) + REFLECTANCE[b][1] * v
    return (ra - rb) / (ra + rb)


@functools.cache
def reflectance_texture(n: int = 2048) -> np.ndarray:
    """(n, n, 4) float32 reflectance of the scene per band (MS_BANDS order), textured for SIFT."""
    t = cv2.resize(texture()[..., 1], (n, n), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    xs = (np.arange(n) + 0.5) / n * EXTENT - EXTENT / 2
    x, y = np.meshgrid(xs, -xs)
    v = cover(x, y).astype(np.float32)
    out = np.stack([(s * (1 - v) + c * v) * (0.6 + 0.8 * t) for s, c in REFLECTANCE.values()], -1)
    out.flags.writeable = False
    return out


def _xmp_packet(tags: dict) -> bytes:
    attrs = " ".join(f'{k}="{v}"' for k, v in tags.items())
    return ('<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
            '<rdf:Description xmlns:drone-dji="http://www.dji.com/drone-dji/1.0/" '
            f'xmlns:Camera="http://pix4d.com/camera/1.0/" {attrs}/></rdf:RDF></x:xmpmeta>').encode()


def write_band(path: Path, raw: np.ndarray, xmp: dict, lla=None, stamp="2026:10:18 12:00:00", focal_mm=4.0,
               sensor_w_mm=4.0, exif: dict | None = None, ifd0: dict | None = None) -> None:
    """16-bit single-band TIFF with EXIF (focal, GPS) and XMP, like a multispectral camera writes."""
    from PIL import TiffImagePlugin
    img = Image.fromarray(np.ascontiguousarray(raw.astype(np.uint16)))
    info = TiffImagePlugin.ImageFileDirectory_v2()
    info[271], info[272], info[700] = "Nadir", "SynthMS", _xmp_packet(xmp)
    for k, v in (ifd0 or {}).items():
        info[k] = v
    info[34665] = {37386: focal_mm, 41486: img.width / sensor_w_mm, 41488: 4, 40962: img.width, 36867: stamp,
                   **(exif or {})}
    if lla is not None:
        lat, lon, alt = lla
        info[34853] = {1: "N" if lat >= 0 else "S", 2: _dms(lat), 3: "E" if lon >= 0 else "W", 4: _dms(lon),
                       5: 0, 6: float(alt)}
    img.save(path, format="TIFF", tiffinfo=info)


def dji_raw(refl: np.ndarray, gain: float, exposure_us: float, adjust: float, irradiance: float,
            vig_k, center, k: float = 0.3) -> np.ndarray:
    """Forward model of DJI's Mavic 3M guide: raw = black + 2^16 * k * reflectance * gain * exposure *
    irradiance / (SensorGainAdjustment * vignetting(r)), black = 3200 at 16 bits; k is the unknown
    camera / sunlight-sensor conversion, the same for every band."""
    h, w = refl.shape
    x, y = np.meshgrid(np.arange(w), np.arange(h))
    r = np.hypot(x - center[0], y - center[1])
    vig = 1 + sum(c * r ** (i + 1) for i, c in enumerate(vig_k))
    signal = k * refl * gain * exposure_us / 1e6 * irradiance / (adjust * vig)
    return np.clip(np.rint(3200 + signal * 2 ** 16), 0, 65535)


DJI_BANDS = {  # gain, exposure (us), SensorGainAdjustment, irradiance (sunlight sensor), suffix
    "green": (1.6, 1500, 1.08, 1800.0, "G"), "red": (2.0, 1800, 0.93, 1500.0, "R"),
    "rededge": (1.4, 1600, 1.02, 1650.0, "RE"), "nir": (1.0, 1400, 1.0, 1900.0, "NIR")}
# lens/rig misregistration of each band relative to NIR: (dx px, dy px, rotation deg)
DJI_OFFSETS = {"green": (6.0, -4.0, 0.3), "red": (-5.0, 7.0, -0.2), "rededge": (8.0, 3.0, 0.4), "nir": (0.0, 0.0, 0.0)}


def ms_flight(folder: Path, rows=2, cols=3, spacing=(18.0, 22.0), agl=55.0, f=700.0, size=(800, 600), seed=0,
              light_change=0.25) -> dict:
    """DJI-style multispectral flight: 4 band TIFFs per capture with rig misregistration, vignetting,
    per-band gain/exposure and illumination that changes from capture to capture (recorded by the
    sunlight sensor, as on a real flight). Ground truth: true_index(x, y)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    tex = reflectance_texture()
    w, h = size
    center = ((w - 1) / 2, (h - 1) / 2)
    vig_k = [0.0, 0.45 / np.hypot(*center) ** 2]  # 1.45x at the corners
    truth = []
    for r in range(rows):
        for c in (range(cols) if r % 2 == 0 else reversed(range(cols))):
            n = len(truth)
            C = np.array([(c - (cols - 1) / 2) * spacing[0], (r - (rows - 1) / 2) * spacing[1], agl])
            R = look_down(180.0 * (r % 2) + rng.normal(0, 2), rng.normal(0, 2.0, 2))
            img = render(tex, R, C, f, size)
            light = 1 + light_change * rng.uniform(-1, 1)  # clouds: every band alike
            lla = geo.enu_to_lla(ORIGIN, C)
            for k, band in enumerate(MS_BANDS):
                gain, exp_us, adjust, irr, suffix = DJI_BANDS[band]
                dx, dy, rot = DJI_OFFSETS[band]
                A = cv2.getRotationMatrix2D(center, rot, 1.0)
                A[:, 2] += (dx, dy)
                refl = cv2.warpAffine(np.ascontiguousarray(img[..., k]), A, size, flags=cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_REFLECT)
                raw = dji_raw(refl, gain, exp_us, adjust, irr * light, vig_k, center)
                write_band(folder / f"DJI_{n:04d}_MS_{suffix}.TIF", raw, {
                    "drone-dji:BandName": {"rededge": "RedEdge", "nir": "NIR"}.get(band, band.title()),
                    "drone-dji:CaptureUUID": f"capture-{n:04d}", "drone-dji:BlackLevel": 3200,
                    "drone-dji:SensorGain": gain, "drone-dji:ExposureTime": exp_us,
                    "drone-dji:SensorGainAdjustment": adjust, "drone-dji:Irradiance": irr * light,
                    "drone-dji:VignettingData": ", ".join(str(v) for v in vig_k),
                    "drone-dji:CalibratedOpticalCenterX": center[0], "drone-dji:CalibratedOpticalCenterY": center[1]},
                    lla, f"2026:10:18 12:{n // 60:02d}:{n % 60:02d}", focal_mm=f * 6.0 / w, sensor_w_mm=6.0)
            truth.append({"name": f"DJI_{n:04d}_MS_NIR.TIF", "R": R, "C": C, "light": light})
    return {"cameras": truth, "f": f, "size": size, "origin": ORIGIN}
