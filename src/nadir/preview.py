"""PNG previews (max side <= 1024 px) of any artifact, so a model with vision can look at it."""

import tempfile
from pathlib import Path

import cv2
import numpy as np

from . import ply
from .features import load_image


def render_cloud(xyz: np.ndarray, rgb: np.ndarray | None = None, size: int = 1024) -> np.ndarray:
    """Top view (looking down -Z, +Y up), higher points drawn last. Colors from RGB or height."""
    xyz = np.asarray(xyz, np.float64)
    lo, hi = xyz[:, :2].min(0), xyz[:, :2].max(0)
    s = (size - 1) / max(float((hi - lo).max()), 1e-9)
    w, h = (np.ceil((hi - lo) * s).astype(int) + 1).clip(1, size)
    u = np.clip(((xyz[:, 0] - lo[0]) * s).astype(int), 0, w - 1)
    v = np.clip(((hi[1] - xyz[:, 1]) * s).astype(int), 0, h - 1)
    if rgb is None:
        z = xyz[:, 2]
        z8 = ((z - z.min()) / max(float(np.ptp(z)), 1e-9) * 255).astype(np.uint8)
        bgr = cv2.applyColorMap(z8[:, None], cv2.COLORMAP_TURBO)[:, 0]
    else:
        bgr = np.asarray(rgb, np.uint8)[:, ::-1]
    order = np.argsort(xyz[:, 2])
    img = np.zeros((h, w, 3), np.uint8)
    img[v[order], u[order]] = bgr[order]
    k = 1 + 2 * int(np.clip(np.sqrt(w * h / max(len(xyz), 1)) / 2, 0, 3))  # fatter dots for sparse clouds
    if k > 1:
        filled = np.zeros((h, w), np.uint8)
        filled[v, u] = 255
        grown = cv2.dilate(img, np.ones((k, k), np.uint8))
        img = np.where(filled[..., None] > 0, img, grown)
    return img


def _fit(img: np.ndarray, max_size: int) -> np.ndarray:
    s = max_size / max(img.shape[:2])
    return cv2.resize(img, (max(1, round(img.shape[1] * s)), max(1, round(img.shape[0] * s))),
                      interpolation=cv2.INTER_AREA) if s < 1 else img


def render_dem(z: np.ndarray, valid: np.ndarray, res: float) -> np.ndarray:
    """Height colors (turbo, 1-99 % stretch) times a hillshade from the northwest."""
    lo, hi = np.percentile(z[valid], [1, 99]) if valid.any() else (0.0, 1.0)
    z8 = ((np.clip(z, lo, hi) - lo) / max(hi - lo, 1e-9) * 255).astype(np.uint8)
    color = cv2.applyColorMap(z8, cv2.COLORMAP_TURBO).astype(np.float32)
    gy, gx = np.gradient(np.where(valid, z, np.median(z[valid]) if valid.any() else 0), res)
    slope, aspect = np.arctan(np.hypot(gx, gy)), np.arctan2(-gx, gy)
    az, alt = np.radians(315), np.radians(45)
    shade = np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect)
    img = color * (0.35 + 0.65 * np.clip(shade, 0, 1))[..., None]
    img[~valid] = 0
    return img.astype(np.uint8), float(lo), float(hi)


# ColorBrewer RdYlGn (Brewer 2002, Apache-2.0), BGR: low vegetation index red, high green
RDYLGN = np.array([[39, 48, 215], [89, 141, 252], [139, 224, 254], [139, 239, 217], [96, 207, 145], [80, 152, 26]],
                  np.float64)


def render_index(v: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Vegetation index colors, 2-98 % stretch (red = low, green = high)."""
    lo, hi = np.percentile(v[valid], [2, 98]) if valid.any() else (0.0, 1.0)
    t = np.clip((v - lo) / max(hi - lo, 1e-9), 0, 1) * (len(RDYLGN) - 1)
    img = np.stack([np.interp(t, np.arange(len(RDYLGN)), RDYLGN[:, c]) for c in range(3)], -1)
    img[~valid] = 0
    return img.astype(np.uint8), float(lo), float(hi)


UNITS = {"dsm": "m", "dtm": "m", "slope": "%", "ponding": "m", "ndvi": "", "ndre": ""}


def render(path: Path, max_size: int = 1024) -> tuple[np.ndarray, dict | None]:
    """The image, and for single-band rasters the color scale it used: {colormap, min, max, unit}."""
    path = Path(path)
    if path.suffix.lower() in (".tif", ".tiff"):
        import rasterio
        with rasterio.open(path) as src:
            if src.crs is not None:  # GeoTIFF: read an overview-sized version
                s = max(1.0, max(src.width, src.height) / max_size)
                shape = (max(1, int(src.height / s)), max(1, int(src.width / s)))
                a = src.read(out_shape=(src.count, *shape))
                if src.count == 1:
                    valid = (a[0] != src.nodata) & np.isfinite(a[0]) if src.nodata is not None else np.isfinite(a[0])
                    index = path.stem in ("ndvi", "ndre")
                    img, lo, hi = (render_index(a[0].astype(np.float64), valid) if index else
                                   render_dem(a[0].astype(np.float64), valid, src.transform.a * s))
                    return img, {"colormap": "rdylgn" if index else "turbo", "min": round(lo, 3), "max": round(hi, 3),
                                 "unit": UNITS.get(path.stem, "")}
                names = list(src.descriptions)
                if a.dtype.kind == "f" and {"nir", "red", "green"} <= set(names):  # reflectance: color infrared
                    bgr = np.stack([a[names.index(b)] for b in ("green", "red", "nir")], -1)
                    scale = np.nanpercentile(bgr, 99, axis=(0, 1)) if np.isfinite(bgr).any() else 1.0
                    return np.clip(np.nan_to_num(bgr / scale) * 255, 0, 255).astype(np.uint8), None
                rgb = np.moveaxis(a[:3], 0, -1)[..., ::-1].copy()
                if src.count == 4:
                    rgb[a[3] == 0] = 0
                return rgb, None
    if path.suffix.lower() == ".ply":
        v = ply.read_ply(path)
        rgb = np.column_stack([v["red"], v["green"], v["blue"]]) if "red" in v.dtype.names else None
        return render_cloud(np.column_stack([v["x"], v["y"], v["z"]]), rgb, max_size), None
    return load_image(path, max_size)[0], None


def default_out(path: Path) -> Path:
    path = Path(path).resolve()
    for d in (path.parent, path.parent.parent):  # inside a nadir project -> <project>/previews/
        if (d / "images.json").exists():
            return d / "previews" / f"{path.stem}.png"
    return Path(tempfile.gettempdir()) / "nadir-previews" / f"{path.stem}.png"


def preview(path: Path, out: Path | None = None, max_size: int = 1024) -> dict:
    max_size = int(np.clip(max_size, 16, 1024))
    img, legend = render(path, max_size)
    img = _fit(img, max_size)
    out = Path(out) if out else default_out(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), img)
    return {"png": str(out), "width": img.shape[1], "height": img.shape[0], "source": str(path),
            **({"legend": legend} if legend else {})}
