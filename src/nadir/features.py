"""Stage 2 — features: SIFT keypoints + descriptors per image (Lowe 2004; OpenCV's implementation).

Detection runs on a downscaled copy (max side `max_size`); keypoints are stored in full-resolution
pixel coordinates (OpenCV convention: pixel centers at integers)."""

import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .project import check, read_json, write_stage

cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)  # libtiff warns on every vendor TIFF tag

JPEG_FLAGS = {(1, False): cv2.IMREAD_COLOR, (2, False): cv2.IMREAD_REDUCED_COLOR_2,
              (4, False): cv2.IMREAD_REDUCED_COLOR_4, (8, False): cv2.IMREAD_REDUCED_COLOR_8,
              (1, True): cv2.IMREAD_GRAYSCALE, (2, True): cv2.IMREAD_REDUCED_GRAYSCALE_2,
              (4, True): cv2.IMREAD_REDUCED_GRAYSCALE_4, (8, True): cv2.IMREAD_REDUCED_GRAYSCALE_8}


def decode(path, reduce: int = 1, gray: bool = False) -> np.ndarray:
    """8-bit BGR (or gray) photo at 1/reduce scale, size ceil(full / reduce) (a JPEG shrinks in the
    DCT). 16-bit TIFF/PNG bands of multispectral cameras (10-16 bit data) are stretched to 8 bits
    between their 0.1 and 99.9 percentiles: OpenCV's own conversion keeps the top byte, which
    leaves 12-bit data almost black."""
    buf = np.fromfile(path, np.uint8)
    if Path(path).suffix.lower() in (".jpg", ".jpeg"):
        img = cv2.imdecode(buf, JPEG_FLAGS[reduce, gray] | cv2.IMREAD_IGNORE_ORIENTATION)
        if img is None:
            raise ValueError(f"cannot decode {path}")
        return img
    img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"cannot decode {path}")
    if img.dtype != np.uint8:
        lo, hi = np.percentile(img[::4, ::4], [0.1, 99.9])
        img = np.clip((img.astype(np.float32) - lo) * (255 / max(hi - lo, 1e-9)), 0, 255).astype(np.uint8)
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[..., :3]
    if gray != (img.ndim == 2):
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY if gray else cv2.COLOR_GRAY2BGR)
    if reduce > 1:
        h, w = img.shape[:2]
        img = cv2.resize(img, (-(-w // reduce), -(-h // reduce)), interpolation=cv2.INTER_AREA)
    return img


def load_image(path, max_size: int | None = None, dct: bool = False) -> tuple[np.ndarray, float, float]:
    """BGR image with max side <= max_size, plus (sx, sy) = full / returned size. dct: let a JPEG shrink
    2-8x inside the DCT first (far cheaper than decoding 18 MP; slightly different pixels, so SIFT
    keeps the plain path, which its tuning and benchmarks were measured with)."""
    from PIL import Image
    try:
        with Image.open(path) as im:  # header only: the full size, before any decoding
            w0, h0 = im.size
    except Exception:  # noqa: BLE001 — a format Pillow can't read: OpenCV decodes it at full size
        h0, w0 = decode(path).shape[:2]
        max_size = max_size if max_size and max(w0, h0) > max_size else None
    k = max([k for k in (1, 2, 4, 8) if dct and max_size and max(w0, h0) / k >= max_size], default=1)
    img = decode(path, k)
    if max_size and max(img.shape[:2]) > max_size:
        s = max_size / max(h0, w0)
        img = cv2.resize(img, (round(w0 * s), round(h0 * s)), interpolation=cv2.INTER_AREA)
    return img, w0 / img.shape[1], h0 / img.shape[0]


def to_full(xy: np.ndarray, sx: float, sy: float) -> np.ndarray:
    return np.column_stack([(xy[:, 0] + 0.5) * sx - 0.5, (xy[:, 1] + 0.5) * sy - 0.5])


def grid_select(xy: np.ndarray, response: np.ndarray, shape, n: int, cells: int = 80) -> np.ndarray:
    """Indices of the n strongest keypoints spread over a grid of ~`cells` cells (strongest per cell).
    Plain top-n by response piles features on high-contrast areas (tree canopies) and starves the
    low-contrast ones (grass) where neighbors often overlap: 14 -> 533 inliers on an aukerman pair."""
    h, w = shape
    gx = max(1, round(np.sqrt(cells * w / h)))
    gy = max(1, round(cells / gx))
    cell = (np.minimum(xy[:, 1] * gy // h, gy - 1) * gx + np.minimum(xy[:, 0] * gx // w, gx - 1)).astype(int)
    order = np.lexsort((-response, cell))
    rank = np.arange(len(order)) - np.searchsorted(cell[order], cell[order], side="left")
    return order[rank < max(1, n // (gx * gy))]


def extract(path, max_size: int = 2448, n_features: int = 10000) -> dict:
    img, sx, sy = load_image(path, max_size)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create(contrastThreshold=0.01)
    kps = sift.detect(gray, None)
    if kps:
        xy = np.array([k.pt for k in kps])
        kps = [kps[i] for i in grid_select(xy, np.array([k.response for k in kps]), gray.shape, n_features)]
        kps, desc = sift.compute(gray, kps)
    if not kps:
        return {"xy": np.zeros((0, 2), np.float32), "size": np.zeros(0, np.float32), "angle": np.zeros(0, np.float32),
                "desc": np.zeros((0, 128), np.uint8), "rgb": np.zeros((0, 3), np.uint8)}
    xy = np.array([k.pt for k in kps], np.float64)
    ij = np.clip(np.rint(xy).astype(int), 0, [gray.shape[1] - 1, gray.shape[0] - 1])
    return {"xy": to_full(xy, sx, sy).astype(np.float32),
            "size": np.array([k.size for k in kps], np.float32) * np.float32(sx),
            "angle": np.array([k.angle for k in kps], np.float32),
            "desc": np.clip(np.rint(desc), 0, 255).astype(np.uint8),
            "rgb": img[ij[:, 1], ij[:, 0], ::-1].copy()}


def feature_path(project: Path, name: str) -> Path:
    return Path(project) / "features" / f"{name}.npz"


def load(project: Path, name: str) -> dict:
    with np.load(feature_path(project, name)) as z:
        return dict(z)


def memory_bytes() -> float:
    """Physical memory, or what Linux reports available / the container's limit when lower; inf if
    unknown."""
    total = float("inf")
    try:
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):  # Windows has no sysconf
        import ctypes
        if hasattr(ctypes, "windll"):
            class Status(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                            ("avail", ctypes.c_ulonglong), ("pt", ctypes.c_ulonglong), ("pa", ctypes.c_ulonglong),
                            ("vt", ctypes.c_ulonglong), ("va", ctypes.c_ulonglong), ("ve", ctypes.c_ulonglong)]
            st = Status(ctypes.sizeof(Status))
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                total = float(st.total)
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                total = min(total, float(line.split()[1]) * 1024)
    except OSError:
        pass
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            limit = Path(path).read_text().strip()
            if limit.isdigit():
                total = min(total, float(limit))
        except OSError:
            pass
    return total


def run(project: Path, max_size: int = 2448, n_features: int = 10000) -> dict:
    started = time.time()
    project = Path(project)
    images = read_json(project / "images.json")["images"]
    (project / "features").mkdir(exist_ok=True)

    def one(im):
        out = feature_path(project, im["name"])
        stamp = np.array([im["path"], str(os.path.getmtime(im["path"])), str(max_size), str(n_features)])
        if out.exists():  # resumable: reuse features extracted from this exact file and settings
            with np.load(out) as z:
                if "stamp" in z and np.array_equal(z["stamp"], stamp):
                    return len(z["xy"])
        tmp = out.with_suffix(".tmp.npz")
        np.savez(tmp, stamp=stamp, **extract(im["path"], max_size, n_features))
        os.replace(tmp, out)
        with np.load(out) as z:
            return len(z["xy"])

    # SIFT doubles the image for its first octave: ~60 bytes per doubled pixel per thread (measured).
    # Threads are capped so they fit in half the memory (OpenCV releases the GIL).
    w, h = images[0]["width"], images[0]["height"]
    pixels = 4 * w * h * min(1.0, max_size / max(w, h)) ** 2
    workers = max(1, min(8, os.cpu_count() or 1, int(0.5 * memory_bytes() / (60 * pixels))))
    with ThreadPoolExecutor(workers) as pool:
        counts = np.array(list(pool.map(one, images)))
    weak = [im["name"] for im, n in zip(images, counts) if n < 500]
    metrics = {"images": len(images), "features_mean": int(counts.mean()), "features_min": int(counts.min()),
               "max_size": max_size, "n_features": n_features, "weak_images": weak}
    checks = [check("min_features", int(counts.min()), 500, not weak,
                    "low-texture or blurry photos; try a larger --feature-size or reshoot")]
    return write_stage(project, "features", started, metrics, checks)
