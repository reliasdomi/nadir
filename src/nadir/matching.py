"""Stage 3 — matching: exhaustive descriptor matching (GPU kernel in match_gpu, else OpenCV's
brute force) with Lowe's ratio test (Lowe 2004) and a mutual-best check, then geometric
verification: RANSAC on the fundamental matrix (Fischler & Bolles 1981; OpenCV USAC with MAGSAC++
scoring, Barath et al. 2020)."""

import time
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from . import features
from .project import check, read_json, write_stage


def root_sift(desc: np.ndarray) -> np.ndarray:
    """RootSIFT (Arandjelović & Zisserman 2012): L1-normalize, sqrt; L2 distance becomes the Hellinger kernel."""
    d = desc.astype(np.float32)
    d /= d.sum(axis=1, keepdims=True) + 1e-7
    return np.sqrt(d)


def match_descriptors(d1: np.ndarray, d2: np.ndarray, ratio: float = 0.8) -> np.ndarray:
    """(K, 2) index pairs (i in d1, j in d2) passing the ratio test whose match is mutual."""
    if len(d1) < 2 or len(d2) < 2:
        return np.zeros((0, 2), np.int32)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    m12 = np.array([(a.queryIdx, a.trainIdx) for a, b in (p for p in bf.knnMatch(d1, d2, k=2) if len(p) == 2)
                    if a.distance < ratio * b.distance], np.int32).reshape(-1, 2)
    cand = np.unique(m12[:, 1])  # mutual check only where it matters: ~8x cheaper than a full reverse pass
    best21 = np.full(len(d2), -1, np.int32)
    back = bf.match(d2[cand], d1)
    best21[cand[[m.queryIdx for m in back]]] = [m.trainIdx for m in back]
    return m12[best21[m12[:, 1]] == m12[:, 0]]


def candidate_pairs(images: list[dict], neighbors: int = 20) -> list[tuple[int, int]]:
    """The k nearest photos by GPS plus the next photo in capture order; photos without GPS try all."""
    n = len(images)
    has = np.array([im["enu"] is not None for im in images])
    pairs = {(i, i + 1) for i in range(n - 1)}
    idx = np.flatnonzero(has)
    if len(idx) >= 2:
        xy = np.array([images[i]["enu"][:2] for i in idx])
        _, nn = cKDTree(xy).query(xy, k=min(neighbors + 1, len(idx)))
        pairs |= {(min(a, b), max(a, b)) for a, row in zip(idx, nn) for b in idx[row[1:]]}
    for i in np.flatnonzero(~has):
        pairs |= {(min(i, j), max(i, j)) for j in range(n) if j != i}
    return sorted((int(a), int(b)) for a, b in pairs)


def verify(x1: np.ndarray, x2: np.ndarray, thresh_px: float = 4.0) -> tuple[np.ndarray | None, np.ndarray]:
    """Fundamental matrix + inlier mask. Thresh is the max epipolar distance in pixels."""
    if len(x1) < 8:
        return None, np.zeros(len(x1), bool)
    F, mask = cv2.findFundamentalMat(x1.astype(np.float64), x2.astype(np.float64), cv2.USAC_MAGSAC,
                                     thresh_px, 0.9999, 10000)
    if F is None or F.shape != (3, 3):
        return None, np.zeros(len(x1), bool)
    return F, mask.ravel().astype(bool)


def load_matches(project: Path) -> dict[tuple[int, int], np.ndarray]:
    with np.load(Path(project) / "matches.npz") as z:  # each z[key] re-reads the file: read once
        pairs, counts, matches = z["pairs"], z["counts"], z["matches"]
    offsets = np.concatenate([[0], np.cumsum(counts)])
    return {(int(i), int(j)): matches[offsets[k]:offsets[k + 1]] for k, (i, j) in enumerate(pairs)}


def run(project: Path, pairs=None, neighbors: int = 20, ratio: float = 0.8, ransac_px: float = 4.0,
        min_inliers: int = 20, device: str = "auto") -> dict:
    """device: "auto" (GPU when there is one), "gpu" or "cpu"; both give the same matches."""
    from concurrent.futures import ThreadPoolExecutor
    from . import match_gpu
    started = time.time()
    project = Path(project)
    images = read_json(project / "images.json")["images"]
    pairs = candidate_pairs(images, neighbors) if pairs is None else [tuple(p) for p in pairs]
    # ponytail: all descriptors in RAM (~4 MB/image); stream from disk past a few thousand images
    feats = [features.load(project, im["name"]) for im in images]
    desc = [root_sift(f["desc"]) for f in feats]
    gpu = device == "gpu" or device == "auto" and match_gpu.available()
    matcher = match_gpu.Matcher(desc) if gpu else None

    def check_pair(i, j, m):
        _, inl = verify(feats[i]["xy"][m[:, 0]], feats[j]["xy"][m[:, 1]], ransac_px)
        return len(m), m[inl] if inl.sum() >= min_inliers else np.zeros((0, 2), np.int32)

    if gpu:  # matching on the GPU, geometric verification on CPU threads at the same time
        with ThreadPoolExecutor(4) as pool:
            futures = [pool.submit(check_pair, i, j, matcher.match(i, j, ratio)) for i, j in pairs]
            results = [f.result() for f in futures]
    else:  # sequential: BFMatcher already uses every core (38 vs 52 ms/pair with 8 threads)
        results = [check_pair(i, j, match_descriptors(desc[i], desc[j], ratio)) for i, j in pairs]
    kept = [(p, m) for p, (_, m) in zip(pairs, results) if len(m)]
    np.savez(project / "matches.npz",
             pairs=np.array([p for p, _ in kept], np.int32).reshape(-1, 2),
             counts=np.array([len(m) for _, m in kept], np.int32),
             matches=np.concatenate([m for _, m in kept]) if kept else np.zeros((0, 2), np.int32))
    linked = {i for p, _ in kept for i in p}
    isolated = [im["name"] for k, im in enumerate(images) if k not in linked]
    inliers = np.array([len(m) for _, m in kept]) if kept else np.zeros(1)
    metrics = {"pairs_tried": len(pairs), "pairs_verified": len(kept), "inliers_median": int(np.median(inliers)),
               "putative_median": int(np.median([n for n, _ in results])) if results else 0, "isolated": isolated,
               "device": "gpu" if gpu else "cpu"}
    checks = [check("pairs_verified", len(kept), 1, len(kept) >= 1, "photos do not overlap; check the flight plan"),
              check("no_isolated_images", len(isolated), 0, not isolated,
                    "these photos match nothing (blur, water, low overlap); they will not be reconstructed")]
    return write_stage(project, "matching", started, metrics, checks)
