"""Block processing (split-merge) for flights too large for one incremental reconstruction.

Split: photos are clustered by GPS position (k-means) into blocks of ~`size` core photos; each block
also takes every photo strongly matched to its core (one ring of the match graph), so neighboring
blocks share photos. Each block is reconstructed on its own (incremental SfM in a sub-project under
<project>/blocks/), the blocks are chained by similarity transforms estimated on their shared camera
centers (a maximum spanning tree of the block graph, heaviest overlap first), and the merged poses
seed one global triangulation of the global tracks plus a global bundle adjustment. Like OpenSfM's
split-merge (Mapillary, BSD-2: submodels by GPS clustering, aligned on shared shots) and COLMAP's
hierarchical mapper (Schönberger & Frahm 2016: clusters with overlap, merged by similarity, then a
global BA); the code is our own.

Later stages reuse the partition (`<project>/blocks.json`): dense fusion and the DEM run block by
block, each owning the Voronoi cell of its core centroid, so memory stays bounded by a block."""

import os
import shutil
import time
from pathlib import Path

import numpy as np

from . import bundle, features, sfm
from .matching import load_matches
from .project import EXIT_DATA, NadirError, log, read_json, write_json

AUTO_MIN_PHOTOS = 300  # flights larger than this are split by default
DEFAULT_SIZE = 150  # core photos per block


def partition(xy: np.ndarray, matches: dict, size: int, ring_inliers: int = 100, seed: int = 0) -> list[dict]:
    """Blocks {core, members, center} from photo positions xy (N,2): k-means cores, members = core +
    photos with >= ring_inliers verified matches to a core photo."""
    from scipy.cluster.vq import kmeans2
    n = len(xy)
    k = max(1, int(np.ceil(n / size)))
    if k == 1:
        return [{"core": list(range(n)), "members": list(range(n)), "center": xy.mean(0).tolist()}]
    _, label = kmeans2(xy, k, minit="++", rng=seed)
    strong = [(i, j) for (i, j), m in matches.items() if len(m) >= ring_inliers]
    blocks = []
    for b in range(k):
        core = set(np.flatnonzero(label == b).tolist())
        if not core:
            continue
        ring = {j for i, j in strong if i in core} | {i for i, j in strong if j in core}
        blocks.append({"core": sorted(core), "members": sorted(core | ring),
                       "center": xy[sorted(core)].mean(0).tolist()})
    return blocks


def owner(xy: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Index of the nearest block center (the Voronoi cell) of each point."""
    d = ((xy[:, None, :] - centers[None]) ** 2).sum(-1)
    return d.argmin(1)


def near_cell(xy: np.ndarray, centers: np.ndarray, b: int, margin: float) -> np.ndarray:
    """Points within `margin` meters of block b's Voronoi cell: the signed distance to the bisector
    with every other center, (|p - c_b|^2 - |p - c_o|^2) / (2 |c_b - c_o|), is at most margin."""
    keep = np.ones(len(xy), bool)
    db = ((xy - centers[b]) ** 2).sum(1)
    for o in range(len(centers)):
        if o != b:
            sep = np.linalg.norm(centers[b] - centers[o])
            keep &= (db - ((xy - centers[o]) ** 2).sum(1)) / (2 * max(sep, 1e-9)) <= margin
    return keep


def load(project: Path) -> dict | None:
    p = Path(project) / "blocks.json"
    return read_json(p) if p.exists() else None


def _link(src: Path, dst: Path) -> None:
    """Hard link (no admin rights needed on Windows, unlike symlinks); copy across volumes."""
    dst.unlink(missing_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def write_subproject(project: Path, folder: Path, data: dict, matches: dict, members: list[int]) -> None:
    """A self-contained project with only `members` (re-indexed): images.json, features, matches."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "features").mkdir(exist_ok=True)
    local = {g: k for k, g in enumerate(members)}
    write_json(folder / "images.json", {**data, "images": [data["images"][g] for g in members]})
    for g in members:
        name = data["images"][g]["name"]
        _link(features.feature_path(project, name), features.feature_path(folder, name))
    kept = [((local[i], local[j]), m) for (i, j), m in matches.items() if i in local and j in local]
    np.savez(folder / "matches.npz", pairs=np.array([p for p, _ in kept], np.int32).reshape(-1, 2),
             counts=np.array([len(m) for _, m in kept], np.int32),
             matches=np.concatenate([m for _, m in kept]) if kept else np.zeros((0, 2), np.int32))


def _align(models: dict, members: dict, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, list]:
    """Chain block models into the frame of the largest one. Returns global R (n,3,3), C (n,3),
    registered mask and the placed blocks in order. A block joins through the placed block it
    shares the most registered photos with (>= 3): similarity on those camera centers."""
    reg = {b: {g: k for k, g in enumerate(members[b]) if models[b].reg[k]} for b in models}
    placed = [max(models, key=lambda b: len(reg[b]))]
    R, C, have = np.tile(np.eye(3), (n, 1, 1)), np.zeros((n, 3)), np.zeros(n, bool)

    def put(b):
        m = models[b]
        for g, k in reg[b].items():
            if not have[g]:  # the first block to place a photo keeps it (its core usually)
                R[g], C[g], have[g] = m.R[k], m.C[k], True

    put(placed[0])
    todo = set(models) - set(placed)
    while todo:
        best = max(((len(set(reg[b]) & set(np.flatnonzero(have))), b) for b in todo), default=(0, None))
        if best[0] < 3:
            log.warning("blocks: %d block(s) share < 3 photos with the rest and are left out", len(todo))
            break
        b = best[1]
        common = sorted(set(reg[b]) & set(np.flatnonzero(have)))
        src = np.array([models[b].C[reg[b][g]] for g in common])
        s, Rs, t, keep = bundle.robust_similarity(src, C[common])
        bundle.transform(models[b], s, Rs, t)
        log.info("blocks: block %d joined on %d shared photos (scale %.3f, %d inliers)", b, len(common), s, keep.sum())
        put(b)
        placed.append(b)
        todo.discard(b)
    return R, C, have, placed


def run_sfm(project: Path, size: int, max_err_px: float = 4.0, min_inliers: int = 30) -> dict:
    """Split -> sfm per block -> align -> merged model in project/sparse (local frame, like sfm.run)."""
    started = time.time()
    project = Path(project)
    data = read_json(project / "images.json")
    images = data["images"]
    if not all(im["enu"] for im in images):
        raise NadirError("blocks_need_gps", "block processing needs GPS on every photo",
                         "process without blocks (config sfm.block_size = 0)", exit_code=EXIT_DATA)
    matches = load_matches(project)
    xy = np.array([im["enu"][:2] for im in images], float)
    parts = partition(xy, matches, size)
    log.info("blocks: %d photos in %d blocks of %s core photos", len(images), len(parts),
             "/".join(str(len(p["core"])) for p in parts))
    models, members = {}, {}
    for b, part in enumerate(parts):
        folder = project / "blocks" / f"b{b:02d}"
        write_subproject(project, folder, data, matches, part["members"])
        try:
            rep = sfm.run(folder, max_err_px, min_inliers, block_size=0)
        except NadirError as e:  # a block that cannot start (no initial pair) is left out
            log.warning("blocks: block %d failed: %s", b, e)
            continue
        models[b], members[b] = sfm.load_model(folder), part["members"]
        part["registered"] = rep["metrics"]["registered"]
        log.info("blocks: block %d: %d/%d photos, %.3f px", b, rep["metrics"]["registered"], len(part["members"]),
                 rep["metrics"]["reproj_mean_px"] or 0)
    if not models:
        raise NadirError("no_blocks", "no block could be reconstructed", "check overlap", exit_code=EXIT_DATA)
    R, C, have, placed = _align(models, members, len(images))
    # global tracks seeded with the merged poses, then a global bundle adjustment (as at the end of sfm.run)
    data, matches, model = sfm.load_inputs(project)
    weights = {b: models[b].reg.sum() for b in placed}
    model.intr = sum(models[b].intr * weights[b] for b in placed) / sum(weights.values())
    model.R, model.C, model.reg = R, C, have
    first = int(np.flatnonzero(have)[0])
    model.triangulate(max_err_px)
    for iters in (100, 50):
        model.adjust(fixed=[first], max_iter=iters)
        model.filter(max_err_px)
        model.triangulate(max_err_px)
    sfm.save_model(project, model, data, frame="local")
    blocks = [{"name": f"b{b:02d}", "core": [images[g]["name"] for g in p["core"]],
               "members": [images[g]["name"] for g in p["members"]], "center": p["center"],
               "registered": p.get("registered", 0), "merged": b in placed} for b, p in enumerate(parts)]
    write_json(project / "blocks.json", {"schema": "nadir.blocks/1", "size": size, "blocks": blocks})
    names = [im["name"] for im in images]
    metrics, checks = sfm.summary(model, names, model.t.get("conflicted"))
    metrics.update(blocks=len(parts), blocks_merged=len(placed), block_sizes=[len(p["members"]) for p in parts])
    from .project import write_stage
    return write_stage(project, "sfm", started, metrics, checks)
