"""The pipeline: stages in order, resumable, reporting progress in <project>/job.json so an agent
(or a person) can poll it while it runs."""

import collections
import inspect
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from . import bundle, dem, dense, features, ingest, matching, multispectral, ortho, report, sfm, terrain
from .project import EXIT_DATA, EXIT_USAGE, NadirError, dumps, read_json, write_json

STAGES = {"ingest": ingest.run, "features": features.run, "matching": matching.run, "sfm": sfm.run,
          "bundle": bundle.run, "dense": dense.run, "dem": dem.run, "terrain": terrain.run, "ortho": ortho.run,
          "indices": multispectral.run, "report": report.run}
WEIGHT = {"ingest": 1, "features": 10, "matching": 40, "sfm": 40, "bundle": 10, "dense": 100, "dem": 20,
          "terrain": 3, "ortho": 50, "indices": 2, "report": 2}  # rough share of run time
ALWAYS = {"report"}  # cheap and depends on every stage: never skipped
log = logging.getLogger("nadir")


class Job:
    """<project>/job.json, rewritten atomically on every stage change and log event."""

    def __init__(self, project: Path, photos, stages: list[str]):
        self.path, self.started = project / "job.json", time.time()
        self.state = {"schema": "nadir.job/1", "job_id": str(project.resolve()), "project": str(project.resolve()),
                      "photos": str(Path(photos).resolve()) if photos else None, "state": "running", "stage": None,
                      "stages": dict.fromkeys(stages, "pending"), "progress": 0.0, "elapsed_s": 0.0, "eta_s": None,
                      "pid": os.getpid(), "token": os.environ.get("NADIR_JOB_TOKEN"), "error": None, "events": []}
        self.events = collections.deque(maxlen=20)
        self.save()

    def update(self, **kw) -> None:
        self.state.update(kw)
        stages = self.state["stages"]
        done = sum(WEIGHT.get(s, 1) for s, st in stages.items() if st in ("done", "skipped"))
        total = sum(WEIGHT.get(s, 1) for s in stages)
        elapsed = time.time() - self.started
        progress = done / total
        self.state.update(progress=round(progress, 3), elapsed_s=round(elapsed, 1),
                          eta_s=round(elapsed / progress - elapsed, 0) if 0 < progress < 1 else None,
                          events=list(self.events))
        self.save()

    def save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(dumps(self.state, indent=2))
        os.replace(tmp, self.path)


class _JobLog(logging.Handler):
    def __init__(self, job: Job):
        super().__init__(logging.INFO)
        self.job = job

    def emit(self, record):
        self.job.events.append(f"{time.strftime('%H:%M:%S')} {record.getMessage()}")
        self.job.update()


def _photos_changed(project: Path, photos) -> bool:
    if not (project / "images.json").exists():
        return True
    data = read_json(project / "images.json")
    old = data.get("inputs") or sorted(im["path"] for im in data["images"])  # inputs: every file, all bands
    return old != sorted(str(p.resolve()) for p in ingest.list_photos(photos))


def _kwargs(stage: str, config: dict | None) -> dict:
    params = inspect.signature(STAGES[stage]).parameters
    opts = (config or {}).get(stage, {})
    bad = [k for k in opts if k not in params or k in ("project", "photos")]
    if bad:
        raise NadirError("bad_config", f"unknown option(s) for {stage}: {bad}",
                         f"valid: {[k for k in params if k not in ('project', 'photos')]}", exit_code=EXIT_USAGE)
    return opts


def plan(project: Path, photos, until: str | None = None, start: str | None = None) -> list[str]:
    for name in (until, start):
        if name and name not in STAGES:
            raise NadirError("unknown_stage", f"unknown stage {name!r}", f"stages: {list(STAGES)}", exit_code=EXIT_USAGE)
    if until and start and list(STAGES).index(start) > list(STAGES).index(until):
        raise NadirError("bad_range", f"--from {start} comes after --until {until}", "swap them", exit_code=EXIT_USAGE)
    names = list(STAGES)[: list(STAGES).index(until) + 1] if until else list(STAGES)
    if start is None and photos is not None and _photos_changed(project, photos):
        start = "ingest"
    first = names.index(start) if start in names else 0
    # a stage reruns if asked to, or if it never finished, or if an earlier stage reran
    todo, rerun = [], False
    for k, name in enumerate(names):
        rerun = rerun or k >= first and start is not None or not (project / f"{name}.json").exists() or name in ALWAYS
        todo.append(name if rerun else None)
    return [n if n else f"skip:{names[k]}" for k, n in enumerate(todo)]


def run(photos, out, until: str | None = None, start: str | None = None, config: dict | None = None,
        dry_run: bool = False, gcp_file=None) -> dict:
    project = Path(out)
    if gcp_file is not None and not dry_run:  # new control re-adjusts the model and everything after it
        from . import gcp
        before = (project / "gcp_list.txt").read_text() if (project / "gcp_list.txt").exists() else None
        gcp.register(project, gcp_file, replace=True)
        if before != (project / "gcp_list.txt").read_text() and (project / "bundle.json").exists():
            start = start if start and list(STAGES).index(start) < list(STAGES).index("bundle") else "bundle"
    if photos is None and (project / "job.json").exists():
        photos = read_json(project / "job.json").get("photos")
    if photos is None and (start in (None, "ingest")):
        raise NadirError("no_photos", "no photo folder given and none recorded in the project",
                         "pass the photo folder", exit_code=EXIT_USAGE)
    if photos is not None:
        ingest.list_photos(photos)  # fail fast on bad paths
    steps = plan(project, photos, until, start)
    for name in STAGES:
        _kwargs(name, config)
    if dry_run:
        return {"schema": "nadir.run/1", "project": str(project), "ok": True, "dry_run": True,
                "stages": {s.removeprefix("skip:"): {"will": "skip" if s.startswith("skip:") else "run"} for s in steps}}
    project.mkdir(parents=True, exist_ok=True)
    job = Job(project, photos, [s.removeprefix("skip:") for s in steps])
    handler = _JobLog(job)
    log.addHandler(handler)
    reports = {}
    try:
        for step in steps:
            name = step.removeprefix("skip:")
            if step.startswith("skip:"):
                reports[name] = {**read_json(project / f"{name}.json"), "skipped": True}
                job.state["stages"][name] = "skipped"
                job.update()
                continue
            job.state["stages"][name] = "running"
            job.update(stage=name)
            args = (project, photos) if name == "ingest" else (project,)
            reports[name] = STAGES[name](*args, **_kwargs(name, config))
            job.state["stages"][name] = "done"
            job.update()
    except NadirError as e:
        job.state["stages"][job.state["stage"]] = "failed"
        job.update(state="failed", error=e.to_json())
        raise
    except KeyboardInterrupt:
        job.update(state="cancelled")
        raise
    except Exception as e:
        job.state["stages"][job.state["stage"]] = "failed"
        job.update(state="failed", error={"error": "stage_failed", "message": f"{type(e).__name__}: {e}"})
        raise
    finally:
        log.removeHandler(handler)
    job.update(state="done", stage=None)
    return summary(project, reports)


def summary(project: Path, reports: dict) -> dict:
    outputs = {k: str(project / v) for k, v in {"images": "images.json", "sparse_model": "sparse/model.npz",
                                                 "sparse_ply": "sparse/sparse.ply", "colmap": "sparse/colmap",
                                                 "dense_ply": "dense.ply", "dsm": "dsm.tif", "dtm": "dtm.tif",
                                                 "ortho": "ortho.tif", "slope": "slope.tif",
                                                 "contours": "contours.geojson", "ponding": "ponding.tif",
                                                 "flow_accumulation": "flow_accumulation.tif",
                                                 "reflectance": "reflectance.tif", "ndvi": "ndvi.tif", "ndre": "ndre.tif",
                                                 "report_html": "report.html",
                                                 "report_json": "report.json"}.items()
               if (project / v).exists()}
    return {"schema": "nadir.run/1", "project": str(project), "ok": all(r["ok"] for r in reports.values()),
            "stages": {k: {"ok": r["ok"], "elapsed_s": r["elapsed_s"], "skipped": bool(r.get("skipped"))}
                       for k, r in reports.items()},
            "metrics": {k: r["metrics"] for k, r in reports.items()}, "outputs": outputs,
            "checks": [c for r in reports.values() for c in r["checks"] if not c["pass"]]}


def status(job_id, wait_s: float = 0) -> dict:
    """Job state; with wait_s, block up to that long (max 50 s) until the job finishes or its stage
    changes, so an agent polls a few times instead of hundreds."""
    path = Path(job_id) / "job.json"
    if not path.exists():
        raise NadirError("no_job", f"no job in {job_id}", "start one with run", exit_code=EXIT_USAGE)
    state = read_json(path)
    deadline = time.time() + min(max(float(wait_s), 0.0), 50.0)
    while state["state"] == "running" and time.time() < deadline and _alive(state["pid"]):
        time.sleep(1.0)
        new = read_json(path)
        if new["state"] != "running" or new["stage"] != state["stage"]:
            state = new
            break
        state = new
    if state["state"] == "running" and not _alive(state["pid"]):
        state = read_json(path)  # it may have written its final state right before exiting
    if state["state"] == "running" and not _alive(state["pid"]):
        state.update(state="failed", error=state.get("error") or {
            "error": "process_died", "message": "the run stopped without finishing (killed or out of memory)",
            "fix": "rerun: finished stages are reused"})
    return state


def _alive(pid: int) -> bool:
    if os.name == "nt":  # os.kill(pid, 0) would *terminate* the process on Windows
        import ctypes
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        k32.GetExitCodeProcess(h, ctypes.byref(code))
        k32.CloseHandle(h)
        return code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def start_background(photos, out, until=None, start=None, config=None, gcp_file=None) -> dict:
    """Launch `nadir run` as a detached process and return its job right away."""
    project = Path(out)
    plan(project, photos, until, start)  # validate before spawning
    project.mkdir(parents=True, exist_ok=True)
    # a packaged app (PyInstaller) is itself the `nadir` command; otherwise run this interpreter's module
    me = [sys.executable] if getattr(sys, "frozen", False) else [sys.executable, "-m", "nadir"]
    cmd = [*me, "run", *([str(photos)] if photos else []), "-o", str(project), "--json"]
    if gcp_file:
        cmd += ["--gcp", str(Path(gcp_file).resolve())]
    if until:
        cmd += ["--until", until]
    if start:
        cmd += ["--from", start]
    if config:
        write_json(project / "config.json", config)
        cmd += ["--config", str(project / "config.json")]
    import uuid
    token = uuid.uuid4().hex  # identifies this run's job.json (on Windows a venv's python.exe is a
    # launcher whose child, the real interpreter, has another pid)
    with open(project / "run.log", "ab") as logf:
        proc = subprocess.Popen(cmd, stdout=logf, stderr=logf, stdin=subprocess.DEVNULL,  # outlives the caller
                                env={**os.environ, "NADIR_JOB_TOKEN": token},
                                start_new_session=os.name != "nt", creationflags=0x200 if os.name == "nt" else 0)

    def mine() -> bool:
        try:
            return read_json(project / "job.json").get("token") == token
        except (OSError, ValueError):
            return False

    deadline = time.time() + 60
    while time.time() < deadline:
        if mine():
            return status(project)
        if proc.poll() is not None:
            break
        time.sleep(0.1)
    if mine():
        return status(project)  # finished (or failed) before we looked
    raise NadirError("start_failed", "the run did not start", f"see {project / 'run.log'}", exit_code=EXIT_DATA)


# Seconds per unit measured on the reference machine (Apple M5 Pro, 18 cores, Metal GPU) with
# aukerman (77 photos, 18 MP): docs/BENCHMARKS.md. Linear models; a rough guide, not a promise.
REFERENCE = "Apple M5 Pro (18 cores), GPU via Metal; aukerman benchmark"
RATES = {"features_per_photo": 0.15, "matching_per_pair": 0.082, "matching_per_pair_gpu": 0.015,
         "sfm_per_photo": 0.32, "bundle_per_photo": 0.05,
         "dense_per_photo_gpu": 0.45, "dense_per_photo_cpu": 4.0, "dem_per_mpx": 0.55, "ortho_per_mpx": 0.28}


def estimate(photos, neighbors: int = 20) -> dict:
    """Time, RAM and disk before processing, from EXIF only (seconds for hundreds of photos)."""
    from . import dense_gpu
    paths = ingest.list_photos(photos)
    if len(paths) < 2:
        raise NadirError("too_few_photos", f"need at least 2 photos, got {len(paths)}",
                         "point to the folder with the flight photos", exit_code=EXIT_DATA)
    metas = [ingest.read_exif(p) for p in paths]
    n = len(metas)
    mpx = float(np.mean([m["width"] * m["height"] for m in metas])) / 1e6
    lla = np.array([m["gps"] for m in metas if m["gps"]])
    focal, _ = ingest.initial_focal(metas[0])
    area = None
    if len(lla) >= 2:
        from . import geo
        enu = geo.lla_to_enu(lla.mean(0), lla[:, 0], lla[:, 1], lla[:, 2])
        agl = float(np.median([m["rel_alt"] for m in metas if m["rel_alt"]])) if any(m["rel_alt"] for m in metas) \
            else 100.0  # ponytail: default flight height when the photos don't record it
        foot = agl * np.array([metas[0]["width"], metas[0]["height"]]) / focal
        ext = np.ptp(enu[:, :2], axis=0) + foot.max()
        area = float(ext[0] * ext[1])
    gsd = (agl / focal) if area else 0.03
    gpu = dense_gpu.available()
    pairs = n * min(neighbors, n - 1) * 0.6  # kNN pairs are shared by both photos
    dsm_mpx = (area or n * 5000.0) / (max(gsd * 4, 0.05) ** 2) / 1e6
    ortho_mpx = (area or n * 5000.0) / (max(gsd, 0.05) ** 2) / 1e6
    scale = mpx / 18.0  # feature extraction runs on a downscaled copy; mostly decode time scales
    t = {"ingest": 0.002 * n, "features": RATES["features_per_photo"] * n * max(scale, 0.5),
         "matching": RATES["matching_per_pair_gpu" if gpu else "matching_per_pair"] * pairs, "sfm": RATES["sfm_per_photo"] * n ** 1.15 / 77 ** 0.15,
         "bundle": RATES["bundle_per_photo"] * n,
         "dense": (RATES["dense_per_photo_gpu"] if gpu else RATES["dense_per_photo_cpu"]) * n,
         "dem": RATES["dem_per_mpx"] * dsm_mpx, "terrain": 0.3 * dsm_mpx, "ortho": RATES["ortho_per_mpx"] * ortho_mpx,
         "indices": 0.0, "report": 3.0}
    return {"schema": "nadir.estimate/1", "photos": n, "megapixels": round(mpx, 1), "gpu": gpu,
            "area_m2": round(area, 0) if area else None, "gsd_m": round(gsd, 4),
            "time_s": {"total": round(sum(t.values()), 0), "by_stage": {k: round(v, 1) for k, v in t.items()}},
            # ponytail: block processing caps memory; 10 GB measured on 524 photos (zoo)
            "ram_gb": round(min(max(2.0, 0.08 * n + 1.0), 10.0 if n > 300 else 1e9), 1), "disk_gb": round(0.03 * n * scale + 0.2, 2),
            "reference": REFERENCE,
            "note": "linear models measured on the reference machine; expect 2-4x longer without a GPU or on fewer cores"}
