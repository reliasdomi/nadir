"""Shared plumbing for stages: errors with exit codes, <stage>.json reports, JSON I/O."""

import json
import logging
import time
from pathlib import Path

import numpy as np

log = logging.getLogger("nadir")

EXIT_OK, EXIT_USAGE, EXIT_DATA, EXIT_STAGE, EXIT_CANCELLED = 0, 1, 2, 3, 4


class NadirError(Exception):
    """Error an agent can act on: machine code, human message, suggested fix, exit code."""

    def __init__(self, code: str, message: str, fix: str | None = None, where=None, exit_code: int = EXIT_STAGE):
        super().__init__(message)
        self.code, self.fix, self.where, self.exit_code = code, fix, where or [], exit_code

    def to_json(self) -> dict:
        return {"schema": "nadir.error/1", "error": self.code, "message": str(self),
                "where": self.where, "fix": self.fix, "exit_code": self.exit_code}


def _default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serializable: {type(o)}")


def dumps(obj, indent=None) -> str:
    return json.dumps(obj, default=_default, indent=indent)


def write_json(path: Path, obj) -> None:
    Path(path).write_text(dumps(obj, indent=2))


def read_json(path: Path):
    return json.loads(Path(path).read_text())


def check(name: str, value, threshold, passed: bool, fix: str | None = None) -> dict:
    return {"name": name, "pass": bool(passed), "value": value, "threshold": threshold, "fix": None if passed else fix}


def write_stage(project: Path, stage: str, started: float, metrics: dict, checks: list[dict]) -> dict:
    """Write <project>/<stage>.json (metrics + pass/fail checks) and return it."""
    report = {"schema": "nadir.stage/1", "stage": stage, "ok": all(c["pass"] for c in checks),
              "elapsed_s": round(time.time() - started, 3), "metrics": metrics, "checks": checks}
    write_json(Path(project) / f"{stage}.json", report)
    log.info("%s: %s in %.1fs", stage, "ok" if report["ok"] else "checks failed", report["elapsed_s"])
    return report
