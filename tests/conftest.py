import jsonschema
import pytest
import synthetic

from nadir import bundle, dense, dense_gpu, features, ingest, matching, sfm
from nadir.schemas import SCHEMAS

K_TRUE = (-0.06, 0.015)
# Dense settings of the shared flights. Without a GPU (CI runners) PatchMatch runs on a few CPU cores:
# lighter settings, same accuracy limits in the tests.
DENSE = ({"max_size": 800, "sources": 5} if dense_gpu.available()
         else {"max_size": 600, "sources": 4, "iterations": 4})
if not dense_gpu.available():  # the same for tests that run the whole pipeline with its defaults
    dense.run.__defaults__ = (*DENSE.values(), *dense.run.__defaults__[3:])


@pytest.fixture(scope="session")
def flight(tmp_path_factory):
    """6 synthetic photos (2 lines x 3) with known poses; shared by the whole session (read-only)."""
    folder = tmp_path_factory.mktemp("flight") / "photos"
    return folder, synthetic.flight(folder, rows=2, cols=3)


def assert_schema(obj: dict) -> None:
    jsonschema.validate(obj, SCHEMAS[obj["schema"]])


@pytest.fixture(scope="session")
def reconstructed(tmp_path_factory):
    """12-photo flight with radial distortion and a 5 % wrong EXIF focal, through stages 1-5."""
    root = tmp_path_factory.mktemp("sfm")
    truth = synthetic.flight(root / "photos", rows=3, cols=4, k=K_TRUE, exif_focal_scale=1.05, seed=4)
    project = root / "project"
    ingest.run(project, root / "photos")
    features.run(project)
    matching.run(project)
    reports = {"sfm": sfm.run(project), "bundle": bundle.run(project)}
    return project, truth, reports


@pytest.fixture(scope="session")
def processed(reconstructed):
    """The reconstructed flight carried through dense, dem, ortho and report."""
    from nadir import dem, ortho, report
    project = reconstructed[0]
    if not (project / "dense.ply").exists():
        dense.run(project, **DENSE)
    if not (project / "dsm.tif").exists():
        dem.run(project)
    if not (project / "ortho.tif").exists():
        ortho.run(project, resolution=0.1)
    report.run(project)
    return reconstructed
