"""report.html and the desktop app show the checks in plain words; report.json keeps the raw names."""

import re
from pathlib import Path

from nadir import report

SRC = Path(report.__file__).parent


def test_every_check_has_plain_words():
    names = set(re.findall(r'\bcheck\(\s*"(\w+)"', "".join(p.read_text(encoding="utf-8") for p in SRC.glob("*.py"))))
    shown_nowhere = {"all_outputs", "tri_angle_median_deg"}  # report's own check, two-view command
    assert len(names) > 20 and names - shown_nowhere <= set(report.CHECKS)


def test_values_and_thresholds_read_as_text():
    def d(name, value, threshold):
        r = report.describe({"name": name, "value": value, "threshold": threshold})
        return r["shown"], r["needs"]

    assert d("front_overlap", 0.427, 0.6) == ("42.7 %", "at least 60 %")
    assert d("front_overlap", None, 0.6) == ("unknown", "at least 60 %")
    assert d("reproj_mean_px", 0.9636, 1.0) == ("0.96 px", "at most 1.00 px")
    assert d("all_geotagged", 77, 77) == ("77", "all 77")
    assert d("no_problem_photos", 1284, 0) == ("1,284", "0")
    assert d("coverage_m2", 90867.6, 100.0) == ("9.09 ha", "at least 100 m²")
    assert d("focal_known", ["exif_sensor", "default"], "not default") == ("from the photo and the sensor size, unknown, estimated", "known")
    assert d("georeferenced", False, True) == ("no", "yes")
    assert report.describe({"name": "some_new_check", "value": 1.5, "threshold": 2}) == {
        "label": "Some new check", "shown": "1.5", "needs": "2"}


def _rep(**kw):
    summary = dict.fromkeys(["photos", "registered", "area_m2", "ortho_resolution_m", "photo_gsd_m", "crs", "terrain", "vegetation"])
    accuracy = dict.fromkeys(["reproj_mean_px", "reproj_median_px", "gps_rmse_m", "gcp", "points_sparse", "points_dense"])
    return {"project": "/data/<b>lote & norte</b>", "nadir_version": "1", "generated": "2026-01-01T00:00:00",
            "summary": {**summary, "processing_s": 0.0, "ok": True}, "accuracy": accuracy, "camera": None, "checks": [],
            "stages": {}, "outputs": {}, "previews": {}, **kw}


def test_page_survives_a_project_with_nothing_yet():
    page = report.to_html(_rep())
    assert "No checks yet" in page and "None" not in page and "<b>lote" not in page


def test_page_puts_failures_and_their_fix_first():
    page = report.to_html(_rep(checks=[
        {"stage": "sfm", "name": "points", "pass": True, "value": 5000, "threshold": 1000, "fix": None},
        {"stage": "ingest", "name": "side_overlap", "pass": False, "value": 0.2, "threshold": 0.5, "fix": "re-fly with >=65% <side> overlap"}]))
    assert "1 of 2 checks failed" in page and "Re-fly with ≥65% &lt;side&gt; overlap." in page
    assert page.index("What needs attention") < page.index("All checks")
