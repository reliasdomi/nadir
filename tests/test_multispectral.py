"""Multispectral: radiometric calibration, band alignment and vegetation indices against data whose
reflectance is known everywhere (tests/synthetic.py: DJI-style flight)."""

import json

import cv2
import numpy as np
import pytest
import rasterio
import synthetic
from conftest import assert_schema
from pyproj import Transformer

from nadir import analysis, cli, geo, ingest, mcp, multispectral, pipeline
from nadir.project import read_json


def _dji_tags(band, gain, exp_us, adjust, irr, k, center):
    return {"drone-dji:BandName": band, "drone-dji:BlackLevel": 3200, "drone-dji:SensorGain": gain,
            "drone-dji:ExposureTime": exp_us, "drone-dji:SensorGainAdjustment": adjust, "drone-dji:Irradiance": irr,
            "drone-dji:VignettingData": ", ".join(map(str, k)), "drone-dji:CalibratedOpticalCenterX": center[0],
            "drone-dji:CalibratedOpticalCenterY": center[1]}


def test_dji_bands_calibrate_to_reflectance_times_one_common_factor(tmp_path):
    refl = np.random.default_rng(0).uniform(0.03, 0.4, (60, 80))  # brighter saturates red at these settings
    center, k = (39.5, 29.5), [0.0, 0.45 / np.hypot(39.5, 29.5) ** 2]
    for band, (gain, exp_us, adjust, irr, _) in synthetic.DJI_BANDS.items():
        raw = synthetic.dji_raw(refl, gain, exp_us, adjust, irr, k, center)
        synthetic.write_band(tmp_path / f"{band}.tif", raw, _dji_tags(band, gain, exp_us, adjust, irr, k, center))
        p = multispectral.radiometry(tmp_path / f"{band}.tif")
        assert multispectral.level([p]) == "band_balanced"
        out = multispectral.calibrate(raw, p, multispectral.vignetting(p))
        assert np.allclose(out / refl, 0.3, rtol=2e-3), band  # 0.3: the forward model's unknown factor


def test_micasense_bands_calibrate_to_absolute_reflectance(tmp_path):
    # radiance model of micasense/imageprocessing (MIT): L = (p - black) a1 / (V g t 2^bits (1 + a2 y/t - a3 y))
    h, w = 60, 80
    refl = np.random.default_rng(1).uniform(0.03, 0.6, (h, w))
    a1, a2, a3, t, irradiance = 2e-4, 1e-7, 3e-5, 0.001, 1.2  # irradiance in W/m2/nm
    x, y = np.meshgrid(np.arange(w), np.arange(h))
    attenuation = 1 - 0.3 * (np.hypot(x - 39.5, y - 29.5) / 50) ** 2  # the vignetting polynomial
    raw = 4800 + 2 ** 16 * refl * irradiance / np.pi * t / a1 * attenuation * (1 + a2 * y / t - a3 * y)
    synthetic.write_band(tmp_path / "red.tif", np.rint(raw), {
        "Camera:BandName": "Red", "Camera:RadiometricCalibration": f"{a1}, {a2}, {a3}",
        "Camera:VignettingCenter": "39.5, 29.5", "Camera:VignettingPolynomial": f"0, {-0.3 / 50 ** 2}",
        "Camera:HorizontalIrradiance": irradiance * 100, "Camera:IrradianceScaleToSIUnits": 0.01},
        exif={33434: t, 34867: 100}, ifd0={50714: (4800, 4800, 4800, 4800)})
    p = multispectral.radiometry(tmp_path / "red.tif")
    assert multispectral.level([p]) == "reflectance"
    out = multispectral.calibrate(raw, p, multispectral.vignetting(p))
    assert np.allclose(out, refl, rtol=2e-3)


def test_sequoia_2d_vignetting_flattens_a_uniform_scene(tmp_path):
    h, w = 60, 80
    x, y = np.meshgrid(np.arange(w) / w, np.arange(h) / h)
    exps, coefs = [0, 0, 1, 0, 0, 1, 2, 0, 0, 2], [0.7, 0.6, 0.5, -0.6, -0.5]  # 1 at the center, 0.7 at (0, 0)
    poly = sum(c * x ** exps[2 * i] * y ** exps[2 * i + 1] for i, c in enumerate(coefs))
    raw = np.rint(5000 + 20000 * poly)
    synthetic.write_band(tmp_path / "nir.tif", raw, {
        "Camera:BandName": "NIR", "Camera:VignettingPolynomial2DName": ",".join(map(str, exps)),
        "Camera:VignettingPolynomial2D": ",".join(map(str, coefs))}, exif={33434: 0.002, 34855: 100},
        ifd0={50714: (5000, 5000, 5000, 5000)})
    p = multispectral.radiometry(tmp_path / "nir.tif")
    assert multispectral.level([p]) == "relative"
    out = multispectral.calibrate(raw, p, multispectral.vignetting(p))
    assert np.ptp(out) / out.mean() < 1e-3


def test_band_alignment_recovers_a_rig_offset_across_inverted_contrast():
    ref = synthetic.texture()[:600, :800, 1].astype(np.float32)
    G = np.vstack([cv2.getRotationMatrix2D((400, 300), 0.4, 1.002), [0, 0, 1]])
    G[:2, 2] += (7.0, -4.0)
    band = 255 - cv2.warpPerspective(ref, G, (800, 600), borderMode=cv2.BORDER_REFLECT)  # NIR-vs-red style flip
    H, cc = multispectral.ecc_homography(ref, band)
    pts = np.float64([[50, 50, 1], [750, 50, 1], [400, 300, 1], [50, 550, 1], [750, 550, 1]]).T
    a, b = G @ pts, H @ pts
    assert np.abs(a[:2] / a[2] - b[:2] / b[2]).max() < 0.3 and cc > 0.5


def test_ingest_groups_captures_and_leaves_rgb_out():
    metas = [{"name": f"{c}_{b}.TIF", "path": f"/x/{c}_{b}.TIF", "band": b, "capture": c, "time": float(n)}
             for n, c in enumerate("abc") for b in ("red", "nir", "green")]
    metas += [{"name": "c_rededge.TIF", "path": "/x/c_re.TIF", "band": "rededge", "capture": "c", "time": 2.0},
              {"name": "a_rgb.JPG", "path": "/x/a.JPG", "band": None, "time": 0.0}]
    images, info = ingest.multispectral(metas, "nir")
    assert info == {"bands": ["green", "red", "nir"], "primary": "nir", "captures": 3, "incomplete_captures": 0,
                    "ignored_photos": 1}
    assert [im["name"] for im in images] == ["a_nir.TIF", "b_nir.TIF", "c_nir.TIF"]
    assert images[0]["bands"] == {"green": "/x/a_green.TIF", "red": "/x/a_red.TIF", "nir": "/x/a_nir.TIF"}
    assert ingest.band_name("Red edge") == "rededge" and ingest.band_name("GRE") == "green"


@pytest.fixture(scope="module")
def ms_project(tmp_path_factory):
    """6 DJI-style captures (4 bands each) through the whole pipeline."""
    root = tmp_path_factory.mktemp("ms")
    truth = synthetic.ms_flight(root / "photos")
    project = root / "project"
    pipeline.run(root / "photos", project, config={"dense": {"max_size": 800, "sources": 5},
                                                   "ortho": {"resolution": 0.1}})
    return project, truth


def _ground_xy(src, rows, cols):
    """Scene ENU (x, y) of raster cells, through WGS84 (the synthetic scene's own frame)."""
    x, y = rasterio.transform.xy(src.transform, rows, cols)
    lon, lat = Transformer.from_crs(src.crs, 4326, always_xy=True).transform(x, y)
    enu = geo.lla_to_enu(synthetic.ORIGIN, np.asarray(lat), np.asarray(lon), np.full(len(rows), synthetic.ORIGIN[2]))
    return enu[:, 0], enu[:, 1]


def test_multispectral_flight_gives_true_ndvi(ms_project):
    project, truth = ms_project
    ms = read_json(project / "ingest.json")["metrics"]["multispectral"]
    assert ms["bands"] == synthetic.MS_BANDS and ms["captures"] == 6
    bands = read_json(project / "bands.json")
    assert bands["level"] == "band_balanced"
    # recovered band homographies vs the rig misregistration (primary pixel -> band pixel)
    A = {b: np.vstack([cv2.getRotationMatrix2D((399.5, 299.5), r, 1.0) + [[0, 0, dx], [0, 0, dy]], [0, 0, 1]])
         for b, (dx, dy, r) in synthetic.DJI_OFFSETS.items()}
    pts = np.float64([[40, 40, 1], [760, 40, 1], [400, 300, 1], [40, 560, 1], [760, 560, 1]]).T
    for b, v in bands["bands"].items():
        want, got = A[b] @ np.linalg.inv(A[bands["primary"]]) @ pts, np.array(v["H"]) @ pts
        assert np.abs(want[:2] / want[2] - got[:2] / got[2]).max() < 0.1, b  # measured: 0.01 px
    for name, (a, b) in multispectral.INDICES.items():
        with rasterio.open(project / f"{name}.tif") as src:
            v = src.read(1)
            rows, cols = np.nonzero(v != src.nodata)
            pick = np.random.default_rng(0).choice(len(rows), 5000, replace=False)
            x, y = _ground_xy(src, rows[pick], cols[pick])
            err = np.abs(v[rows[pick], cols[pick]] - synthetic.true_index(x, y, a, b))
        assert np.median(err) < 0.006 and np.percentile(err, 90) < 0.02, (name, np.median(err))  # measured: 0.002, 0.007
    with rasterio.open(project / "reflectance.tif") as src:
        assert list(src.descriptions) == synthetic.MS_BANDS and src.dtypes[0] == "float32"


def test_vegetation_through_report_query_measure_and_mcp(ms_project, capsys):
    project, _ = ms_project
    rep = read_json(project / "report.json")
    assert_schema(rep)
    veg = rep["summary"]["vegetation"]
    assert veg["calibration"] == "band_balanced" and -1 < veg["ndvi_p10"] < veg["ndvi_p90"] < 1
    assert "ndvi" in rep["previews"] and "ndvi" in rep["outputs"]
    with rasterio.open(project / "ndvi.tif") as src:
        cx, cy = (src.bounds.left + src.bounds.right) / 2, (src.bounds.bottom + src.bounds.top) / 2
    code = cli.main(["query", str(project), "--at", str(cx), str(cy), "--json"])
    q = json.loads(capsys.readouterr().out)
    assert code == 0
    assert_schema(q)
    with rasterio.open(project / "ndvi.tif") as src:
        r, c = src.index(cx, cy)
        x, y = _ground_xy(src, np.array([r]), np.array([c]))
    assert abs(q["points"][0]["ndvi"] - synthetic.true_index(x, y)[0]) < 0.06
    square = [[cx - 10, cy - 10], [cx + 10, cy - 10], [cx + 10, cy + 10], [cx - 10, cy + 10]]
    res = mcp.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                      "params": {"name": "measure", "arguments": {"project": str(project), "coords": square}}})["result"]
    m = res["structuredContent"]
    assert not res["isError"]
    assert_schema(m)
    assert set(m["vegetation"]) == {"ndvi", "ndre"} and m["vegetation"]["ndvi"]["p10"] <= m["vegetation"]["ndvi"]["p90"]


def _panel_capture(folder, albedo, light=1.1):
    """A DJI-style capture of a gray panel lying on darker, textured ground."""
    folder.mkdir(parents=True, exist_ok=True)
    w, h = 800, 600
    center = ((w - 1) / 2, (h - 1) / 2)
    vig_k = [0.0, 0.45 / np.hypot(*center) ** 2]
    rng = np.random.default_rng(5)
    paths = []
    for band in synthetic.MS_BANDS:
        gain, exp_us, adjust, irr, suffix = synthetic.DJI_BANDS[band]
        refl = (0.08 + 0.04 * rng.random((h, w))).astype(np.float32)
        refl[220:400, 300:520] = albedo[band]
        raw = synthetic.dji_raw(refl, gain, exp_us, adjust, irr * light, vig_k, center)
        path = folder / f"DJI_9000_MS_{suffix}.TIF"
        synthetic.write_band(path, raw, {
            "drone-dji:BandName": {"rededge": "RedEdge", "nir": "NIR"}.get(band, band.title()),
            "drone-dji:CaptureUUID": "panel", "drone-dji:BlackLevel": 3200, "drone-dji:SensorGain": gain,
            "drone-dji:ExposureTime": exp_us, "drone-dji:SensorGainAdjustment": adjust,
            "drone-dji:Irradiance": irr * light, "drone-dji:VignettingData": ", ".join(str(v) for v in vig_k),
            "drone-dji:CalibratedOpticalCenterX": center[0], "drone-dji:CalibratedOpticalCenterY": center[1]})
        paths.append(str(path))
    return paths


def test_reflectance_panel_turns_band_balanced_values_into_reflectance(ms_project, tmp_path):
    """DJI values are reflectance x an unknown factor (0.3 x 2^16 / 2^16 in the synthetic model); a
    panel of known albedo removes it: reflectance.tif then holds true reflectance."""
    import shutil
    from nadir import ortho
    albedo = {"green": 0.48, "red": 0.50, "rededge": 0.51, "nir": 0.53}
    factors = multispectral.panel_factors({"images": _panel_capture(tmp_path / "panel", albedo), "albedo": albedo})
    assert set(factors) == set(synthetic.MS_BANDS)
    for f in factors.values():
        assert abs(f["factor"] * 0.3 - 1) < 0.01 and f["panel_pixels"] > 500  # undoes k = 0.3
    project = tmp_path / "project"
    shutil.copytree(ms_project[0], project)
    (project / "bands.json").unlink()
    panel = {"images": [f["image"] for f in factors.values()], "albedo": albedo}
    rep = ortho.run(project, resolution=0.1, panel=panel)
    assert rep["metrics"]["calibration"] == "reflectance" and rep["metrics"]["calibration_method"] == "panel"
    with rasterio.open(project / "reflectance.tif") as src, rasterio.open(ms_project[0] / "reflectance.tif") as old:
        a, b = src.read(), old.read()
    ok = np.isfinite(a) & np.isfinite(b) & (b > 0)
    for k in range(4):  # same mosaic, scaled by the panel factor of each band
        ratio = np.median(a[k][ok[k]] / b[k][ok[k]])
        assert abs(ratio * 0.3 - 1) < 0.01


def test_cli_panel_flags_become_ortho_config(tmp_path, monkeypatch):
    from nadir import cli, pipeline
    seen = {}
    monkeypatch.setattr(pipeline, "run", lambda *a, **k: seen.update(k) or {"schema": "nadir.run/1", "ok": True})
    assert cli.main(["run", str(tmp_path), "-o", str(tmp_path / "o"), "--panel", "a_RED.TIF", "b_NIR.TIF",
                     "--albedo", "red=0.5,nir=0.53", "--json"]) == 0
    assert seen["config"]["ortho"]["panel"] == {"images": ["a_RED.TIF", "b_NIR.TIF"], "albedo": {"red": 0.5, "nir": 0.53}}
