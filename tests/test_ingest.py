import numpy as np
import synthetic

from nadir import geo, ingest
from nadir.project import read_json


def test_exif_focal_and_gps_to_enu(flight, tmp_path):
    photos, truth = flight
    report = ingest.run(tmp_path, photos)
    assert report["ok"] and report["metrics"]["images"] == 6
    data = read_json(tmp_path / "images.json")
    cam = next(iter(data["cameras"].values()))
    assert cam["focal_source"] == "exif_sensor" and abs(cam["focal_px"] - truth["f"]) < 1e-3
    # GPS (DMS rationals) -> ENU around the photo centroid must match the true centers to 1 mm
    lla = geo.enu_to_lla(synthetic.ORIGIN, np.array([c["C"] for c in truth["cameras"]]))
    expected = geo.lla_to_enu(data["origin"], lla[:, 0], lla[:, 1], lla[:, 2])
    by_name = {m["name"]: m["enu"] for m in data["images"]}
    got = np.array([by_name[c["name"]] for c in truth["cameras"]])
    assert np.abs(got - expected).max() < 1e-3


def test_sensor_database_fuzzy_lookup():
    assert ingest.sensor_width_mm("SONY", "DSC-WX220") == 6.16  # db key: "Sony Cybershot DSC WX220"
    assert ingest.sensor_width_mm("DJI", "FC6310") == 13.2
    assert ingest.sensor_width_mm("Nobody", "X1") is None


def test_enu_utm_roundtrip():
    origin = (19.4917, -98.8939, 2250.0)
    enu = np.array([[0.0, 0, 0], [350.2, -120.7, 12.3], [-800, 900, -30]])
    lla = geo.enu_to_lla(origin, enu)
    assert np.abs(geo.lla_to_enu(origin, lla[:, 0], lla[:, 1], lla[:, 2]) - enu).max() < 1e-6
    epsg = geo.utm_epsg(origin[0], origin[1])
    assert epsg == 32614
    assert np.abs(geo.crs_to_enu(origin, geo.enu_to_crs(origin, enu, epsg), epsg) - enu).max() < 1e-6


def test_hidden_metadata_twins_are_not_photos(tmp_path):
    (tmp_path / "IMG_0001.JPG").write_bytes(b"x")
    (tmp_path / "._IMG_0001.JPG").write_bytes(b"\x00\x05\x16\x07")  # macOS AppleDouble on a FAT card
    assert [p.name for p in ingest.list_photos(tmp_path)] == ["IMG_0001.JPG"]
