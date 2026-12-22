import numpy as np

from nadir import ply


def test_ply_roundtrip_keeps_utm_precision(tmp_path):
    rng = np.random.default_rng(0)
    xyz = rng.uniform(0, 1, (1000, 3)) + [500000.123, 4500000.456, 250.0]
    rgb = rng.integers(0, 256, (1000, 3), dtype=np.uint8)
    normals = rng.normal(size=(1000, 3)).astype(np.float32)
    ply.write_ply(tmp_path / "a.ply", xyz, rgb, normals, comments=["crs EPSG:32614"])
    v = ply.read_ply(tmp_path / "a.ply")
    assert np.array_equal(np.column_stack([v["x"], v["y"], v["z"]]), xyz)
    assert np.array_equal(np.column_stack([v["red"], v["green"], v["blue"]]), rgb)
    assert np.allclose(np.column_stack([v["nx"], v["ny"], v["nz"]]), normals)
