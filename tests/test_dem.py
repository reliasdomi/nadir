import numpy as np
import rasterio
import synthetic
from conftest import assert_schema

from nadir import dem, geo
from nadir.project import read_json


def test_push_pull_fills_holes_smoothly():
    y, x = np.mgrid[0:200, 0:300].astype(float)
    z = 0.05 * x + 0.02 * y + 100
    holes = z.copy()
    holes[50:90, 100:180] = np.nan  # a "pond"
    holes[::7, ::5] = np.nan
    filled = dem.push_pull(holes)
    assert np.isfinite(filled).all()
    assert np.abs(filled - z)[np.isnan(holes)].max() < 0.1  # harmonic fill keeps the slope across the pond


def test_smrf_separates_buildings_and_trees_from_ground():
    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 120, (200_000, 2))
    ground = 0.05 * xy[:, 0] + synthetic.height(xy[:, 0] - 60, xy[:, 1] - 60)  # sloped hills
    z = ground.copy()
    house = (np.abs(xy[:, 0] - 40) < 6) & (np.abs(xy[:, 1] - 40) < 8)
    z[house] += 6.0
    trees = np.zeros(len(xy), bool)
    for cx, cy in [(90, 30), (80, 90), (30, 95)]:
        r = np.hypot(xy[:, 0] - cx, xy[:, 1] - cy)
        crown = r < 4
        z[crown] += 8 - r[crown]
        trees |= crown & (8 - r > 1)
    z += rng.normal(0, 0.03, len(z))
    is_ground = dem.smrf(np.column_stack([xy, z]))
    objects = house | trees
    assert (~is_ground[objects]).mean() > 0.95
    assert is_ground[~objects].mean() > 0.95


def test_dsm_dtm_geotiffs_on_synthetic_flight(reconstructed):
    project, truth, _ = reconstructed
    if not (project / "dense.ply").exists():
        from nadir import dense
        dense.run(project, max_size=800, sources=5)
    report = dem.run(project)
    assert_schema(report)
    data = read_json(project / "images.json")
    with rasterio.open(project / "dsm.tif") as src:
        assert src.crs.to_epsg() == data["epsg"] and src.nodata == dem.NODATA
        z = src.read(1)
        rows, cols = np.nonzero(z != dem.NODATA)
        pick = np.random.default_rng(0).choice(len(rows), 5000, replace=False)
        x, y = rasterio.transform.xy(src.transform, rows[pick], cols[pick])  # cell centers
    enu = geo.crs_to_enu(synthetic.ORIGIN, np.column_stack([x, y, z[rows[pick], cols[pick]]]), data["epsg"])
    dz = enu[:, 2] - synthetic.height(enu[:, 0], enu[:, 1])
    assert np.median(np.abs(dz)) < 0.06 and np.percentile(np.abs(dz), 90) < 0.25
    with rasterio.open(project / "dtm.tif") as src:
        assert (src.read(1) <= z + 1e-6).all()  # ground never above surface


def test_canopy_gaps_stay_in_the_dsm_and_water_returns_leave_the_dtm(tmp_path):
    """Ground seen between tree crowns is a real surface; points far below a pond's shore (matching
    on reflections) are not ground. Regression: a 'water' filter on the DSM refilled canopy gaps."""
    from nadir import ply
    from nadir.project import write_json
    rng = np.random.default_rng(0)
    res = 0.5
    cx, cy = np.meshgrid(np.arange(0, 120, res) + res / 2, np.arange(0, 120, res) + res / 2)
    ground = 100 + 0.01 * cx
    z = ground.copy()
    forest = (cx > 60) & (cy > 60)
    gaps = forest & (np.hypot((cx - 60) % 10 - 5, (cy - 60) % 10 - 5) < 2.5)  # 5 m openings, 20 % of the stand
    z[forest & ~gaps] += 15 + rng.normal(0, 0.5, (forest & ~gaps).sum())
    pond = (np.abs(cx - 30) < 10) & (np.abs(cy - 30) < 10)
    keep = ~pond | (rng.random(cx.shape) < 0.3)  # water gives few matches, some of them on reflections
    z[pond] = ground[pond] - rng.uniform(5, 20, pond.sum())
    n = 4  # points per cell
    xyz = np.column_stack([np.repeat(cx[keep], n) + rng.uniform(-res / 2, res / 2, keep.sum() * n),
                           np.repeat(cy[keep], n) + rng.uniform(-res / 2, res / 2, keep.sum() * n),
                           np.repeat(z[keep], n) + rng.normal(0, 0.02, keep.sum() * n)])
    xyz[:, :2] += (500000, 2150000)
    ply.write_ply(tmp_path / "dense.ply", xyz, np.full((len(xyz), 3), 128, np.uint8))
    write_json(tmp_path / "dense.json", {"metrics": {"gsd_m": res}})
    (tmp_path / "sparse").mkdir()
    write_json(tmp_path / "sparse" / "reconstruction.json", {"origin": [19.5, -98.9, 2250], "epsg": 32614, "frame": "enu"})
    dem.run(tmp_path)
    with rasterio.open(tmp_path / "dsm.tif") as dsm_src, rasterio.open(tmp_path / "dtm.tif") as dtm_src:
        dsm, dtm = dsm_src.read(1), dtm_src.read(1)
        rows, cols = rasterio.transform.rowcol(dsm_src.transform, cx[gaps] + 500000, cy[gaps] + 2150000)
        assert np.median(np.abs(dsm[rows, cols] - ground[gaps])) < 0.5  # openings keep ground height
        rows, cols = rasterio.transform.rowcol(dsm_src.transform, cx[pond] + 500000, cy[pond] + 2150000)
        assert (dtm[rows, cols] > ground[pond].min() - 1.0).mean() > 0.95  # reflections are not ground
        assert (dsm[rows, cols] > ground[pond].min() - 3.0).mean() > 0.95  # nor surface
        assert (dtm <= dsm + 1e-6).all()


def test_threaded_median_equals_scipy():
    from scipy import ndimage
    z = np.random.default_rng(0).random((1100, 300)).astype(np.float32)
    assert np.array_equal(dem.median(z, 9), ndimage.median_filter(z, size=9))


def test_cell_quantile_matches_a_sort():
    rng = np.random.default_rng(2)
    xy, z = rng.uniform(0, 10, (20000, 2)), rng.normal(0, 1, 20000).astype(np.float32)
    got = dem.cell_stat(xy, z, 0.0, 10.0, 1.0, (10, 10), q=0.1)
    i, j = np.floor(10 - xy[:, 1]).astype(int), np.floor(xy[:, 0]).astype(int)
    for r, c in [(0, 0), (3, 7), (9, 9)]:
        cell = np.sort(z[(i == r) & (j == c)])
        assert got[r, c] == cell[min(int(len(cell) * 0.1), len(cell) - 1)]
