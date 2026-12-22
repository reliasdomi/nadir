"""Coordinate frames. Internal math runs in a local ENU (topocentric) frame in meters,
origin at the GPS centroid; WGS84 and UTM appear only at the edges. All conversions go
through PROJ's `cart` + `topocentric` operations (EPSG 9837), so they are exact both ways."""

import numpy as np
from pyproj import Transformer


def _enu(origin) -> Transformer:
    lat0, lon0, h0 = origin
    return Transformer.from_pipeline(
        "+proj=pipeline +step +proj=unitconvert +xy_in=deg +xy_out=rad "
        "+step +proj=cart +ellps=WGS84 "
        f"+step +proj=topocentric +ellps=WGS84 +lat_0={lat0} +lon_0={lon0} +h_0={h0}")


def lla_to_enu(origin, lat, lon, h) -> np.ndarray:
    e, n, u = _enu(origin).transform(np.asarray(lon, float), np.asarray(lat, float), np.asarray(h, float))
    return np.stack([e, n, u], axis=-1)


def enu_to_lla(origin, enu) -> np.ndarray:
    enu = np.asarray(enu, float)
    lon, lat, h = _enu(origin).transform(enu[..., 0], enu[..., 1], enu[..., 2], direction="INVERSE")
    return np.stack([lat, lon, h], axis=-1)


def utm_epsg(lat: float, lon: float) -> int:
    zone = int((lon + 180) // 6) % 60 + 1
    return (32600 if lat >= 0 else 32700) + zone


def enu_to_crs(origin, enu, epsg: int) -> np.ndarray:
    """ENU (N,3) -> projected CRS (N,3); height stays the GPS height (ellipsoidal or MSL, as recorded)."""
    lla = enu_to_lla(origin, enu)
    x, y = Transformer.from_crs(4326, epsg, always_xy=True).transform(lla[..., 1], lla[..., 0])
    return np.stack([x, y, lla[..., 2]], axis=-1)


def crs_to_enu(origin, xyz, epsg: int) -> np.ndarray:
    xyz = np.asarray(xyz, float)
    lon, lat = Transformer.from_crs(epsg, 4326, always_xy=True).transform(xyz[..., 0], xyz[..., 1])
    return lla_to_enu(origin, lat, lon, xyz[..., 2])
