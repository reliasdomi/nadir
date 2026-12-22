"""Versioned JSON contracts for every --json output and MCP tool result.
Changing a field's meaning or type = bump the version (nadir.x/1 -> nadir.x/2)."""

_str, _num, _int, _bool = {"type": "string"}, {"type": "number"}, {"type": "integer"}, {"type": "boolean"}
_opt = lambda t: {"type": [t, "null"]}  # noqa: E731


def _obj(required: dict, optional: dict | None = None) -> dict:
    return {"type": "object", "required": list(required), "properties": {**required, **(optional or {})}}


CHECK = _obj({"name": _str, "pass": _bool, "value": {}, "threshold": {}, "fix": _opt("string")})
CHECKS = {"type": "array", "items": CHECK}

SCHEMAS = {
    "nadir.error/1": _obj({"schema": {"const": "nadir.error/1"}, "error": _str, "message": _str,
                           "where": {"type": "array"}, "fix": _opt("string"), "exit_code": _int}),
    "nadir.stage/1": _obj({"schema": {"const": "nadir.stage/1"}, "stage": _str, "ok": _bool, "elapsed_s": _num,
                           "metrics": {"type": "object"}, "checks": CHECKS}),
    "nadir.inspect/1": _obj({
        "schema": {"const": "nadir.inspect/1"}, "photos": _int, "ok": _bool, "checks": CHECKS,
        "cameras": {"type": "array", "items": _obj({"key": _str, "width": _int, "height": _int, "focal_px": _num,
                                                    "focal_source": _str, "count": _int})},
        "gps": _obj({"with_gps": _int, "epsg": _opt("integer")}),
        "overlap": _obj({"front_median": _opt("number"), "side_median": _opt("number")}),
        "gsd_cm": _opt("number"), "height_agl_m": _opt("number"),
        "problems": {"type": "array", "items": _obj({"photo": _str, "issue": {
            "enum": ["no_gps", "blurry", "overexposed", "underexposed"]}})}}),
    "nadir.preview/1": _obj({"schema": {"const": "nadir.preview/1"}, "png": _str, "width": _int, "height": _int,
                             "source": _str},
                            {"dry_run": _bool, "legend": _obj({"colormap": {"enum": ["turbo", "rdylgn"]}, "min": _num,
                                                               "max": _num, "unit": _str})}),
    "nadir.run/1": _obj({"schema": {"const": "nadir.run/1"}, "project": _str, "ok": _bool,
                         "stages": {"type": "object"}},
                        {"dry_run": _bool, "metrics": {"type": "object"}, "outputs": {"type": "object"}, "checks": CHECKS,
                         "gcp": {"type": "object"}}),
    "nadir.job/1": _obj({"schema": {"const": "nadir.job/1"}, "job_id": _str, "project": _str,
                         "state": {"enum": ["running", "done", "failed", "cancelled"]}, "stage": _opt("string"),
                         "stages": {"type": "object"}, "progress": _num, "elapsed_s": _num, "eta_s": _opt("number"),
                         "error": {"type": ["object", "null"]}, "events": {"type": "array", "items": _str}}),
    "nadir.report/1": _obj({
        "schema": {"const": "nadir.report/1"}, "project": _str, "nadir_version": _str, "generated": _str,
        "summary": _obj({"photos": _opt("integer"), "registered": _opt("integer"), "processing_s": _num, "ok": _bool},
                        {"area_m2": _opt("number"), "crs": _opt("string"), "terrain": {"type": ["object", "null"]},
                         "vegetation": {"type": ["object", "null"]}}),
        "accuracy": _obj({"reproj_mean_px": _opt("number")}, {"gps_rmse_m": {"type": ["object", "null"]},
                                                               "gcp": {"type": ["object", "null"]}}),
        "camera": {"type": ["object", "null"]},
        "checks": {"type": "array", "items": _obj({"stage": _str, "name": _str, "pass": _bool, "fix": _opt("string")})},
        "stages": {"type": "object"}, "outputs": {"type": "object"}, "previews": {"type": "object"}}),
    "nadir.gcp/1": _obj({"schema": {"const": "nadir.gcp/1"}, "project": _str, "file": _str, "crs": _str,
                         "points": _int, "control": _int, "check": _int, "observations": _int,
                         "unknown_images": {"type": "array", "items": _str}}),
    "nadir.gcp_locate/1": _obj({"schema": {"const": "nadir.gcp_locate/1"}, "project": _str, "crs": _str,
                                "xyz": {"type": "array", "items": _num}, "visible_in": _int,
                                "photos": {"type": "array", "items": _obj({"image": _str, "px": _num, "py": _num,
                                                                           "from_center": _num})}}),
    "nadir.estimate/1": _obj({"schema": {"const": "nadir.estimate/1"}, "photos": _int, "megapixels": _num, "gpu": _bool,
                              "time_s": _obj({"total": _num, "by_stage": {"type": "object"}}), "ram_gb": _num,
                              "disk_gb": _num, "reference": _str}, {"area_m2": _opt("number"), "gsd_m": _num}),
    "nadir.query/1": _obj({"schema": {"const": "nadir.query/1"}, "project": _str, "crs": _str},
                          {"points": {"type": "array", "items": _obj({"x": _num, "y": _num, "dsm": _opt("number"),
                                                                       "dtm": _opt("number")},
                                                                      {"slope_pct": _opt("number"), "ndvi": _opt("number"),
                                                                       "ndre": _opt("number")})},
                           "profile": _obj({"length_m": _num, "distance_m": {"type": "array"}, "dsm": {"type": "array"},
                                            "dtm": {"type": "array"}})}),
    "nadir.measure/1": _obj({"schema": {"const": "nadir.measure/1"}, "project": _str, "kind": {"enum": ["polygon", "line"]},
                             "crs": _str},
                            {"length_m": _num, "length_3d_m": _opt("number"), "area_m2": _num, "perimeter_m": _num,
                             "volume": _obj({"cut_m3": _num, "fill_m3": _num, "net_m3": _num, "base": {"type": "object"}}),
                             "vegetation": {"type": ["object", "null"]}}),
    "nadir.leveling/1": _obj({"schema": {"const": "nadir.leveling/1"}, "project": _str, "crs": _str, "area_m2": _num,
                              "design_plane": _obj({"slope_east_pct": _num, "slope_north_pct": _num,
                                                    "elevation_at_centroid_m": _num}),
                              "cut_m3": _num, "fill_m3": _num, "max_cut_m": _num, "max_fill_m": _num,
                              "cutfill_tif": _str}),
    "nadir.furrows/1": _obj({"schema": {"const": "nadir.furrows/1"}, "project": _str, "crs": _str,
                             "field_slope_pct": _num, "target_grade_pct": _num,
                             "furrow_azimuth_deg": {"type": "array", "items": _num}, "cross_slope_pct": _num,
                             "furrows": _int, "furrows_geojson": _str}),
    "nadir.guide/1": _obj({"schema": {"const": "nadir.guide/1"}, "text": _str}),
    "nadir.two_view/1": _obj({"schema": {"const": "nadir.two_view/1"}, "project": _str, "ok": _bool},
                             {"dry_run": _bool, "would_write": {"type": "array", "items": _str},
                              "outputs": {"type": "object"}, "metrics": {"type": "object"},
                              "stages": {"type": "object"}, "checks": CHECKS}),
}
