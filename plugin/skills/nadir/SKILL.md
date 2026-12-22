---
name: nadir
description: Process drone photos (RGB or multispectral) into an orthomosaic, DSM/DTM, dense point cloud, NDVI and quality report with Nadir (open source photogrammetry), then answer questions about the result (heights, slopes, drainage, areas, volumes, vegetation, land leveling, furrows, ground control). Use when the user has a folder of drone/aerial photos to map, or a Nadir project to inspect.
---

# Nadir: drone photogrammetry through MCP

Nadir's tools come from its MCP server (`nadir mcp`, registered by this plugin). If they are missing,
`nadir` is not on the PATH: install it (`uv tool install git+https://github.com/reliasdomi/nadir`, or
the desktop app, which puts `Nadir` on the PATH on Windows) and restart the session. Every tool also
exists as a CLI command with `--json` (`nadir <command> --help`) if you have a terminal instead.

## Workflow

1. `inspect_photos {path}`: read every check; tell the user about failed ones and their `fix`
   (low overlap, blur, no GPS). Processing still works with warnings. Multispectral band TIFFs
   (MicaSense, DJI Mavic 3M / P4M, Parrot Sequoia) go in one folder, all bands together.
2. `estimate {photos}`: time/RAM/disk. Mention it if it is more than a few minutes. Flights over
   300 photos are processed in blocks automatically (memory stays bounded).
3. `run {photos, out}` (add `gcp_file` if the user has ground control). Returns a job at once.
4. `job_status {job_id, wait_s: 50}` in a loop until `state` is `done` or `failed`.
   On failure read `error.fix`; rerunning the same `out` resumes finished stages.
5. `quality_report {project}`: `summary.ok`, all checks, accuracy (`reproj_mean_px` should be
   under 1 px; `gps_rmse_m`; `gcp` RMSE when GCPs exist). The result includes an image of the
   orthomosaic with camera positions: look at it before saying the result is good.
6. `preview {path}` to look at `dsm.tif`, `dtm.tif`, `ndvi.tif`, `dense.ply` if something looks wrong.
7. Answer questions with `query` (heights, profiles with slope) and `measure` (length, area,
   cut/fill volume). Coordinates are in the project CRS (`summary.crs`) unless you pass
   `crs: "EPSG:4326"` with `[lon, lat]`. For irrigation: `leveling` (cut/fill of a field) and
   `furrows` (direction for a target grade); `quality_report.summary.terrain` has slopes and ponding.
8. Multispectral flights: `summary.vegetation` gives NDVI/NDRE statistics and the calibration level
   (`reflectance` absolute, `band_balanced` exact indices, `relative` comparable only within this
   flight: say so). `measure` on a field polygon returns its NDVI statistics.
9. Ground control: with surveyed coordinates but no pixel marks, `locate_gcp {project, xyz, crs}`
   says where each point falls in each photo; write `x y z px py image name` lines (first line the
   CRS) to a file and call `add_gcp`. Names starting with `chk` are checkpoints.

Call `agent_guide` for the full reference (each check, GCP file format, common errors).

## Reporting back

Give the user: whether all checks passed (and what to do about failed ones), accuracy numbers,
area, ortho resolution, processing time, vegetation statistics for multispectral flights, and the
paths of `ortho.tif`, `dsm.tif`, `dtm.tif`, `ndvi.tif`, `dense.ply` and `report.html`. Do not claim
quality you did not check in the report.
