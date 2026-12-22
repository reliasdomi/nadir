"""`nadir agent-guide`: how an AI agent should drive Nadir (also served by the MCP server)."""

GUIDE = """\
# Nadir — guide for AI agents

Nadir turns a folder of drone photos into georeferenced products: orthomosaic (ortho.tif),
surface and terrain models (dsm.tif, dtm.tif), dense point cloud (dense.ply) and a quality
report (report.html / report.json). Every command and tool returns one JSON object with a
versioned "schema" field; errors are {"error", "message", "fix", "exit_code"}.

## Typical session (MCP tool names; the CLI command is in brackets)

1. inspect_photos {path}                     [nadir inspect PHOTOS --json]
   Read "checks". Each failed check has a "fix". Low front/side overlap or blurry photos lower
   quality but do not stop processing; missing GPS means no georeferencing unless you add GCPs.
2. estimate {photos}                          [nadir estimate PHOTOS --json]
   Time, RAM and disk before running. Tell the user if it is long.
3. run {photos, out, gcp_file?}               [nadir run PHOTOS -o OUT --json]
   Returns a job right away (job_id = the output folder). The CLI blocks until done.
4. job_status {job_id, wait_s: 50}            [nadir status OUT --wait 50 --json]
   wait_s blocks until the job finishes or changes stage (max 50 s): call it in a loop.
   state: running | done | failed | cancelled; progress 0-1; eta_s; last events.
   If failed: read error.fix. Rerunning the same output folder reuses finished stages.
5. quality_report {project}                   [nadir report OUT --json]
   summary.ok, every check with pass/fail and fix, accuracy (reprojection error in pixels, GPS
   residuals, GCP RMSE), paths of products and previews.
6. preview {path}                             [nadir preview FILE --json]
   PNG <= 1024 px of ortho.tif, dsm.tif, dtm.tif, ndvi.tif, dense.ply or a photo, to look at the result.
7. query / measure for the user's questions   [nadir query | nadir measure]
   Heights at points, profiles with slope, lengths, areas, cut/fill volumes.

## Stages (run, run_stage)

ingest -> features -> matching -> sfm -> bundle -> dense -> dem -> terrain -> ortho -> indices -> report.

## Water and slope (terrain stage)

slope.tif (percent, 2 m grid), contours.geojson (WGS84, elevation_m per line), ponding.tif (depth of
water depressions would hold, >= 5 cm), flow_accumulation.tif (m2 draining through each cell; high
values = drainage lines), ground.tif (1 where the DTM rests on observed ground). quality_report
summary.terrain gives slope median/p90 and ponding area/volume over open observed ground. For
"does the field have drainage problems?": preview ponding.tif and flow_accumulation.tif, and
query points of interest (query returns slope_pct too).
run_stage {project, stage} reruns one stage (e.g. after changing options in config).

## Reading the checks

- registered_fraction < 0.95: some photos could not be placed (see metrics.sfm.unregistered).
  Usual causes: blur, water, uniform crops, or low overlap.
- reproj_mean_px >= 1.0 (bundle): calibration or matching problem; results are less accurate.
- gps_rmse_m: how far camera positions moved from their GPS; consumer GPS is 1-5 m.
- gcp_check_rmse_m / gcp_control_rmse_m: ground accuracy against surveyed points (checkpoints
  are the honest number). Above 3x GSD: wrong GCP coordinates, CRS, vertical datum or pixel marks.
- gap_fraction (dem): share of the DSM farther than 0.5 m from any measured point, i.e. interpolated
  gaps (water, dense canopy, low texture).
- ground_found (dem): the terrain filter found ground; under dense canopy the DTM is unreliable.

## Multispectral cameras (MicaSense, DJI Mavic 3M / P4 Multispectral, Parrot Sequoia)

Point run at the folder with the band TIFFs (all bands together). Geometry comes from one band
(metrics.ingest.multispectral.primary, picked by matching quality; config {"ingest":
{"primary_band": "nir"}} forces one); RGB JPEGs in the same folder are left out (process them in
their own run). Products: reflectance.tif (one float band per spectral band, described by name),
ndvi.tif and ndre.tif (indices stage), and ortho.tif in color infrared (NIR shown as red: healthy
vegetation looks red). quality_report summary.vegetation gives the calibration level and NDVI/NDRE
mean and percentiles; query returns ndvi/ndre at points; measure on a polygon returns
vegetation statistics for that field. Calibration levels: "reflectance" (MicaSense + DLS:
absolute), "band_balanced" (DJI sunlight sensor: indices exact, reflectance up to a common
factor), "relative" (no irradiance data: indices rank the field correctly but are not comparable
between flights; the calibrated_bands check fails). A reflectance panel fixes that: photograph it
before the flight (keep those shots out of the flight folder) and pass config {"ortho": {"panel":
{"images": [one band file per band of the panel capture], "albedo": {"red": 0.50, ...} or 0.5}}}
(CLI: --panel FILES --albedo red=0.50,nir=0.53); the calibration becomes "reflectance" with
calibration_method "panel".

## Large flights

Above 300 photos with GPS the flight is split into blocks of ~150 photos with overlap, reconstructed
block by block and merged (metrics.sfm.blocks); dense fusion and the DEM also go block by block, so
memory stays bounded (a 524-photo flight peaks under 10 GB). config {"sfm": {"block_size": N}}
changes the size; 0 disables it.

## Irrigation design

leveling {project, coords}: design plane over a field polygon (least squares = least earthwork, or
slope_east_pct / slope_north_pct imposed), balanced to cut_fill_ratio; cut/fill volumes and
cutfill.tif. furrows {project, coords, grade_pct, spacing_m}: azimuths where furrows fall at the
target grade, cross slope, and furrows.geojson with each line's real grade on the DTM.

## Ground control points

Text file (OpenDroneMap gcp_list.txt layout):
    EPSG:32614
    x y z  px py  image.jpg  name
One line per observation; pixel (0, 0) is the center of the top-left pixel. Names starting with
"chk" or "check" are checkpoints (not used in the adjustment). Z must use the same vertical datum
as the photos' GPS. Use add_gcp {project, gcp_file}, then job_status, then quality_report. If you
have the coordinates but not the pixel marks, locate_gcp {project, xyz, crs} gives where the point
falls in each photo with the current cameras (look at the photo with preview to place it exactly).

## Coordinates

query and measure take coordinates in the project CRS (UTM, see quality_report summary.crs) unless
you pass crs, e.g. "EPSG:4326" with lon, lat in degrees. Lengths, areas and volumes are measured in
that projected grid (like QGIS): within ~0.1-0.2 % of true ground values (UTM scale factor, elevation).

## Common errors

- not_found / usage (exit 1): wrong path or argument; the message names it.
- too_few_photos, no_initial_pair, no_dense_points (exit 2): not enough usable data; see fix.
- stage_failed (exit 3): unexpected failure; rerun with -v and report the log (OUT/run.log).
- process_died in job_status: the run was killed (often out of memory); rerun to resume.
"""


def agent_guide() -> dict:
    return {"schema": "nadir.guide/1", "text": GUIDE}
