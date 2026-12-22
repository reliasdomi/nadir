<img src="docs/img/logo.png" alt="Nadir logo: contour lines seen from above" width="88">

# Nadir

[![tests](https://github.com/reliasdomi/nadir/actions/workflows/ci.yml/badge.svg)](https://github.com/reliasdomi/nadir/actions/workflows/ci.yml)

Open source photogrammetry for drone flights: a folder of photos in, georeferenced
**orthomosaic, DSM, DTM, dense point cloud and quality report** out. MIT licensed.

People use it from a desktop app or a plain command line; AI agents use the same thing through JSON
and an MCP server. Every stage reports pass/fail checks and says how to fix what failed, and every
product has a small PNG preview.

![Nadir desktop app showing the orthomosaic of a 77-photo flight](docs/img/gui-maps.jpg)

On the reference flight (77 photos, same Mac): **110 s** for the full set of products vs 831 s for
OpenDroneMap in Docker, with lower reprojection error (0.96 vs 1.12 px) and less memory (7.2 vs
11.1 GB). [Full benchmark](#benchmark).

| Flight checks before processing, with fixes | Ground control marked on the photos |
|---|---|
| ![Flight inspection with two failed checks and how to fix them](docs/img/gui-checks.jpg) | ![A ground point marked on a full-resolution photo](docs/img/gui-gcp.jpg) |
| **NDVI from a multispectral flight** | **Quality report to share or print (HTML)** |
| ![NDVI map with its color scale](docs/img/gui-ndvi.jpg) | ![Quality report with the summary and the maps](docs/img/report.jpg) |

## Install

### Desktop app (one click, no terminal)

Download the installer for your system from the [releases page](https://github.com/reliasdomi/nadir/releases).
If your system has no installer there yet, use the [command line install](#command-line-python-with-uv):
the same app opens with `nadir gui`.

| System | File | Install |
|---|---|---|
| macOS (Apple Silicon) | `Nadir-1.0.0-macos-arm64.dmg` | open it, drag **Nadir** to Applications. The app is not notarized yet, so macOS blocks it the first time: allow it in System Settings > Privacy & Security > **Open Anyway** (on macOS 14 or older, right-click the app and choose **Open**). |
| Windows 10/11 (64-bit) | `Nadir-1.0.0-windows-setup.exe` | double-click. The installer is not signed, so Windows may ask you to confirm. Installs for your user (no admin rights), adds Nadir to the Start menu, the desktop and the PATH; uninstall from Settings > Apps. |
| Linux (x86_64, aarch64) | `Nadir-1.0.0-x86_64.AppImage` | make it executable (file properties, or `chmod +x`) and double-click. |

The app walks through the whole flow: choose the photo folder, inspect it and estimate the time, process
(progress in text: "Stage 4/11 — Alignment — 62%"), look at the orthomosaic, DSM, DTM and NDVI, open the
report, and mark ground control points on the photos. On Linux it opens in your browser instead of its
own window. Hold Alt (Option on a Mac) to see the keyboard shortcuts. Every action shows the equivalent
command line, which the same app also runs: `Nadir run photos -o out` (Windows), `Nadir.app/Contents/MacOS/Nadir`
(macOS), `./Nadir-*.AppImage run ...` (Linux).

### Command line (Python, with [uv](https://docs.astral.sh/uv/))

```bash
uv tool install git+https://github.com/reliasdomi/nadir
```

This installs the `nadir` command and a suitable Python if needed (`nadir gui` opens the app). From
a clone, `uv sync` does the same inside the repository (then prefix commands with `uv run`). The GPU
path uses WebGPU (Metal, Vulkan or DirectX 12) and falls back to the CPU automatically. Minimal Linux
containers (e.g. `python:*-slim`) also need `apt-get install libexpat1` for GDAL.

Building the installers yourself: `uv run python packaging/build.py` (macOS, Windows) and
`sh packaging/build_linux.sh` (Linux AppImage, in Docker).

## Quick start

```bash
nadir inspect photos/            # overlap, GSD, flight height, blurry photos, GPS: before processing
nadir estimate photos/           # time, RAM and disk it will take
nadir run photos/ -o out/        # everything, in one command; rerun to resume
nadir report out/                # quality summary (also out/report.html)
```

`out/` then holds:

| File | What |
|---|---|
| `ortho.tif` | orthomosaic (RGBA GeoTIFF, UTM), opens in QGIS in place |
| `dsm.tif` | digital surface model (top of trees, roofs) |
| `dtm.tif` | digital terrain model (bare ground, SMRF filter) |
| `dense.ply` | dense colored point cloud with normals, UTM coordinates |
| `slope.tif`, `contours.geojson` | slope (percent) and contour lines of the bare ground |
| `ponding.tif`, `flow_accumulation.tif` | where water ponds (depth) and where it drains |
| `report.html`, `report.json` | the same quality report for people and for agents |
| `previews/*.png` | small previews of every product |
| `sparse/` | cameras and sparse points, also exported in COLMAP text format |

Add `--json` to any command for one machine-readable object on stdout. Exit codes: 0 ok,
1 usage, 2 not enough usable data, 3 a stage failed, 4 cancelled.

### Ground control points

```bash
nadir run photos/ -o out/ --gcp gcp_list.txt     # or later: nadir add-gcp out/ gcp_list.txt
```

Text file in OpenDroneMap's `gcp_list.txt` layout: first line the CRS (`EPSG:32614` or
`WGS84 UTM 14N`), then `x y z px py image name` per observation. Points named `chk*`/`check*`
are checkpoints (kept out of the adjustment); the report gives RMSE for control and checkpoints.

### Questions about the result

```bash
nadir query out/ --at 437000 4572780                 # DSM, DTM and height above ground
nadir query out/ --profile X1 Y1 X2 Y2               # profile and mean slope
nadir measure out/ X1 Y1 X2 Y2 X3 Y3 X4 Y4           # area, perimeter, cut/fill volume
```

### Agriculture and irrigation

```bash
nadir level out/ X1 Y1 X2 Y2 X3 Y3 X4 Y4 --ratio 1.2   # land leveling plane, cut/fill volumes, cutfill.tif
nadir furrows out/ X1 Y1 ... --grade 0.3 --spacing 5    # furrow direction for a target grade, furrows.geojson
```

Multispectral cameras (MicaSense, DJI Mavic 3M / P4 Multispectral, Parrot Sequoia): put every band
TIFF in one folder and run as usual. Geometry comes from the band that matches best; the others are
aligned to it, radiometrically calibrated from the camera's own metadata and mosaicked with the same
seamlines. Extra outputs: `reflectance.tif` (one float band per spectral band), `ndvi.tif`,
`ndre.tif`, and `ortho.tif` in color infrared. Calibration level: absolute reflectance with a
MicaSense DLS 2, band-balanced with DJI's sunlight sensor (indices exact), relative otherwise
(reported as a failed check). `query` returns NDVI/NDRE at points and `measure` gives their
statistics inside a field polygon.

## For AI agents

```bash
claude plugin marketplace add reliasdomi/nadir && claude plugin install nadir@nadir   # skill + MCP server
codex mcp add nadir -- nadir mcp      # Codex (and copy plugin/skills/nadir to ~/.codex/skills)
nadir agent-guide                      # the full guide for agents
```

The plugin ([`plugin/`](plugin/)) brings a skill and registers the MCP server. MCP tools:
`inspect_photos`, `estimate`, `run` (async, returns a job), `job_status` (can wait), `run_stage`,
`quality_report`, `preview` (returns the image), `query`, `measure`, `leveling`, `furrows`,
`add_gcp`, `locate_gcp`, `agent_guide`. Sessions of agents processing flights with only these tools
are in [`examples/agents/`](examples/agents/). Agents with computer use can drive the desktop app:
every control has an accessible label and a keyboard shortcut, and the state is always shown as text.

### Large flights

Above 300 photos the flight is processed in blocks (split by GPS, reconstructed separately with
overlap, merged), so memory stays bounded: 524 photos peak under 10 GB.

## Limits

- The app and the reports are in English.
- With the photos' GPS alone the maps are only as well placed as that GPS (on the reference flight the
  cameras fit it within 0.76 m horizontally and 0.91 m vertically). For survey work use ground control
  points and keep some as checkpoints.
- The largest flight tested has 524 photos. Several thousand will need more memory in the global adjustment.
- The app shows previews of up to 1024 px. Open the GeoTIFF and PLY files in QGIS or a point cloud
  viewer for full resolution; there is no 3D viewer.
- Photos stored rotated (EXIF orientation other than 1) are not supported.
- Compared against OpenDroneMap and COLMAP only, not against commercial software.
- Without a GPU the dense stage runs on the CPU, about three times slower on the reference Mac.

## How it works

`ingest` (EXIF/XMP, GPS → local ENU) → `features` (SIFT, spread on a grid) → `matching` (GPS
neighbors, RootSIFT, ratio test, MAGSAC++) → `sfm` (incremental, PnP, GC-RANSAC) → `bundle`
(Levenberg-Marquardt with Schur complement, self-calibration, GPS/GCP georeferencing) → `dense`
(PatchMatch multi-view stereo on GPU or CPU, consistency fusion) → `dem` (DSM, SMRF ground filter →
DTM) → `terrain` (slope, contours, Priority-Flood hydrology) → `ortho` (DSM-draped mosaic, gain
compensation, multi-band blending; calibrated reflectance for multispectral bands) → `indices`
(NDVI, NDRE) → `report`.
Each stage reads and writes plain files (JSON, NPZ, PLY, GeoTIFF) plus `<stage>.json` with
metrics and checks, so any stage can be inspected, resumed or replaced.
Algorithms come from published papers and permissively licensed code (see `docs/REFERENCES.md`);
no proprietary software was reverse engineered (`docs/CLEAN_ROOM.md`).

## Benchmark

Dataset [odm_data_aukerman](https://github.com/OpenDroneMap/odm_data_aukerman) (77 photos, 18 MP),
same machine (Apple M5 Pro, 18 cores, 24 GB), each tool with its defaults. Method and per-stage
numbers in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) (internal docs, Spanish).

| | Nadir | OpenDroneMap 3.6.2 | COLMAP 4.2.1 |
|---|---|---|---|
| Photos aligned | 77/77 | 77/77 | 77/77 |
| Mean reprojection error | **0.96 px** | 1.12 px | 1.37 px |
| Camera vs GPS residual | 0.76 m H / 0.91 m V | 0.85 m | n/a |
| Dense points | **25.5 M** | 15.9 M | n/a |
| Orthomosaic area (completeness) | **91,616 m²** | 88,979 m² | n/a |
| Photos → ortho, DSM, DTM, cloud, report | **110 s** (Apple M5 Pro) | 831 s (Docker, 12 CPU) | 686 s (alignment only) |
| Peak RAM | **7.2 GB** | 11.1 GB | n/a |

Both orthomosaics agree within 0.32 m (both are georeferenced from the photos' GPS). On Windows 11
(i5-11400H laptop, RTX 3050 Ti) the same run takes 6 minutes with the installed app, all checks passing.
Large flights are processed in blocks: [odm_data_zoo](https://github.com/OpenDroneMap/odm_data_zoo)
(524 photos, CC0) in 14 minutes with a 9.6 GB memory peak.

Multispectral ([odm_data_garfield_msp](https://github.com/OpenDroneMap/odm_data_garfield_msp): Parrot
Sequoia, 28 captures x 4 bands): 28/28 aligned for both, 0.31 px for Nadir vs 0.53 px for ODM, 212 vs
261 s; Nadir's NDVI correlates at r = 0.86 with the NDVI computed from ODM's orthophoto bands.

With ground control only ([odm_data_copr](https://github.com/OpenDroneMap/odm_data_copr): 41 kite
photos without GPS, hand-held-GPS GCPs): control RMSE 1.79 m for Nadir vs 7.0 m mean error reported
by ODM, 0.35 vs 1.50 px reprojection, 309 vs 348 s.

## Development

```bash
uv sync && uv run pytest        # tests run on synthetic flights with known answers
```

Contributors: see [CONTRIBUTING.md](CONTRIBUTING.md) (bug reports with a real flight help most). Coding
agents: start with [AGENTS.md](AGENTS.md) (internal docs are in Spanish).

## License

MIT. Bundled sensor database from OpenSfM (BSD-2-Clause), see `src/nadir/data/`.
