# Changelog

## 1.0.0 — 2026-12-22

First public release. Changes since the internal build of 2026-10-20 (below):

### Desktop app
- One main button at a time shows the next step; finished steps get a check mark, steps with problems a warning.
- Checks in plain words with their value and what was needed ("Front overlap 42.7 %, needs at least 60 %"),
  failures first with their fix, and the list of blurry or badly exposed photos.
- A failed run explains the cause and the fix in Checks instead of a cut line in the header.
- Ground control fits the smallest window: the photo takes the space available, points can be removed,
  unsaved marks are announced.
- Fixed: near the right or bottom edge of a photo the crop was stretched, so a mark landed on the wrong pixel.
- Fixed: the map was cut at the bottom in short windows; Estimate erased the results of Inspect; the progress
  refresh replaced the command of the last action.
- Shortcuts appear over their buttons while Alt is held. New: Alt+X removes a point, Alt+D a mark.

### Report
- `report.html` opens with the verdict, the key numbers and what needs attention; maps carry their color
  scale; ground control points have their own table; readable on a phone and when printed. `report.json` is unchanged.

## Internal build — 2026-10-20

First complete release: from a folder of drone photos to georeferenced products, for people (a
desktop app), for agents (MCP, CLI with JSON, a Claude Code plugin) and for large flights.

### Desktop app and installers
- `nadir gui` / the packaged app: choose folders, inspect and estimate, run with progress in text,
  checks, previews of ortho/DSM/DTM/NDVI, report; ground control marking on full-resolution photo
  crops around the predicted position. Every action shows its equivalent CLI command; every control
  has an accessible label and an Alt+key shortcut (computer-use friendly).
- Layout: the flow as numbered steps with plain-language summaries (overlap %, GSD, area in hectares,
  errors in px and m), a dark light-table for the maps, the pipeline stages named in the header, and a
  color scale under single-band maps (also returned by `preview` as `legend`). New contour-line mark.
- Photo folders copied from a Mac to FAT/exFAT media (with `._*` metadata twins) now process.
- One-click installers: macOS `.dmg` (Nadir.app), Windows per-user setup (Start menu, desktop, PATH,
  uninstaller), Linux AppImage (x86_64, aarch64). `packaging/build.py`, `packaging/build_linux.sh`.

### Speed (aukerman, 77 photos, 18 MP: 400 s → 110 s on an Apple M5 Pro)
- Dense: DCT-reduced JPEG decoding with prefetch, half-grid red-black sweeps, hardware texture
  sampling on the GPU, fusion in a Numba kernel (116 → 58 s, later 31 s).
- SfM/bundle: normal equations, damped block inverses and back-substitution in Numba (66 → 23 s).
- Ortho: Numba projection, tiles on threads, threaded medians, sparse gain sampling (66 → 14 s).
- DEM: per-cell quantile by counting sort (24 → 6 s).
- Windows laptop (i5-11400H, RTX 3050 Ti): 1265 → 351 s with the installed app.

### Scale
- Block processing (split-merge) above 300 photos: GPS k-means blocks with a ring of matched
  neighbors, per-block SfM, similarity chaining on shared cameras, global triangulation and bundle;
  dense fusion and DEM block by block. odm_data_zoo (524 photos, CC0): 841 s, peak 9.6 GB.
- SIFT threads capped by available memory (containers, small machines).

### Agents
- `locate_gcp` (MCP) / `nadir gcp-locate` (CLI): where a surveyed point falls in each photo.
- Claude Code plugin (`plugin/`: skill + MCP server) and Codex instructions; tested by a fresh
  session processing a multispectral flight.
- Tested end to end by an agent with only computer use (screen, mouse, keyboard): installed the
  AppImage, processed aukerman, marked 4 GCPs in the GUI; 20/20 checks, GCP RMSE 0.064 m.
- Tests pass on macOS and Windows (71/71).

### Multispectral
- Reflectance panel calibration (empirical line, panel found automatically): `--panel/--albedo`,
  config `ortho.panel`; calibration level `reflectance` with `calibration_method: panel`.

## 0.0.1 — 2026-10-18

Phases 1–6: full pipeline (ingest → features → matching → sfm → bundle → dense → dem → terrain →
ortho → indices → report), GCPs, multispectral NDVI/NDRE, irrigation tools, CLI `--json`, MCP server,
benchmarks against OpenDroneMap and COLMAP.
