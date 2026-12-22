# Contributing to Nadir

Thanks for helping. Bug reports with a real flight are the most valuable contribution: photogrammetry
fails in ways synthetic tests never show.

## Report a problem

Open an issue with:

- `nadir --version` and your OS.
- `report.json` from the results folder (or the `--json` output of the command that failed). It
  holds the checks, the errors with their suggested fix, and the timings. No photos are needed.
- The camera or drone, and how the flight was planned (height, overlap) if you know.
- If you can share the photos publicly, a link and their license.

## Change the code

```bash
uv sync && uv run pytest        # synthetic flights with known answers; ~3 min
```

- Read [AGENTS.md](AGENTS.md) first (the internal docs it links are in Spanish).
- Every non-trivial algorithm comes with a test that fails if it breaks, preferably on synthetic data
  with a known answer (see `tests/synthetic.py`).
- Performance changes come with before/after numbers on the same machine.
- A new feature ships in the core, the CLI (`--json`), the MCP server and, when it has a user-facing
  action, the desktop app.
- Code, identifiers and commit messages in English.

## Clean room (mandatory)

Nadir must stay free of any claim from proprietary software vendors. Knowledge comes only from
papers, books, public documentation and open source code with a compatible license.

- **Never** decompile, disassemble or debug proprietary photogrammetry software (Metashape, Pix4D,
  RealityCapture, DJI Terra...), and never copy code, constants or internal structures from them.
- GPL/AGPL code (e.g. OpenDroneMap) may be read to understand ideas, never copied.
- Comparing *outputs* on the same dataset is fine, and welcome.
- Cite the source of each algorithm in a short comment and in `docs/REFERENCES.md`.

Full policy: [`docs/CLEAN_ROOM.md`](docs/CLEAN_ROOM.md). By contributing you agree your work is
released under the MIT license.
