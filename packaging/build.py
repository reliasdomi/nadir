"""Build the one-click installer for this OS:  uv run python packaging/build.py

macOS -> build/Nadir-<v>-macos-<arch>.dmg (Nadir.app inside), Windows -> build/Nadir-<v>-windows-setup.exe
(packaging/win_setup.py with the app zipped inside), Linux -> build/Nadir-<v>-<arch>.AppImage
(needs `appimagetool` on PATH or APPIMAGETOOL=/path)."""

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD, DIST = ROOT / "build", ROOT / "build" / "dist"


def version() -> str:
    import tomllib
    return tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]


def sh(*cmd, **kw) -> None:
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def fix_macos_proj(app: Path) -> None:
    """pyproj and rasterio both ship a libproj.25.*.dylib; rasterio's exports its symbols with an
    `internal_` prefix. PyInstaller keeps one file per name, so pyproj's extensions are pointed back
    at pyproj's own copy (still inside the bundle)."""
    fw = app / "Contents" / "Frameworks"
    for so in (fw / "pyproj").rglob("*.so"):
        deps = subprocess.run(["otool", "-L", so], capture_output=True, text=True, check=True).stdout
        for line in deps.splitlines()[1:]:
            dep = line.strip().split(" ")[0]
            if dep.startswith("@rpath/libproj."):
                rel = os.path.relpath(fw / "pyproj" / "__dot__dylibs" / dep.removeprefix("@rpath/"), so.parent)
                sh("install_name_tool", "-change", dep, f"@loader_path/{rel}", so)
    sh("codesign", "--force", "--deep", "--sign", "-", app)  # ad-hoc: required on Apple Silicon after edits


def main() -> None:
    v = version()
    shutil.rmtree(DIST, ignore_errors=True)
    sh(sys.executable, "-m", "PyInstaller", ROOT / "packaging" / "nadir.spec", "--noconfirm",
       "--distpath", DIST, "--workpath", BUILD / "work")
    arch = platform.machine().lower().replace("amd64", "x86_64")
    if sys.platform == "darwin":
        app = DIST / "Nadir.app"
        fix_macos_proj(app)
        dmg = BUILD / f"Nadir-{v}-macos-{arch}.dmg"
        stage = BUILD / "dmg"
        shutil.rmtree(stage, ignore_errors=True)
        stage.mkdir()
        shutil.copytree(app, stage / "Nadir.app", symlinks=True)
        (stage / "Applications").symlink_to("/Applications")  # drag-and-drop install
        dmg.unlink(missing_ok=True)
        sh("hdiutil", "create", "-volname", f"Nadir {v}", "-srcfolder", stage, "-ov", "-format", "UDZO", dmg)
        print(dmg)
    elif sys.platform == "win32":
        (DIST / "Nadir" / "VERSION").write_text(v)
        z = shutil.make_archive(str(BUILD / "Nadir"), "zip", DIST, "Nadir")
        sh(sys.executable, "-m", "PyInstaller", "--onefile", "--noconsole", "--noconfirm", "--name",
           f"Nadir-{v}-windows-setup", "--add-data", f"{z};.", "--icon", ROOT / "packaging" / "nadir.png",
           "--distpath", BUILD, "--workpath", BUILD / "work-setup", "--specpath", BUILD / "work-setup",
           ROOT / "packaging" / "win_setup.py")
        print(BUILD / f"Nadir-{v}-windows-setup.exe")
    else:
        appdir = BUILD / "Nadir.AppDir"
        shutil.rmtree(appdir, ignore_errors=True)
        shutil.copytree(DIST / "Nadir", appdir / "usr" / "lib" / "nadir", symlinks=True)
        (appdir / "AppRun").write_text('#!/bin/sh\nexec "$(dirname "$(readlink -f "$0")")/usr/lib/nadir/Nadir" "$@"\n')
        (appdir / "AppRun").chmod(0o755)
        (appdir / "nadir.desktop").write_text("[Desktop Entry]\nType=Application\nName=Nadir\nExec=Nadir\n"
                                              "Icon=nadir\nCategories=Science;\nTerminal=false\n")
        shutil.copy(ROOT / "packaging" / "nadir.png", appdir / "nadir.png")
        tool = os.environ.get("APPIMAGETOOL") or shutil.which("appimagetool") or "appimagetool"
        out = BUILD / f"Nadir-{v}-{arch}.AppImage"
        sh(tool, "--appimage-extract-and-run", appdir, out, env={**os.environ, "ARCH": arch})
        print(out)


if __name__ == "__main__":
    main()
