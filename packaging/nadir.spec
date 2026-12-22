# PyInstaller spec: one folder app (Nadir.app on macOS, Nadir/ with Nadir.exe on Windows and Linux).
# Build: uv run pyinstaller packaging/nadir.spec --noconfirm   (see packaging/README.md)
import sys
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules, copy_metadata

datas = (collect_data_files("nadir") + collect_data_files("wgpu") + collect_data_files("rasterio")
         + collect_data_files("pyproj") + copy_metadata("nadir") + copy_metadata("wgpu"))
binaries = collect_dynamic_libs("wgpu")
hidden = collect_submodules("nadir") + collect_submodules("rasterio") + ["wgpu.backends.wgpu_native"]

a = Analysis([SPECPATH + "/nadir_app.py"], datas=datas, binaries=binaries, hiddenimports=hidden,
             excludes=["tkinter", "matplotlib", "IPython", "pytest"])
pyz = PYZ(a.pure)
# console=True keeps stdout/stderr for the CLI and for the background jobs the app launches; on macOS
# the .app bundle still opens as a normal windowed app from Finder.
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="Nadir", console=sys.platform != "win32",
          icon=SPECPATH + "/nadir.png")
coll = COLLECT(exe, a.binaries, a.datas, name="Nadir")
if sys.platform == "darwin":
    app = BUNDLE(coll, name="Nadir.app", bundle_identifier="org.nadir.app", icon=SPECPATH + "/nadir.png",
                 info_plist={"CFBundleShortVersionString": "1.0.0", "NSHighResolutionCapable": True})
