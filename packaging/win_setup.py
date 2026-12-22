"""NadirSetup.exe: per-user Windows installer (no admin rights, no external tools). Extracts the app
to %LOCALAPPDATA%\\Programs\\Nadir, adds Start menu and desktop shortcuts, puts the folder on the
user's PATH (so `Nadir run ...` works in a terminal) and registers an uninstaller in Settings > Apps.
`NadirSetup.exe /S` installs silently (no dialog, app not opened)."""

import ctypes
import os
import shutil
import subprocess
import sys
import winreg
import zipfile
from pathlib import Path

APP = "Nadir"
UNINSTALL_KEY = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\Nadir"


def shortcut(link: Path, target: Path) -> None:
    ps = (f"$s=(New-Object -ComObject WScript.Shell).CreateShortcut('{link}');"
          f"$s.TargetPath='{target}';$s.WorkingDirectory='{target.parent}';$s.Save()")
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True, creationflags=0x08000000)


def add_to_path(folder: Path) -> None:
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment", 0, winreg.KEY_ALL_ACCESS) as k:
        try:
            path, kind = winreg.QueryValueEx(k, "Path")
        except FileNotFoundError:
            path, kind = "", winreg.REG_EXPAND_SZ
        if str(folder).lower() not in [p.lower() for p in path.split(";")]:
            winreg.SetValueEx(k, "Path", 0, kind, f"{path};{folder}" if path else str(folder))
    # tell running programs (Explorer) that the environment changed: WM_SETTINGCHANGE
    ctypes.windll.user32.SendMessageTimeoutW(0xFFFF, 0x1A, 0, "Environment", 2, 5000, ctypes.byref(ctypes.c_ulong()))


def main() -> int:
    silent = "/S" in sys.argv[1:]
    payload = Path(getattr(sys, "_MEIPASS", Path(__file__).parent)) / "Nadir.zip"
    root = Path(os.environ["LOCALAPPDATA"]) / "Programs"
    dest = root / APP
    if dest.exists():
        shutil.rmtree(dest)  # upgrade in place
    root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(payload) as z:
        z.extractall(root)  # the zip holds Nadir\...
    exe = dest / "Nadir.exe"
    menu = Path(os.environ["APPDATA"]) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Nadir.lnk"
    desktop = Path(os.environ["USERPROFILE"]) / "Desktop" / "Nadir.lnk"
    for link in (menu, desktop):
        shortcut(link, exe)
    add_to_path(dest)
    (dest / "uninstall.cmd").write_text(
        f'@echo off\r\ndel "{menu}" "{desktop}" 2>nul\r\n'
        f'reg delete "HKCU\\{UNINSTALL_KEY}" /f >nul 2>&1\r\n'
        f'cd /d "%TEMP%" && start "" /b cmd /c "timeout /t 2 >nul & rmdir /s /q "{dest}""\r\n')
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, UNINSTALL_KEY) as k:
        for name, value in {"DisplayName": APP, "DisplayVersion": (dest / "VERSION").read_text().strip(),
                            "Publisher": "Nadir contributors", "InstallLocation": str(dest),
                            "DisplayIcon": str(exe), "UninstallString": f'"{dest / "uninstall.cmd"}"'}.items():
            winreg.SetValueEx(k, name, 0, winreg.REG_SZ, value)
        winreg.SetValueEx(k, "NoModify", 0, winreg.REG_DWORD, 1)
    if not silent:
        ctypes.windll.user32.MessageBoxW(0, f"Nadir is installed in {dest}.\nIt is in the Start menu and on the desktop.",
                                         "Nadir", 0x40)
        subprocess.Popen([str(exe)], cwd=str(dest))
    print(dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
