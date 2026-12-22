"""Minimal PLY point clouds (vertex element only). Coordinates as double so UTM keeps mm precision."""

from pathlib import Path

import numpy as np

_TYPES = {"char": "i1", "uchar": "u1", "short": "i2", "ushort": "u2", "int": "i4", "uint": "u4",
          "float": "f4", "double": "f8", "int8": "i1", "uint8": "u1", "int16": "i2", "uint16": "u2",
          "int32": "i4", "uint32": "u4", "float32": "f4", "float64": "f8"}
_NAMES = {"i1": "char", "u1": "uchar", "i2": "short", "u2": "ushort", "i4": "int", "u4": "uint",
          "f4": "float", "f8": "double"}


def write_ply(path: Path, xyz: np.ndarray, rgb: np.ndarray | None = None, normals: np.ndarray | None = None,
              comments=(), extra: dict[str, np.ndarray] | None = None, transform=None, chunk: int = 2_000_000) -> None:
    """Binary PLY. `transform` (N,3)->(N,3) is applied chunk by chunk (e.g. ENU -> UTM), so large clouds
    never exist twice in memory."""
    fields = [("x", "<f8"), ("y", "<f8"), ("z", "<f8")]
    if normals is not None:
        fields += [("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4")]
    if rgb is not None:
        fields += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
    for name, a in (extra or {}).items():
        fields.append((name, "<" + np.asarray(a).dtype.str[1:]))
    n = len(xyz)
    header = ["ply", "format binary_little_endian 1.0", *[f"comment {c}" for c in comments],
              f"element vertex {n}", *[f"property {_NAMES[np.dtype(t).str[1:]]} {name}" for name, t in fields],
              "end_header"]
    with open(path, "wb") as f:
        f.write(("\n".join(header) + "\n").encode())
        for a in range(0, n, chunk):
            b = min(n, a + chunk)
            v = np.empty(b - a, fields)
            pts = np.asarray(xyz[a:b], np.float64)
            v["x"], v["y"], v["z"] = (transform(pts) if transform else pts).T
            if normals is not None:
                v["nx"], v["ny"], v["nz"] = np.asarray(normals[a:b], np.float32).T
            if rgb is not None:
                v["red"], v["green"], v["blue"] = np.asarray(rgb[a:b], np.uint8).T
            for name, arr in (extra or {}).items():
                v[name] = arr[a:b]
            v.tofile(f)


def read_ply(path: Path, mmap: bool = False) -> np.ndarray:
    """Vertex element as a structured array (binary little-endian or ASCII). mmap: map a binary file
    instead of reading it (columns load on access)."""
    with open(path, "rb") as f:
        if f.readline().strip() != b"ply":
            raise ValueError(f"{path} is not a PLY file")
        fmt, n, fields, element = None, 0, [], None
        while (line := f.readline().decode("ascii", "ignore").split()) != ["end_header"]:
            if not line:
                continue
            if line[0] == "format":
                fmt = line[1]
            elif line[0] == "element":
                element = line[1]
                if element == "vertex":
                    n = int(line[2])
            elif line[0] == "property" and element == "vertex" and line[1] != "list":
                fields.append((line[2], ("<" if fmt != "binary_big_endian" else ">") + _TYPES[line[1]]))
        if fmt == "ascii":
            rows = np.loadtxt(f, max_rows=n, ndmin=2, usecols=range(len(fields)))
            v = np.empty(n, fields)
            for k, (name, _) in enumerate(fields):
                v[name] = rows[:, k]
            return v
        if mmap:
            return np.memmap(path, np.dtype(fields), "r", offset=f.tell(), shape=(n,))
        return np.frombuffer(f.read(np.dtype(fields).itemsize * n), fields, count=n)


def _header(f) -> tuple[list[bytes], int]:
    lines, n = [], 0
    while True:
        line = f.readline()
        lines.append(line)
        if line.startswith(b"element vertex"):
            n = int(line.split()[2])
        if line.strip() == b"end_header":
            return lines, n


def concat(paths, out: Path, chunk: int = 1 << 26) -> None:
    """Concatenate binary PLYs with the same vertex layout into one, streaming (no full load)."""
    import shutil
    heads = []
    for p in paths:
        with open(p, "rb") as f:
            heads.append(_header(f))
    total = sum(n for _, n in heads)
    lines = [b"element vertex %d\n" % total if ln.startswith(b"element vertex") else ln for ln in heads[0][0]]
    with open(out, "wb") as dst:
        dst.write(b"".join(lines))
        for p in paths:
            with open(p, "rb") as f:
                _header(f)
                shutil.copyfileobj(f, dst, chunk)
