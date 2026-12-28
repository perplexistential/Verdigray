"""A mesh as raw numbers in two files, as src/raw_mesh.h reads them (mrt-195): the shape (triangles, texture
coordinates), which stays for a whole shot, and the points (positions, normals), one file per shutter key.
Bytes in, bytes out: the exporter decides on names. src/raw_mesh.h describes the format."""
import struct

import numpy as np

ORDER, VERSION, MASK = 0x01020304, 1, (1 << 64) - 1


def sum_of(counts, *arrays):
    """raw_mesh.h sumOf: over the counts (as u64) and the arrays' 32-bit words, in a row."""
    a = b = at = 0
    for x in (np.array(counts, "<u8"),) + arrays:
        w = np.frombuffer(np.ascontiguousarray(x).tobytes(), "<u4").astype(np.uint64)
        a += int(w.sum(dtype=np.uint64))
        # sum (at + i + 1) w = at * sum w + sum (i + 1) w, all mod 2^64
        b += at * int(w.sum(dtype=np.uint64)) + int((np.arange(1, len(w) + 1, dtype=np.uint64) * w).sum(dtype=np.uint64))
        at += len(w)
    return a & MASK, b & MASK


def shape_bytes(vertices, normals, uv, v, t, n):
    """vertices, normals: how many the points files have; uv: (k, 2) or None; v, t, n: (triangles, 3) numbers from 0
    of each corner's vertex, texture coordinate and normal (t, n: None without). Returns (the file, the shape's id)."""
    uv = np.empty((0, 2), "<f4") if uv is None else np.asarray(uv, "<f4")
    if (t is None) != (len(uv) == 0) or (n is None) != (normals == 0):
        raise ValueError("raw mesh: texture coordinates or normals without their corners, or the other way round")
    faces = [np.asarray(x, "<i4") for x in (v, t, n) if x is not None]
    for x, most in zip((v, t, n), (vertices, len(uv), normals)):
        if x is not None and len(x) and (x.min() < 0 or x.max() >= most):
            raise ValueError("raw mesh: a triangle names a corner that is not there")
    if not np.isfinite(uv).all():
        raise ValueError("raw mesh: a texture coordinate is not a number")
    counts = (vertices, len(uv), normals, len(v))
    ident = sum_of(counts, uv, *faces)
    return (struct.pack("<8sII6Q", b"VGSHAPE\n", ORDER, VERSION, *counts, *ident) + uv.tobytes()
            + b"".join(x.tobytes() for x in faces)), ident


def points_bytes(pos, nrm, ident):
    """pos: (vertices, 3); nrm: (normals, 3) or None; ident: the id of the shape they belong to."""
    pos = np.asarray(pos, "<f4")
    nrm = np.empty((0, 3), "<f4") if nrm is None else np.asarray(nrm, "<f4")
    if not (np.isfinite(pos).all() and np.isfinite(nrm).all()):
        raise ValueError("raw mesh: a position or normal is not a number (inf or nan): did the cloth or the armature blow up?")
    counts = (len(pos), len(nrm))
    return struct.pack("<8sII6Q", b"VGPOINTS", ORDER, VERSION, *counts, *ident, *sum_of(counts, pos, nrm)) + pos.tobytes() + nrm.tobytes()
