"""Zero-copy POSIX /dev/shm slab bridge matching Rust `veora-ipc/src/shm.rs` byte-for-byte."""

from __future__ import annotations

import mmap
import os
import struct
import tempfile
import uuid
import zlib
from pathlib import Path

import numpy as np

SHM_MAGIC = b"VEORASHM"
SHM_VERSION = 1
SHM_HEADER_STRUCT = struct.Struct("<8sIIIIQQII16s")
SHM_HEADER_SIZE = SHM_HEADER_STRUCT.size
assert SHM_HEADER_SIZE == 64

LAYOUT_PLANAR_AUDIO_F32 = 0
LAYOUT_F0_CURVE_F32 = 1


def shm_base_dir() -> Path:
    dev_shm = Path("/dev/shm")
    if dev_shm.is_dir():
        return dev_shm
    xdg = os.environ.get("XDG_RUNTIME_DIR")
    if xdg and Path(xdg).is_dir():
        return Path(xdg)
    return Path(tempfile.gettempdir())


def read_shm_array(path: str | Path, verify_crc: bool = False) -> tuple[np.ndarray, int, int]:
    """Read a shared-memory slab directly into a NumPy float32 view/copy.

    Returns `(array, sample_rate, layout)` where:
    - For `LAYOUT_PLANAR_AUDIO_F32`: shape `(channels, num_frames)`
    - For `LAYOUT_F0_CURVE_F32`: shape `(num_frames,)`
    """
    p = Path(path)
    with p.open("rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            if len(mm) < SHM_HEADER_SIZE:
                raise ValueError(f"SHM slab too small: {len(mm)} bytes")
            magic, version, channels, sr, layout, num_frames, payload_bytes, crc32, _flags, _ = (
                SHM_HEADER_STRUCT.unpack_from(mm, 0)
            )
            if magic != SHM_MAGIC:
                raise ValueError(f"Invalid SHM magic: {magic!r}")
            if version != SHM_VERSION:
                raise ValueError(f"Unsupported SHM version: {version}")
            if len(mm) < SHM_HEADER_SIZE + payload_bytes:
                raise ValueError(
                    f"Truncated SHM slab: {len(mm)} < {SHM_HEADER_SIZE + payload_bytes}"
                )
            raw_view = memoryview(mm)[SHM_HEADER_SIZE : SHM_HEADER_SIZE + payload_bytes]
            try:
                if verify_crc and crc32 != 0:
                    actual_crc = zlib.crc32(raw_view) & 0xFFFFFFFF
                    if actual_crc != crc32:
                        raise ValueError(f"SHM CRC32 mismatch: {actual_crc:#x} != {crc32:#x}")
                # Materialize contiguous owned array so mmap can close deterministically without dangling pointers.
                arr = np.frombuffer(raw_view, dtype=np.float32).copy()
            finally:
                raw_view.release()
            if layout == LAYOUT_PLANAR_AUDIO_F32:
                arr = arr.reshape((channels, num_frames))
            elif layout == LAYOUT_F0_CURVE_F32:
                arr = arr.reshape((num_frames,))
            else:
                raise ValueError(f"Unknown SHM layout: {layout}")
            return arr, int(sr), int(layout)
        finally:
            mm.close()


def write_shm_array(
    array: np.ndarray,
    sample_rate: int,
    layout: int = LAYOUT_PLANAR_AUDIO_F32,
    compute_crc: bool = True,
    prefix: str = "veora_out",
) -> dict:
    """Write a float32 NumPy array into a newly allocated POSIX `/dev/shm` slab."""
    arr = np.ascontiguousarray(array, dtype=np.float32)
    if layout == LAYOUT_PLANAR_AUDIO_F32:
        if arr.ndim == 1:
            arr = arr[np.newaxis, :]
        channels, num_frames = int(arr.shape[0]), int(arr.shape[1])
    elif layout == LAYOUT_F0_CURVE_F32:
        arr = arr.reshape((-1,))
        channels, num_frames = 1, int(arr.shape[0])
    else:
        raise ValueError(f"Unsupported layout: {layout}")

    payload = arr.tobytes(order="C")
    payload_bytes = len(payload)
    total_size = SHM_HEADER_SIZE + payload_bytes
    crc32 = (zlib.crc32(payload) & 0xFFFFFFFF) if compute_crc else 0

    path = shm_base_dir() / f"{prefix}_{uuid.uuid4().hex}.shm"
    with path.open("w+b") as f:
        f.truncate(total_size)
        mm = mmap.mmap(f.fileno(), total_size, access=mmap.ACCESS_WRITE)
        try:
            mm[SHM_HEADER_SIZE:total_size] = payload
            header = SHM_HEADER_STRUCT.pack(
                SHM_MAGIC,
                SHM_VERSION,
                channels,
                int(sample_rate),
                int(layout),
                num_frames,
                payload_bytes,
                crc32,
                1,
                b"\x00" * 16,
            )
            mm[0:SHM_HEADER_SIZE] = header
            mm.flush()
        finally:
            mm.close()

    return {
        "path": str(path),
        "sample_rate": int(sample_rate),
        "channels": channels,
        "num_frames": num_frames,
    }
