"""Model inspector for RVC v2 (.pth), FAISS (.index), and ONNX (.onnx) artifacts."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any


def inspect_model_file(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        return {
            "format": "missing",
            "sample_rate": None,
            "has_f0": None,
            "version": None,
            "vector_count": None,
            "dimension": None,
            "inputs": [],
            "outputs": [],
            "valid": False,
            "note": f"File not found: {p}",
        }

    ext = p.suffix.lower()
    if ext == ".onnx":
        return _inspect_onnx(p)
    if ext == ".index":
        return _inspect_faiss_index(p)
    if ext in (".pth", ".pt", ".safetensors"):
        return _inspect_pth(p)

    return {
        "format": ext.lstrip(".") or "unknown",
        "sample_rate": None,
        "has_f0": None,
        "version": None,
        "vector_count": None,
        "dimension": None,
        "inputs": [],
        "outputs": [],
        "valid": False,
        "note": f"Unsupported model extension: {ext}",
    }


def _inspect_onnx(path: Path) -> dict[str, Any]:
    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        inputs = [f"{i.name}:{i.shape}" for i in sess.get_inputs()]
        outputs = [f"{o.name}:{o.shape}" for o in sess.get_outputs()]
        return {
            "format": "onnx",
            "sample_rate": 48000,
            "has_f0": any("pitch" in i.lower() or "f0" in i.lower() for i in inputs),
            "version": "onnx",
            "vector_count": None,
            "dimension": None,
            "inputs": inputs,
            "outputs": outputs,
            "valid": True,
            "note": f"ONNX session verified ({len(inputs)} inputs, {len(outputs)} outputs)",
        }
    except ImportError:
        size_mb = path.stat().st_size / (1024 * 1024)
        return {
            "format": "onnx",
            "sample_rate": None,
            "has_f0": None,
            "version": "onnx",
            "vector_count": None,
            "dimension": None,
            "inputs": [],
            "outputs": [],
            "valid": size_mb > 0.001,
            "note": f"ONNX file present ({size_mb:.1f} MB); install onnxruntime for graph introspection",
        }
    except Exception as exc:
        return {
            "format": "onnx",
            "sample_rate": None,
            "has_f0": None,
            "version": None,
            "vector_count": None,
            "dimension": None,
            "inputs": [],
            "outputs": [],
            "valid": False,
            "note": f"ONNX validation failed: {exc}",
        }


def _inspect_faiss_index(path: Path) -> dict[str, Any]:
    try:
        with path.open("rb") as f:
            header = f.read(32)
        if len(header) < 16:
            return {
                "format": "faiss_index",
                "sample_rate": None,
                "has_f0": None,
                "version": None,
                "vector_count": None,
                "dimension": None,
                "inputs": [],
                "outputs": [],
                "valid": False,
                "note": "Truncated FAISS index header",
            }
        fourcc = header[:4]
        dim = struct.unpack_from("<I", header, 4)[0]
        ntotal = struct.unpack_from("<Q", header, 8)[0] if len(header) >= 16 else None
        # Also attempt exact inspection when faiss is installed.
        try:
            import faiss

            idx = faiss.read_index(str(path))
            return {
                "format": "faiss_index",
                "sample_rate": None,
                "has_f0": None,
                "version": fourcc.decode("ascii", errors="ignore"),
                "vector_count": int(idx.ntotal),
                "dimension": int(idx.d),
                "inputs": [],
                "outputs": [],
                "valid": True,
                "note": f"FAISS index verified: {idx.ntotal} vectors × {idx.d}D",
            }
        except Exception:
            return {
                "format": "faiss_index",
                "sample_rate": None,
                "has_f0": None,
                "version": fourcc.decode("ascii", errors="ignore"),
                "vector_count": int(ntotal) if ntotal is not None else None,
                "dimension": int(dim),
                "inputs": [],
                "outputs": [],
                "valid": 0 < dim <= 4096,
                "note": f"FAISS header parsed ({fourcc!r}, dim={dim})",
            }
    except Exception as exc:
        return {
            "format": "faiss_index",
            "sample_rate": None,
            "has_f0": None,
            "version": None,
            "vector_count": None,
            "dimension": None,
            "inputs": [],
            "outputs": [],
            "valid": False,
            "note": str(exc),
        }


def _inspect_pth(path: Path) -> dict[str, Any]:
    size_mb = path.stat().st_size / (1024 * 1024)
    try:
        import torch

        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
        if not isinstance(ckpt, dict):
            return {
                "format": "rvc_pth",
                "sample_rate": None,
                "has_f0": None,
                "version": None,
                "vector_count": None,
                "dimension": None,
                "inputs": [],
                "outputs": [],
                "valid": False,
                "note": "Checkpoint root object is not a dict",
            }
        sr = ckpt.get("sr")
        if isinstance(sr, str) and sr.endswith("k"):
            sr = int(sr[:-1]) * 1000
        elif isinstance(sr, (int, float)):
            sr = int(sr)
        else:
            cfg = ckpt.get("config")
            sr = int(cfg[-1]) if isinstance(cfg, (list, tuple)) and cfg else None
        has_f0 = bool(ckpt.get("f0", 1))
        version = str(ckpt.get("version", "v2"))
        return {
            "format": "rvc_pth",
            "sample_rate": sr,
            "has_f0": has_f0,
            "version": version,
            "vector_count": None,
            "dimension": 768 if version == "v2" else 256,
            "inputs": ["phone", "pitch", "pitchf", "sid"],
            "outputs": ["audio"],
            "valid": "weight" in ckpt,
            "note": f"RVC {version} checkpoint ({sr or 'unknown'} Hz, f0={has_f0}, {size_mb:.1f} MB)",
        }
    except ImportError:
        return {
            "format": path.suffix.lstrip("."),
            "sample_rate": None,
            "has_f0": None,
            "version": "rvc_unverified",
            "vector_count": None,
            "dimension": None,
            "inputs": [],
            "outputs": [],
            "valid": size_mb > 0.01,
            "note": f"Checkpoint stored ({size_mb:.1f} MB); install torch to inspect weights & sample rate",
        }
    except Exception as exc:
        return {
            "format": "rvc_pth",
            "sample_rate": None,
            "has_f0": None,
            "version": None,
            "vector_count": None,
            "dimension": None,
            "inputs": [],
            "outputs": [],
            "valid": False,
            "note": f"Checkpoint inspection error: {exc}",
        }
