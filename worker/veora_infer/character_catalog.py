"""Unified Character & Base Model Catalog for Veora.

Resolves character aliases (e.g., '弦卷心' / '闲卷心' / 'KKR' / 'kokoro'),
any BanG Dream character from `Wanlau/RVC_BanGDream`, direct `hf://repo/subdir` specs,
or local `.pth` + `.index` files, and caches shared base models (`rmvpe.pt`, `contentvec`).
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download, snapshot_download

LOCAL_STUDIO_PREFERRED: dict[str, tuple[str, str]] = {
    "kkr": ("弦卷心 (KKR · Studio TITAN-48k)", "Kokoro_Studio_TITAN_48k"),
    "kokoro": ("弦卷心 (KKR · Studio TITAN-48k)", "Kokoro_Studio_TITAN_48k"),
    "弦卷心": ("弦卷心 (KKR · Studio TITAN-48k)", "Kokoro_Studio_TITAN_48k"),
    "闲卷心": ("弦卷心 (KKR · Studio TITAN-48k)", "Kokoro_Studio_TITAN_48k"),
    "弦巻こころ": ("弦卷心 (KKR · Studio TITAN-48k)", "Kokoro_Studio_TITAN_48k"),
    "心": ("弦卷心 (KKR · Studio TITAN-48k)", "Kokoro_Studio_TITAN_48k"),
}

CHARACTER_ALIASES: dict[str, tuple[str, str, str]] = {
    "kkr": ("弦卷心 (KKR)", "Wanlau/RVC_BanGDream", "Kokoro_v2_48k"),
    "kokoro": ("弦卷心 (KKR)", "Wanlau/RVC_BanGDream", "Kokoro_v2_48k"),
    "弦卷心": ("弦卷心 (KKR)", "Wanlau/RVC_BanGDream", "Kokoro_v2_48k"),
    "闲卷心": ("弦卷心 (KKR)", "Wanlau/RVC_BanGDream", "Kokoro_v2_48k"),
    "弦巻こころ": ("弦卷心 (KKR)", "Wanlau/RVC_BanGDream", "Kokoro_v2_48k"),
    "心": ("弦卷心 (KKR)", "Wanlau/RVC_BanGDream", "Kokoro_v2_48k"),
    "kkr-base": ("弦卷心 (KKR · Base 60e)", "Wanlau/RVC_BanGDream", "Kokoro_v2_48k"),
    "kasumi": ("户山香澄", "Wanlau/RVC_BanGDream", "Kasumi_v2_48k"),
    "ran": ("美竹兰", "Wanlau/RVC_BanGDream", "Ran_v2_48k"),
    "aya": ("丸山彩", "Wanlau/RVC_BanGDream", "MaruyamaAya_v2"),
    "yukina": ("凑友希那", "Wanlau/RVC_BanGDream", "Yukina_v2_48k"),
    "mashiro": ("仓田真白", "Wanlau/RVC_BanGDream", "Mashiro_v2_48k"),
    "anon": ("千早爱音", "Wanlau/RVC_BanGDream", "Anon_v2"),
    "soyo": ("长崎素世", "Wanlau/RVC_BanGDream", "Soyo1_v2"),
    "rana": ("要乐奈", "Wanlau/RVC_BanGDream", "Rana_v2"),
    "rui": ("八潮瑠唯", "Wanlau/RVC_BanGDream", "Rui_v2_48k"),
    "moca": ("青叶摩卡", "Wanlau/RVC_BanGDream", "Moca_v2_48k"),
    "rinko": ("白金燐子", "Wanlau/RVC_BanGDream", "Rinko1_v2_48k"),
    "misaki": ("奥泽美咲", "Wanlau/RVC_BanGDream", "Misaki_v2_48k"),
    "kanon": ("松原花音", "Wanlau/RVC_BanGDream", "Kanon_v2_48k"),
}


def veora_models_root() -> Path:
    """Resolve cross-platform model cache root matching Rust `veora_core::default_data_dir()`."""
    override = os.environ.get("VEORA_MODELS_DIR", "").strip()
    if override:
        base = Path(override)
    elif sys.platform == "win32":
        local = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
        base = (Path(local) / "Veora" / "models") if local else (Path.home() / "AppData" / "Local" / "Veora" / "models")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support" / "Veora" / "models"
    else:
        xdg = os.environ.get("XDG_DATA_HOME")
        base = (Path(xdg) / "veora" / "models") if xdg else (Path.home() / ".local" / "share" / "veora" / "models")
    base.mkdir(parents=True, exist_ok=True)
    return base


def ensure_rmvpe_weight() -> Path:
    dest_dir = veora_models_root() / "base"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / "rmvpe.pt"
    if dest.is_file() and dest.stat().st_size > 100_000_000:
        return dest
    downloaded = hf_hub_download(
        repo_id="lj1995/VoiceConversionWebUI",
        filename="rmvpe.pt",
        local_dir=str(dest_dir),
    )
    return Path(downloaded)


def ensure_contentvec_dir() -> Path:
    dest_dir = veora_models_root() / "base" / "contentvec"
    if (dest_dir / "config.json").is_file() and (
        (dest_dir / "pytorch_model.bin").is_file() or (dest_dir / "model.safetensors").is_file()
    ):
        return dest_dir
    snapshot_root = veora_models_root() / "base" / "_cv_dl"
    snapshot_download(
        repo_id="Politrees/RVC_resources",
        allow_patterns=["embedders/transformers/contentvec/*"],
        local_dir=str(snapshot_root),
    )
    src = snapshot_root / "embedders" / "transformers" / "contentvec"
    if src.is_dir():
        if not dest_dir.exists():
            src.rename(dest_dir)
        return dest_dir
    return src


def _list_hf_subdir(repo_id: str, subdir: str) -> list[dict[str, Any]]:
    url = f"https://huggingface.co/api/models/{repo_id}/tree/main/{subdir}".rstrip("/")
    req = urllib.request.Request(url, headers={"User-Agent": "veora-workstation/1.0"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def resolve_character_model(query: str) -> dict[str, Any]:
    """Resolve character name, alias, `hf://repo/subdir`, or local `.pth` path into cached local files."""
    q = query.strip()
    local_p = Path(q)
    if local_p.is_file():
        index_guess = next(iter(local_p.parent.glob("*.index")), None)
        return {
            "name": local_p.stem,
            "kind": "rvc_v2",
            "repo_id": "local",
            "weight_path": str(local_p.resolve()),
            "index_path": str(index_guess.resolve()) if index_guess else None,
            "contentvec_path": str(ensure_contentvec_dir()),
        }

    q_lower = q.lower()
    if q_lower in LOCAL_STUDIO_PREFERRED:
        pref_name, local_subdir = LOCAL_STUDIO_PREFERRED[q_lower]
        pref_dir = veora_models_root() / "characters" / local_subdir
        if pref_dir.is_dir():
            pth_cand = next(
                (p for p in sorted(pref_dir.glob("*.pth")) if p.is_file() and p.stat().st_size > 1_000_000),
                None,
            )
            if pth_cand is not None:
                idx_cand = next(
                    (p for p in sorted(pref_dir.glob("*.index")) if p.is_file() and p.stat().st_size > 100_000),
                    None,
                )
                contentvec_dir = ensure_contentvec_dir()
                ensure_rmvpe_weight()
                return {
                    "name": pref_name,
                    "kind": "rvc_v2",
                    "repo_id": "local:studio_titan_48k",
                    "weight_path": str(pth_cand.resolve()),
                    "index_path": str(idx_cand.resolve()) if idx_cand else None,
                    "contentvec_path": str(contentvec_dir.resolve()),
                }

    if q_lower in CHARACTER_ALIASES:
        display_name, repo_id, subdir = CHARACTER_ALIASES[q_lower]
    elif q.startswith("hf://"):
        parts = q[len("hf://") :].split("/", 2)
        if len(parts) < 2:
            raise ValueError(f"Invalid HF specifier: {query} (expected hf://owner/repo[/subdir])")
        repo_id = f"{parts[0]}/{parts[1]}"
        subdir = parts[2] if len(parts) == 3 else ""
        display_name = subdir.split("/")[-1] if subdir else parts[1]
    else:
        # Dynamic lookup across Wanlau/RVC_BanGDream directory names.
        entries = _list_hf_subdir("Wanlau/RVC_BanGDream", "")
        match = next(
            (e["path"] for e in entries if e.get("type") == "directory" and q_lower in e["path"].lower()),
            None,
        )
        if not match:
            raise ValueError(
                f"Character '{query}' not found in built-in catalog or BanG Dream repo. "
                "Use hf://owner/repo/subdir, a local .pth path, or --reference <clip.wav>."
            )
        display_name = match
        repo_id = "Wanlau/RVC_BanGDream"
        subdir = match

    files = _list_hf_subdir(repo_id, subdir)
    pth_entry = next((f["path"] for f in files if f["path"].endswith(".pth")), None)
    idx_entry = next((f["path"] for f in files if f["path"].endswith(".index")), None)
    if not pth_entry:
        raise ValueError(f"No .pth weight found in {repo_id}/{subdir}")

    char_dir = veora_models_root() / "characters" / subdir.replace("/", "_")
    char_dir.mkdir(parents=True, exist_ok=True)
    local_weight_candidate = char_dir / Path(pth_entry).name
    if local_weight_candidate.is_file() and local_weight_candidate.stat().st_size > 1_000_000:
        weight_local = local_weight_candidate
    else:
        weight_local = Path(
            hf_hub_download(repo_id=repo_id, filename=pth_entry, local_dir=str(char_dir))
        )
    index_local = None
    if idx_entry:
        local_idx_candidate = char_dir / Path(idx_entry).name
        if local_idx_candidate.is_file() and local_idx_candidate.stat().st_size > 100_000:
            index_local = local_idx_candidate
        else:
            index_local = Path(
                hf_hub_download(repo_id=repo_id, filename=idx_entry, local_dir=str(char_dir))
            )
    contentvec_dir = ensure_contentvec_dir()
    ensure_rmvpe_weight()

    return {
        "name": display_name,
        "kind": "rvc_v2",
        "repo_id": repo_id,
        "weight_path": str(weight_local.resolve()),
        "index_path": str(index_local.resolve()) if index_local else None,
        "contentvec_path": str(contentvec_dir.resolve()),
    }
