from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from veora_infer.pipelines.dereverb import run_dereverb
from veora_infer.pipelines.pitch import run_pitch_extract
from veora_infer.pipelines.separation import run_separation
from veora_infer.pipelines.voice_convert import run_voice_convert
from veora_infer.shm_bridge import (
    LAYOUT_F0_CURVE_F32,
    LAYOUT_PLANAR_AUDIO_F32,
    read_shm_array,
    write_shm_array,
)
from veora_infer.vram_governor import VramGovernor


def _make_vocal_mix(sr: int = 48000, seconds: float = 1.5) -> tuple[np.ndarray, np.ndarray]:
    n = int(sr * seconds)
    t = np.arange(n, dtype=np.float32) / sr
    vocal = 0.35 * np.sin(2.0 * np.pi * 330.0 * t) + 0.15 * np.sin(2.0 * np.pi * 660.0 * t)
    pad_l = 0.12 * np.sin(2.0 * np.pi * 130.81 * t)
    pad_r = 0.12 * np.sin(2.0 * np.pi * 196.0 * t)
    mix = np.stack([vocal + pad_l, vocal + pad_r], axis=0).astype(np.float32)
    ref = (0.3 * np.sin(2.0 * np.pi * 440.0 * t) + 0.2 * np.sin(2.0 * np.pi * 880.0 * t)).astype(np.float32)
    return mix, np.stack([ref, ref], axis=0)


def test_shm_audio_and_f0_roundtrip() -> None:
    arr = np.random.default_rng(42).standard_normal((2, 4096), dtype=np.float32)
    ref = write_shm_array(arr, 48000, LAYOUT_PLANAR_AUDIO_F32, compute_crc=True, prefix="veora_test")
    try:
        loaded, sr, layout = read_shm_array(ref["path"], verify_crc=True)
        assert sr == 48000
        assert layout == LAYOUT_PLANAR_AUDIO_F32
        assert np.array_equal(loaded, arr)
    finally:
        Path(ref["path"]).unlink(missing_ok=True)

    f0 = np.linspace(110.0, 440.0, 200, dtype=np.float32)
    f0_ref = write_shm_array(f0, 48000, LAYOUT_F0_CURVE_F32, compute_crc=True, prefix="veora_test_f0")
    try:
        loaded_f0, sr, layout = read_shm_array(f0_ref["path"], verify_crc=True)
        assert sr == 48000
        assert layout == LAYOUT_F0_CURVE_F32
        assert np.array_equal(loaded_f0, f0)
    finally:
        Path(f0_ref["path"]).unlink(missing_ok=True)


def test_vram_governor_and_oom_circuit_breaker() -> None:
    gov = VramGovernor()
    info = gov.hardware_info()
    assert info["vram_total_mb"] > 0
    assert info["vram_budget_mb"] <= info["vram_total_mb"]

    attempts: list[tuple[int, str]] = []

    def flaky_fn(chunk_frames: int, device: str) -> str:
        attempts.append((chunk_frames, device))
        if device == "gpu":
            raise RuntimeError("HIP out of memory")
        return f"ok:{chunk_frames}:{device}"

    res, warnings = gov.run_with_oom_circuit_breaker(
        flaky_fn,
        initial_chunk_frames=96000,
        min_chunk_frames=24000,
        preferred_device="gpu",
    )
    assert res == "ok:24000:cpu"
    assert len(attempts) == 4
    assert any("falling back to CPU" in w for w in warnings)


def test_full_worker_pipeline_stages() -> None:
    gov = VramGovernor()
    sr = 48000
    mix, ref = _make_vocal_mix(sr, seconds=1.2)
    noop_cb = lambda _f, _m: None  # noqa: E731
    never_cancel = lambda: False  # noqa: E731

    vocal, backing, sep_backend, _ = run_separation(
        mix, sr, None, gov, noop_cb, never_cancel, force_dsp=True
    )
    assert vocal.shape == mix.shape
    assert backing.shape == mix.shape
    assert np.max(np.abs((vocal + backing) - mix)) < 1e-4
    assert sep_backend

    dry, hrm, dr_backend, _ = run_dereverb(
        vocal, sr, 0.5, None, gov, noop_cb, never_cancel, force_dsp=True
    )
    assert dry.shape == vocal.shape
    assert hrm.shape == vocal.shape
    assert dr_backend

    f0, conf, f0_backend, _ = run_pitch_extract(dry, sr, "yin_fft", 480, None, gov, noop_cb, never_cancel)
    voiced = f0[f0 > 0]
    assert voiced.size > 50
    assert abs(float(np.median(voiced)) - 330.0) < 3.0
    assert f0_backend

    target_f0 = f0 * (2.0 ** (3.0 / 12.0))
    conv, vc_backend, _ = run_voice_convert(
        vocal=dry,
        sample_rate=sr,
        engine="seed_vc",
        source_f0=f0,
        target_f0=target_f0,
        hop_samples=480,
        semitones=3.0,
        index_rate=0.5,
        protect=0.33,
        formant_shift=1.08,
        model_path=None,
        index_path=None,
        contentvec_path=None,
        reference_vocal=ref,
        governor=gov,
        progress_cb=noop_cb,
        cancel_check=never_cancel,
    )
    assert conv.shape == dry.shape
    assert np.all(np.isfinite(conv))
    assert float(np.std(conv)) > 0.05
    assert vc_backend

    # Verify fundamental energy shifted cleanly up +3 semitones (330 Hz -> ~392 Hz).
    spec = np.abs(np.fft.rfft(conv[0]))
    freqs = np.fft.rfftfreq(conv.shape[1], 1.0 / sr)
    band = (freqs >= 250.0) & (freqs <= 550.0)
    peak_hz = float(freqs[band][np.argmax(spec[band])])
    assert abs(peak_hz - 392.4) < 8.0, f"expected fundamental peak ~392.4 Hz, got {peak_hz:.2f} Hz"
    assert os.getpid() > 0


def test_worker_server_tcp_ping_and_shutdown() -> None:
    import asyncio
    import json
    import socket
    import struct

    from veora_infer.server import WorkerServer

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    async def _run() -> None:
        server = WorkerServer(tcp_addr=f"127.0.0.1:{port}")
        task = asyncio.create_task(server.serve())
        reader = writer = None
        for _ in range(100):
            try:
                reader, writer = await asyncio.open_connection("127.0.0.1", port)
                break
            except OSError:
                await asyncio.sleep(0.02)
        assert reader is not None and writer is not None

        async def _rpc(req_id: int, method: str) -> dict:
            payload = json.dumps({"jsonrpc": "2.0", "id": req_id, "method": method, "params": {}}).encode("utf-8")
            writer.write(struct.pack(">I", len(payload)) + payload)
            await writer.drain()
            len_bytes = await reader.readexactly(4)
            (frame_len,) = struct.unpack(">I", len_bytes)
            body = await reader.readexactly(frame_len)
            return json.loads(body.decode("utf-8"))

        try:
            ping_resp = await _rpc(1, "ping")
            assert ping_resp["result"] == {"ok": True}
            shut_resp = await _rpc(2, "shutdown")
            assert shut_resp["result"] == {"ok": True}
        finally:
            writer.close()
            await writer.wait_closed()
            await asyncio.wait_for(task, timeout=5.0)

    asyncio.run(_run())


def test_rvc_cross_gender_guide_and_f0_smoothing() -> None:
    from veora_infer.pipelines.voice_convert import preshift_contentvec_guide, smooth_voiced_f0_log

    # Unvoiced zeros must remain exact zeros, while jitter inside voiced segments is smoothed.
    f0 = np.array(
        [0.0, 0.0, 220.0, 232.0, 210.0, 228.0, 215.0, 226.0, 219.0, 0.0, 0.0],
        dtype=np.float32,
    )
    smoothed = smooth_voiced_f0_log(f0, sigma=1.8)
    assert smoothed.shape == f0.shape
    assert np.all(smoothed[f0 == 0.0] == 0.0)
    assert np.all(smoothed[f0 > 0.0] > 0.0)
    assert float(np.std(smoothed[f0 > 0.0])) < float(np.std(f0[f0 > 0.0]))

    sr = 16000
    t = np.arange(sr, dtype=np.float32) / sr
    sig = (0.3 * np.sin(2.0 * np.pi * 220.0 * t) + 0.15 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    guide = preshift_contentvec_guide(sig, ratio=1.36)
    assert guide.shape == sig.shape
    assert guide.dtype == np.float32
    assert np.all(np.isfinite(guide))
    assert float(np.std(guide)) > 0.05

    passthrough = preshift_contentvec_guide(sig, ratio=1.0)
    assert np.array_equal(passthrough, sig)


def test_karaoke_lead_rescue_guard() -> None:
    from veora_infer.pipelines.dereverb import rescue_karaoke_lead_drops

    sr = 48000
    n = sr * 2
    t = np.arange(n, dtype=np.float32) / sr
    tone = 0.25 * np.sin(2.0 * np.pi * 220.0 * t)
    raw = np.stack([tone, tone], axis=0).astype(np.float32)

    # (a) Lead dropped to 10%, harmony holds 90% -> rescue restores lead > 90% and attenuates harmony < 15%.
    lead_dropped = raw * 0.10
    harm_stolen = raw * 0.90
    r_lead, r_harm, frac_dropped = rescue_karaoke_lead_drops(raw, lead_dropped, harm_stolen, sr)
    assert frac_dropped > 0.90
    raw_rms = float(np.sqrt(np.mean(raw * raw)))
    assert float(np.sqrt(np.mean(r_lead * r_lead))) > 0.90 * raw_rms
    assert float(np.sqrt(np.mean(r_harm * r_harm))) < 0.15 * raw_rms

    # (b) Intact lead (80%) + harmony (50%) -> rescue stays near zero (< 5%).
    lead_ok = raw * 0.80
    harm_ok = raw * 0.50
    _, _, frac_ok = rescue_karaoke_lead_drops(raw, lead_ok, harm_ok, sr)
    assert frac_ok < 0.05


def test_adaptive_octave_mask_dual_register_and_harmonic_fold() -> None:
    from veora_infer.pipelines.voice_convert import compute_adaptive_octave_mask

    sr = 48000
    hop = 480
    nf0 = 1200  # 12.0 s @ 100 Hz
    f0 = np.zeros(nf0, dtype=np.float32)
    f0[:550] = 520.0      # 0.0 - 5.5 s high register (0 st)
    f0[550:600] = 0.0     # 5.5 - 6.0 s silent/unvoiced gap
    f0[600:] = 180.0      # 6.0 - 12.0 s low register (+12 st)
    f0[900:920] = 402.0   # 9.0 - 9.2 s 2nd-harmonic spike (should fold 804 -> 402 Hz)

    vocal = np.zeros((2, nf0 * hop), dtype=np.float32)
    t = np.arange(nf0 * hop, dtype=np.float32) / sr
    active = np.repeat((f0 > 0.0).astype(np.float32), hop)
    wave = 0.25 * active * np.sin(2.0 * np.pi * 220.0 * t)
    vocal[0] = wave
    vocal[1] = wave

    mask, f0_12 = compute_adaptive_octave_mask(vocal, sr, f0, hop)
    assert mask.shape == f0.shape
    assert f0_12.shape == f0.shape
    assert float(np.mean(mask[:500])) < 0.05
    assert float(np.mean(mask[650:])) > 0.95

    # Verify transition crosses 0.5 inside the silent gap [5.45 s, 6.05 s].
    crossings = np.where(np.diff((mask >= 0.5).astype(np.int32)) != 0)[0]
    assert crossings.size == 1
    assert 545 <= int(crossings[0]) <= 605

    # Low 180 Hz -> 360 Hz, harmonic spike 402 Hz -> 402 Hz (folded back down from 804 Hz).
    assert np.allclose(f0_12[650:880], 360.0, atol=1.0)
    assert np.allclose(f0_12[900:920], 402.0, atol=1.0)
    assert np.all(f0_12[550:600] == 0.0)


def test_warm_tile_engine_and_voice_star_analysis() -> None:
    from veora_infer.tile_engine import CEPSTRAL_BINS, WarmTileEngine, analyze_voice_star

    gov = VramGovernor()
    sr = 48000
    n = int(sr * 1.6)
    t = np.arange(n, dtype=np.float32) / sr
    vocal = (0.35 * np.sin(2.0 * np.pi * 293.66 * t) + 0.14 * np.sin(2.0 * np.pi * 587.33 * t)).astype(np.float32)
    stereo = np.stack([vocal, vocal], axis=0)

    star_info = analyze_voice_star(stereo, sr)
    assert 0.0 <= star_info["brightness_x"] <= 1.0
    assert 0.0 <= star_info["register_y"] <= 1.0
    assert len(star_info["cepstral_env"]) == CEPSTRAL_BINS
    assert star_info["median_midi"] is not None

    f0 = np.full(n // 480, 293.66, dtype=np.float32)
    tgt_f0 = f0 * (2.0 ** (4.0 / 12.0))
    engine = WarmTileEngine(gov)
    tile, backend, warnings = engine.synthesize_phrase_tile(
        vocal=stereo,
        sample_rate=sr,
        source_f0=f0,
        target_f0=tgt_f0,
        hop_samples=480,
        stars=[
            {
                "id": "star-a",
                "kind": "archetype",
                "weight": 0.65,
                "formant_shift": 1.12,
                "cepstral_env": star_info["cepstral_env"],
            },
            {
                "id": "star-b",
                "kind": "archetype",
                "weight": 0.35,
                "formant_shift": 0.88,
                "cepstral_env": [v * -0.5 for v in star_info["cepstral_env"]],
            },
        ],
        expression={"tension": 0.45, "breath": 0.3, "body": -0.2},
        force_dsp=True,
        keep_warm=True,
    )
    assert tile.shape == stereo.shape
    assert np.all(np.isfinite(tile))
    assert float(np.std(tile)) > 0.03
    assert "constellation" in backend
    assert isinstance(warnings, list)
    engine.evict_all()
