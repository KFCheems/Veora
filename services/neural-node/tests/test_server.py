import json
import os
import shutil
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import server  # noqa: E402


def http_json(url: str, method: str = "GET", payload=None, token: str | None = None):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        try:
            return err.code, json.loads(err.read().decode("utf-8"))
        finally:
            err.close()


class NeuralNodeContractTests(unittest.TestCase):
    def setUp(self) -> None:
        os.environ["VEORA_NODE_QUIET"] = "1"
        self.tmp = Path(tempfile.mkdtemp(prefix="veora_node_test_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _start_server(self, cfg: server.RunnerConfig):
        srv = server.create_server("127.0.0.1", 0, cfg)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        self.addCleanup(srv.shutdown)
        self.addCleanup(srv.server_close)
        return f"http://127.0.0.1:{port}"

    def test_unconfigured_node_honestly_fails_closed_503_and_enforces_bearer_auth(self) -> None:
        cfg = server.RunnerConfig(api_token="secret-42", models_dir=self.tmp / "models")
        base = self._start_server(cfg)

        # Missing / wrong token -> 401
        code, _ = http_json(f"{base}/health")
        self.assertEqual(code, 401)
        code, _ = http_json(f"{base}/health", token="wrong")
        self.assertEqual(code, 401)

        # Valid token -> 200 with honest capabilities
        code, health = http_json(f"{base}/health", token="secret-42")
        self.assertEqual(code, 200)
        self.assertEqual(health["status"], "ok")
        self.assertFalse(health["capabilities"]["rvc_v2_train"])

        # Unconfigured train -> 503 (never fakes training)
        code, err = http_json(
            f"{base}/v1/train",
            method="POST",
            payload={"voice_name": "Test", "dataset_dir": str(self.tmp)},
            token="secret-42",
        )
        self.assertEqual(code, 503)
        self.assertIn("not configured", err["error"])

    def test_full_studio_separate_convert_and_async_train_lifecycle(self) -> None:
        # Create lightweight local Python stub runners exercising real subprocess argv expansion
        sep_script = self.tmp / "sep_runner.py"
        sep_script.write_text(
            "import sys, pathlib; "
            "pathlib.Path(sys.argv[1]).write_bytes(b'RIFF_VOCAL'); "
            "pathlib.Path(sys.argv[2]).write_bytes(b'RIFF_BACK')",
            encoding="utf-8",
        )
        vc_script = self.tmp / "vc_runner.py"
        vc_script.write_text(
            "import sys, pathlib; pathlib.Path(sys.argv[1]).write_bytes(b'RIFF_VC_' + sys.argv[2].encode())",
            encoding="utf-8",
        )
        train_script = self.tmp / "train_runner.py"
        train_script.write_text(
            "import sys, pathlib\n"
            "print('STATE preprocessing preparing 48k slices', flush=True)\n"
            "print('EPOCH 50/200 LOSS_G=14.2 LOSS_D=2.1 MEL_LOSS=19.8', flush=True)\n"
            "print('EPOCH 100/200 LOSS_G=9.5 LOSS_D=1.8 MEL_LOSS=13.4', flush=True)\n"
            "pth, idx = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])\n"
            "pth.write_bytes(b'MOCK_PTH')\n"
            "idx.write_bytes(b'MOCK_IDX')\n"
            "print(f'ARTIFACT model={pth} index={idx}', flush=True)\n",
            encoding="utf-8",
        )

        py = sys.executable
        cfg = server.RunnerConfig(
            api_token="studio-key",
            sep_cmd=f"{py} {sep_script} {{vocal_out}} {{backing_out}}",
            rvc_cmd=f"{py} {vc_script} {{output}} {{transpose}}",
            seedvc_cmd=f"{py} {vc_script} {{output}} {{transpose}}",
            train_cmd=f"{py} {train_script} {{model_out}} {{index_out}}",
            models_dir=self.tmp / "models",
        )
        base = self._start_server(cfg)

        # 1. Health reports all studio capabilities true
        code, health = http_json(f"{base}/health", token="studio-key")
        self.assertEqual(code, 200)
        for key in ("bs_roformer", "rmvpe", "rvc_v2_48k", "seed_vc", "rvc_v2_train"):
            self.assertTrue(health["capabilities"][key], f"expected {key}=true")

        # 2. Separate
        song = self.tmp / "song.wav"
        song.write_bytes(b"RIFF_SRC")
        sep_dir = self.tmp / "stems"
        code, sep = http_json(
            f"{base}/v1/separate",
            method="POST",
            payload={"input_wav_path": str(song), "output_dir": str(sep_dir), "model": "bs-roformer"},
            token="studio-key",
        )
        self.assertEqual(code, 200)
        self.assertTrue(Path(sep["vocal_path"]).is_file())
        self.assertTrue(Path(sep["backing_path"]).is_file())

        # 3. Convert (RVC v2 & Seed-VC)
        out_rvc = self.tmp / "out_rvc.wav"
        code, conv = http_json(
            f"{base}/v1/convert",
            method="POST",
            payload={
                "vocal_wav_path": sep["vocal_path"],
                "output_wav_path": str(out_rvc),
                "engine": "rvc_v2",
                "model_path": "/models/kokoro.pth",
                "f0_method": "rmvpe",
                "transpose": 2,
            },
            token="studio-key",
        )
        self.assertEqual(code, 200)
        self.assertEqual(out_rvc.read_bytes(), b"RIFF_VC_2")

        # 4. Async /v1/train submit + poll to completed
        ds_dir = self.tmp / "dataset"
        ds_dir.mkdir()
        code, job = http_json(
            f"{base}/v1/train",
            method="POST",
            payload={"voice_name": "Kokoro48k", "dataset_dir": str(ds_dir), "total_epochs": 200},
            token="studio-key",
        )
        self.assertEqual(code, 200)
        job_id = job["job_id"]

        final_job = job
        for _ in range(50):
            code, final_job = http_json(f"{base}/v1/train/{job_id}", token="studio-key")
            self.assertEqual(code, 200)
            if final_job["state"] in ("completed", "failed"):
                break
            time.sleep(0.05)
        self.assertEqual(final_job["state"], "completed")
        self.assertTrue(Path(final_job["model_path"]).is_file())
        self.assertTrue(Path(final_job["index_path"]).is_file())
        self.assertAlmostEqual(final_job["mel_loss"], 13.4, places=2)
        self.assertEqual(len(final_job["loss_history"]), 2)
        self.assertEqual(final_job["loss_history"][0]["epoch"], 50)
        self.assertEqual(final_job["loss_history"][1]["epoch"], 100)

    def test_cancel_running_train_job_terminates_process_cleanly(self) -> None:
        slow_train = self.tmp / "slow_train.py"
        slow_train.write_text(
            "import time\n"
            "print('EPOCH 10/200 LOSS_G=18.5 LOSS_D=2.4 MEL_LOSS=24.0', flush=True)\n"
            "time.sleep(30)\n",
            encoding="utf-8",
        )
        cfg = server.RunnerConfig(
            api_token="cancel-key",
            train_cmd=f"{sys.executable} {slow_train}",
            models_dir=self.tmp / "models",
        )
        base = self._start_server(cfg)

        ds_dir = self.tmp / "ds_cancel"
        ds_dir.mkdir()
        code, job = http_json(
            f"{base}/v1/train",
            method="POST",
            payload={"voice_name": "CancelTest", "dataset_dir": str(ds_dir), "total_epochs": 200},
            token="cancel-key",
        )
        self.assertEqual(code, 200)
        job_id = job["job_id"]

        # Wait for runner to emit epoch telemetry
        polled = job
        for _ in range(40):
            code, polled = http_json(f"{base}/v1/train/{job_id}", token="cancel-key")
            self.assertEqual(code, 200)
            if polled["state"] == "training":
                break
            time.sleep(0.05)
        self.assertEqual(polled["state"], "training")
        self.assertEqual(len(polled["loss_history"]), 1)

        # Cancel running job
        code, cancelled = http_json(
            f"{base}/v1/train/{job_id}/cancel",
            method="POST",
            payload={},
            token="cancel-key",
        )
        self.assertEqual(code, 200)
        self.assertEqual(cancelled["state"], "cancelled")
        self.assertIsNone(cancelled["eta_secs"])

        # Subsequent poll must remain cancelled (never flip to failed)
        time.sleep(0.1)
        code, after = http_json(f"{base}/v1/train/{job_id}", token="cancel-key")
        self.assertEqual(code, 200)
        self.assertEqual(after["state"], "cancelled")

        # Unknown & invalid job_id guards
        code, _ = http_json(f"{base}/v1/train/train_unknown123/cancel", method="POST", payload={}, token="cancel-key")
        self.assertEqual(code, 404)
        code, _ = http_json(f"{base}/v1/train/..bad/cancel", method="POST", payload={}, token="cancel-key")
        self.assertEqual(code, 400)

    def test_non_finite_loss_lines_never_poison_json_telemetry(self) -> None:
        nan_train = self.tmp / "nan_train.py"
        nan_train.write_text(
            "import sys, pathlib\n"
            "print('EPOCH 10/100 LOSS_G=12.5 LOSS_D=1.9 MEL_LOSS=16.0', flush=True)\n"
            "print('EPOCH 20/100 LOSS_G=1e400 LOSS_D=-1e400 MEL_LOSS=1e500', flush=True)\n"
            "pathlib.Path(sys.argv[1]).write_bytes(b'OK_PTH')\n",
            encoding="utf-8",
        )
        cfg = server.RunnerConfig(
            api_token="nan-key",
            train_cmd=f"{sys.executable} {nan_train} {{model_out}}",
            models_dir=self.tmp / "models",
        )
        base = self._start_server(cfg)
        ds_dir = self.tmp / "ds_nan"
        ds_dir.mkdir()
        code, job = http_json(
            f"{base}/v1/train",
            method="POST",
            payload={"voice_name": "NanGuard", "dataset_dir": str(ds_dir), "total_epochs": 100},
            token="nan-key",
        )
        self.assertEqual(code, 200)
        job_id = job["job_id"]
        final_job = job
        for _ in range(40):
            code, final_job = http_json(f"{base}/v1/train/{job_id}", token="nan-key")
            self.assertEqual(code, 200)
            if final_job["state"] in ("completed", "failed"):
                break
            time.sleep(0.05)
        self.assertEqual(final_job["state"], "completed")
        self.assertAlmostEqual(final_job["loss_g"], 12.5, places=2)
        self.assertAlmostEqual(final_job["loss_d"], 1.9, places=2)
        self.assertAlmostEqual(final_job["mel_loss"], 16.0, places=2)


if __name__ == "__main__":
    unittest.main()
