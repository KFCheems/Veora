use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use serde::de::DeserializeOwned;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixStream;
use tokio::process::{Child, Command};
use tokio::sync::{broadcast, oneshot, Mutex};
use uuid::Uuid;

use crate::protocol::{
    DeReverbResultIpc, HardwareInfo, JsonRpcFrame, JsonRpcRequest, ModelInspection,
    PitchExtractResultIpc, ProgressEvent, ResolvedCharacter, SeparateResult, VoiceConvertRequest,
    VoiceConvertResultIpc,
};
use crate::IpcError;

type PendingMap = Arc<Mutex<HashMap<u64, oneshot::Sender<Result<serde_json::Value, IpcError>>>>>;

struct InnerConn {
    writer: Arc<Mutex<tokio::io::WriteHalf<UnixStream>>>,
    child: Mutex<Option<Child>>,
    socket_path: PathBuf,
    reader_task: Mutex<Option<tokio::task::JoinHandle<()>>>,
}

/// Supervises the isolated Python `veora-infer` daemon and multiplexes length-prefixed
/// JSON-RPC 2.0 requests and live progress notifications over a Unix Domain Socket.
pub struct InferenceClient {
    worker_dir: PathBuf,
    conn: Mutex<Option<Arc<InnerConn>>>,
    pending: PendingMap,
    next_id: AtomicU64,
    progress_tx: broadcast::Sender<ProgressEvent>,
}

impl InferenceClient {
    pub fn new(worker_dir: impl Into<PathBuf>) -> Self {
        let (progress_tx, _) = broadcast::channel(256);
        Self {
            worker_dir: worker_dir.into(),
            conn: Mutex::new(None),
            pending: Arc::new(Mutex::new(HashMap::new())),
            next_id: AtomicU64::new(1),
            progress_tx,
        }
    }

    pub fn subscribe_progress(&self) -> broadcast::Receiver<ProgressEvent> {
        self.progress_tx.subscribe()
    }

    fn resolve_python(&self) -> (String, Vec<String>) {
        let venv_python = self.worker_dir.join(".venv/bin/python");
        if venv_python.is_file() {
            return (
                venv_python.to_string_lossy().into_owned(),
                vec!["-m".into(), "veora_infer.server".into()],
            );
        }
        (
            "uv".into(),
            vec![
                "run".into(),
                "--project".into(),
                self.worker_dir.to_string_lossy().into_owned(),
                "python".into(),
                "-m".into(),
                "veora_infer.server".into(),
            ],
        )
    }

    /// Ensure the worker daemon is spawned and connected (auto-restarts if crashed).
    pub async fn ensure_started(&self) -> Result<(), IpcError> {
        let mut guard = self.conn.lock().await;
        if let Some(existing) = guard.as_ref() {
            let mut child_guard = existing.child.lock().await;
            let alive = if let Some(ch) = child_guard.as_mut() {
                matches!(ch.try_wait(), Ok(None))
            } else {
                false
            };
            if alive {
                return Ok(());
            }
            tracing::warn!("veora-infer worker exited; restarting isolated daemon");
        }

        let socket_path = std::env::temp_dir().join(format!("veora_infer_{}.sock", Uuid::new_v4().simple()));
        let (program, mut args) = self.resolve_python();
        args.push("--socket".into());
        args.push(socket_path.to_string_lossy().into_owned());

        let mut child = Command::new(&program)
            .args(&args)
            .current_dir(&self.worker_dir)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .map_err(|e| IpcError::Transport(format!("failed to spawn {program}: {e}")))?;

        // Drain child stdout/stderr asynchronously so verbose ML libraries (e.g. tqdm,
        // audio-separator, PyTorch) never block on a full 64 KB OS pipe buffer.
        if let Some(stdout) = child.stdout.take() {
            tokio::spawn(async move {
                let mut lines = BufReader::new(stdout).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    tracing::debug!(target: "veora_infer::stdout", "{line}");
                }
            });
        }
        if let Some(stderr) = child.stderr.take() {
            tokio::spawn(async move {
                let mut lines = BufReader::new(stderr).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    tracing::debug!(target: "veora_infer::stderr", "{line}");
                }
            });
        }

        // Wait up to 10s for UDS socket to bind.
        let mut stream = None;
        for _ in 0..200 {
            if socket_path.exists() {
                if let Ok(s) = UnixStream::connect(&socket_path).await {
                    stream = Some(s);
                    break;
                }
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        let stream = stream.ok_or_else(|| {
            IpcError::Transport(format!(
                "timed out waiting for veora-infer socket {}",
                socket_path.display()
            ))
        })?;

        let (mut reader, writer) = tokio::io::split(stream);
        let pending = Arc::clone(&self.pending);
        let progress_tx = self.progress_tx.clone();

        let reader_task = tokio::spawn(async move {
            let mut len_buf = [0u8; 4];
            loop {
                if reader.read_exact(&mut len_buf).await.is_err() {
                    break;
                }
                let frame_len = u32::from_be_bytes(len_buf) as usize;
                if frame_len == 0 || frame_len > 64 * 1024 * 1024 {
                    tracing::error!("invalid IPC frame length: {frame_len}");
                    break;
                }
                let mut payload = vec![0u8; frame_len];
                if reader.read_exact(&mut payload).await.is_err() {
                    break;
                }
                let Ok(frame) = serde_json::from_slice::<JsonRpcFrame>(&payload) else {
                    continue;
                };
                if let (Some(method), Some(params)) = (frame.method.as_deref(), frame.params) {
                    if method == "progress" {
                        if let Ok(evt) = serde_json::from_value::<ProgressEvent>(params) {
                            let _ = progress_tx.send(evt);
                        }
                    }
                    continue;
                }
                if let Some(id) = frame.id {
                    let mut map = pending.lock().await;
                    if let Some(tx) = map.remove(&id) {
                        if let Some(err) = frame.error {
                            let _ = tx.send(Err(IpcError::Remote {
                                code: err.code,
                                message: err.message,
                            }));
                        } else {
                            let _ = tx.send(Ok(frame.result.unwrap_or(serde_json::Value::Null)));
                        }
                    }
                }
            }
            // Fail any remaining inflight requests so callers never deadlock.
            let mut map = pending.lock().await;
            for (_, tx) in map.drain() {
                let _ = tx.send(Err(IpcError::WorkerExited("socket closed".to_string())));
            }
        });

        let inner = Arc::new(InnerConn {
            writer: Arc::new(Mutex::new(writer)),
            child: Mutex::new(Some(child)),
            socket_path,
            reader_task: Mutex::new(Some(reader_task)),
        });
        *guard = Some(inner);
        Ok(())
    }

    async fn call<T: DeserializeOwned>(
        &self,
        method: &str,
        params: serde_json::Value,
    ) -> Result<T, IpcError> {
        self.ensure_started().await?;
        let conn = self
            .conn
            .lock()
            .await
            .clone()
            .ok_or_else(|| IpcError::Transport("worker connection missing".to_string()))?;

        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = oneshot::channel();
        self.pending.lock().await.insert(id, tx);

        let req = JsonRpcRequest {
            jsonrpc: "2.0".to_string(),
            id,
            method: method.to_string(),
            params,
        };
        let bytes = serde_json::to_vec(&req)?;
        let len_prefix = (bytes.len() as u32).to_be_bytes();

        {
            let mut w = conn.writer.lock().await;
            if let Err(e) = w.write_all(&len_prefix).await {
                self.pending.lock().await.remove(&id);
                return Err(IpcError::Transport(e.to_string()));
            }
            if let Err(e) = w.write_all(&bytes).await {
                self.pending.lock().await.remove(&id);
                return Err(IpcError::Transport(e.to_string()));
            }
            let _ = w.flush().await;
        }

        let val = rx
            .await
            .map_err(|_| IpcError::WorkerExited("response channel dropped".to_string()))??;
        Ok(serde_json::from_value(val)?)
    }

    pub async fn ping(&self) -> Result<bool, IpcError> {
        let res: serde_json::Value = self.call("ping", serde_json::json!({})).await?;
        Ok(res.get("ok").and_then(|v| v.as_bool()).unwrap_or(false))
    }

    pub async fn hardware_info(&self) -> Result<HardwareInfo, IpcError> {
        self.call("get_hardware_info", serde_json::json!({})).await
    }

    pub async fn set_vram_budget(&self, max_vram_mb: u64) -> Result<HardwareInfo, IpcError> {
        self.call(
            "set_vram_budget",
            serde_json::json!({ "max_vram_mb": max_vram_mb }),
        )
        .await
    }

    pub async fn purge_vram(&self) -> Result<HardwareInfo, IpcError> {
        self.call("purge_vram", serde_json::json!({})).await
    }

    pub async fn inspect_model(&self, path: &Path) -> Result<ModelInspection, IpcError> {
        self.call(
            "inspect_model",
            serde_json::json!({ "path": path.to_string_lossy() }),
        )
        .await
    }

    pub async fn resolve_character_model(&self, query: &str) -> Result<ResolvedCharacter, IpcError> {
        self.call("resolve_character_model", serde_json::json!({ "query": query }))
            .await
    }

    pub async fn cancel_job(&self, job_id: &str) -> Result<(), IpcError> {
        let _: serde_json::Value = self
            .call("cancel_job", serde_json::json!({ "job_id": job_id }))
            .await?;
        Ok(())
    }

    pub async fn run_separate(
        &self,
        job_id: &str,
        input_shm_path: &Path,
        model_path: Option<&Path>,
        force_dsp: bool,
    ) -> Result<SeparateResult, IpcError> {
        self.call(
            "run_separate",
            serde_json::json!({
                "job_id": job_id,
                "input_shm_path": input_shm_path.to_string_lossy(),
                "model_path": model_path.map(|p| p.to_string_lossy().into_owned()),
                "force_dsp": force_dsp,
            }),
        )
        .await
    }

    pub async fn run_dereverb(
        &self,
        job_id: &str,
        input_shm_path: &Path,
        strength: f32,
        model_path: Option<&Path>,
        force_dsp: bool,
    ) -> Result<DeReverbResultIpc, IpcError> {
        self.call(
            "run_dereverb",
            serde_json::json!({
                "job_id": job_id,
                "input_shm_path": input_shm_path.to_string_lossy(),
                "strength": strength,
                "model_path": model_path.map(|p| p.to_string_lossy().into_owned()),
                "force_dsp": force_dsp,
            }),
        )
        .await
    }

    pub async fn run_extract_pitch(
        &self,
        job_id: &str,
        input_shm_path: &Path,
        method: &str,
        hop_samples: usize,
        model_path: Option<&Path>,
    ) -> Result<PitchExtractResultIpc, IpcError> {
        self.call(
            "run_extract_pitch",
            serde_json::json!({
                "job_id": job_id,
                "input_shm_path": input_shm_path.to_string_lossy(),
                "method": method,
                "hop_samples": hop_samples,
                "model_path": model_path.map(|p| p.to_string_lossy().into_owned()),
            }),
        )
        .await
    }

    pub async fn run_voice_convert(
        &self,
        req: &VoiceConvertRequest,
    ) -> Result<VoiceConvertResultIpc, IpcError> {
        self.call("run_voice_convert", serde_json::to_value(req)?)
            .await
    }

    pub async fn shutdown(&self) {
        let conn = self.conn.lock().await.take();
        if let Some(c) = conn {
            let req = JsonRpcRequest {
                jsonrpc: "2.0".into(),
                id: self.next_id.fetch_add(1, Ordering::Relaxed),
                method: "shutdown".into(),
                params: serde_json::json!({}),
            };
            if let Ok(bytes) = serde_json::to_vec(&req) {
                let len_prefix = (bytes.len() as u32).to_be_bytes();
                let mut w = c.writer.lock().await;
                let _ = w.write_all(&len_prefix).await;
                let _ = w.write_all(&bytes).await;
                let _ = w.flush().await;
            }
            if let Some(mut ch) = c.child.lock().await.take() {
                let _ = tokio::time::timeout(Duration::from_secs(2), ch.wait()).await;
                let _ = ch.kill().await;
            }
            if let Some(handle) = c.reader_task.lock().await.take() {
                handle.abort();
            }
            let _ = std::fs::remove_file(&c.socket_path);
        }
    }
}
