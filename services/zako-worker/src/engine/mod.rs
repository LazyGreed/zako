use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use tokio::process::{Child, Command};
use tokio::sync::{mpsc, Mutex};
use zako_ipc::{
    AddRequest, DoneStats, ReadyInfo, ZkipClient, ZkipFrame, ZkipMessage, FLAG_HAS_VIS_SHM,
};

use crate::domain::{ModelPoolEntry, WorkerError, WorkerResult};

/// Streaming events emitted by an engine slot during generation.
#[derive(Debug, Clone)]
pub enum EngineEvent {
    Tokens { tokens: Vec<u32>, in_think: bool },
    Done(DoneStats),
    Error { code: u16, message: String },
}

/// Abstract engine client so tests can inject mock/UDS engines without spawning a GPU process.
#[derive(Clone)]
pub struct EngineHandle {
    inner: Arc<EngineInner>,
}

struct EngineInner {
    uds_path: PathBuf,
    ready_info: ReadyInfo,
    client: Mutex<ZkipClient>,
    next_req_id: AtomicU64,
    alive: AtomicBool,
    child: Mutex<Option<Child>>,
    restart_count: AtomicU64,
}

impl EngineHandle {
    /// Connect to an already-running `ZKIP` v1 UDS engine server and wait for `Ready`.
    pub async fn connect_uds(
        uds_path: impl Into<PathBuf>,
        child: Option<Child>,
        ready_timeout: Duration,
    ) -> WorkerResult<Self> {
        let uds_path = uds_path.into();
        let deadline = tokio::time::Instant::now() + ready_timeout;
        let mut client = loop {
            match ZkipClient::connect(&uds_path).await {
                Ok(c) => break c,
                Err(e) => {
                    if tokio::time::Instant::now() >= deadline {
                        return Err(WorkerError::Ipc(e));
                    }
                    tokio::time::sleep(Duration::from_millis(25)).await;
                }
            }
        };

        let ready_frame = tokio::time::timeout(
            deadline.saturating_duration_since(tokio::time::Instant::now()),
            client.read_frame(),
        )
        .await
        .map_err(|_| WorkerError::Internal("timed out waiting for ZKIP Ready".to_string()))??;

        let ready_info = match ready_frame.message {
            ZkipMessage::Ready(info) => info,
            ZkipMessage::Err { code, message } => {
                return Err(WorkerError::Engine { code, message });
            }
            other => {
                return Err(WorkerError::Internal(format!(
                    "expected ZKIP Ready frame, got {:?}",
                    other.opcode()
                )));
            }
        };

        Ok(Self {
            inner: Arc::new(EngineInner {
                uds_path,
                ready_info,
                client: Mutex::new(client),
                next_req_id: AtomicU64::new(1),
                alive: AtomicBool::new(true),
                child: Mutex::new(child),
                restart_count: AtomicU64::new(0),
            }),
        })
    }

    /// Spawn a real engine subprocess with `--ipc-uds <path>` and connect via `ZKIP` v1.
    pub async fn spawn_subprocess(
        entry: &ModelPoolEntry,
        uds_path: impl Into<PathBuf>,
        ready_timeout: Duration,
    ) -> WorkerResult<Self> {
        let engine_bin = entry.resolve_engine_binary().ok_or_else(|| {
            WorkerError::BadRequest(format!(
                "model '{}' has no resolvable engine binary path",
                entry.model_id
            ))
        })?;
        let uds_path = uds_path.into();
        let _ = std::fs::remove_file(&uds_path);
        let child = spawn_engine_child(&engine_bin, entry, &uds_path)?;
        Self::connect_uds(uds_path, Some(child), ready_timeout).await
    }

    pub fn uds_path(&self) -> &Path {
        &self.inner.uds_path
    }

    pub fn ready_info(&self) -> ReadyInfo {
        self.inner.ready_info
    }

    pub fn is_alive(&self) -> bool {
        self.inner.alive.load(Ordering::Acquire)
    }

    pub fn restart_count(&self) -> u64 {
        self.inner.restart_count.load(Ordering::Acquire)
    }

    /// Send `Ping` and verify matching `Pong`.
    pub async fn ping(&self, payload: Vec<u8>) -> WorkerResult<Vec<u8>> {
        let req_id = self.inner.next_req_id.fetch_add(1, Ordering::Relaxed);
        let mut client = self.inner.client.lock().await;
        client.send_ping(req_id, payload).await?;
        let frame = client.read_frame().await?;
        match frame.message {
            ZkipMessage::Pong(data) => Ok(data),
            ZkipMessage::Err { code, message } => Err(WorkerError::Engine { code, message }),
            other => Err(WorkerError::Internal(format!(
                "expected Pong, got {:?}",
                other.opcode()
            ))),
        }
    }

    /// Submit a `ZKIP` `Add` request and stream `Tok` / `Done` / `Err` events.
    pub async fn generate_stream(
        &self,
        req: AddRequest,
    ) -> WorkerResult<(u64, mpsc::Receiver<EngineEvent>)> {
        self.generate_stream_with_flags(req, 0).await
    }

    /// Submit a `ZKIP` `Add` request with explicit header flags (e.g. `FLAG_IN_THINK`)
    /// and stream `Tok` / `Done` / `Err` events.
    ///
    /// Immediately propagates downstream receiver drop (`tx.closed()`) to a `ZKIP` `Cancel`
    /// frame even while waiting for prefill or the next token, then drains the engine's
    /// terminal `Done`/`Err` frame so the UDS stream remains synchronized for subsequent requests.
    pub async fn generate_stream_with_flags(
        &self,
        req: AddRequest,
        extra_flags: u32,
    ) -> WorkerResult<(u64, mpsc::Receiver<EngineEvent>)> {
        if !self.is_alive() {
            return Err(WorkerError::Internal(
                "engine process is not alive".to_string(),
            ));
        }
        let req_id = self.inner.next_req_id.fetch_add(1, Ordering::Relaxed);
        let mut flags = extra_flags;
        if !req.vis_shm.is_empty() {
            flags |= FLAG_HAS_VIS_SHM;
        }

        let (tx, rx) = mpsc::channel(64);
        let inner = Arc::clone(&self.inner);

        tokio::spawn(async move {
            let mut client = inner.client.lock().await;
            if tx.is_closed() {
                return;
            }
            if let Err(e) = client.send_add(req_id, flags, req).await {
                inner.alive.store(false, Ordering::Release);
                let _ = tx
                    .send(EngineEvent::Error {
                        code: 500,
                        message: e.to_string(),
                    })
                    .await;
                return;
            }

            loop {
                tokio::select! {
                    biased;
                    _ = tx.closed() => {
                        if client.send_cancel(req_id).await.is_err() {
                            inner.alive.store(false, Ordering::Release);
                            break;
                        }
                        // Drain remaining frames until engine acknowledges terminal Done/Err.
                        let drain_res = tokio::time::timeout(Duration::from_secs(5), async {
                            loop {
                                match client.read_frame().await {
                                    Ok(f) => match f.message {
                                        ZkipMessage::Done(_) | ZkipMessage::Err { .. } => return Ok(()),
                                        _ => continue,
                                    },
                                    Err(e) => return Err(e),
                                }
                            }
                        }).await;
                        if !matches!(drain_res, Ok(Ok(()))) {
                            inner.alive.store(false, Ordering::Release);
                        }
                        break;
                    }
                    frame_res = client.read_frame() => {
                        match frame_res {
                            Ok(frame) => {
                                let in_think = (frame.flags & zako_ipc::FLAG_IN_THINK) != 0;
                                match frame.message {
                                    ZkipMessage::Tok(tokens) => {
                                        if tx
                                            .send(EngineEvent::Tokens { tokens, in_think })
                                            .await
                                            .is_err()
                                        {
                                            if client.send_cancel(req_id).await.is_err() {
                                                inner.alive.store(false, Ordering::Release);
                                                break;
                                            }
                                            let drain_res = tokio::time::timeout(Duration::from_secs(5), async {
                                                loop {
                                                    match client.read_frame().await {
                                                        Ok(f) => match f.message {
                                                            ZkipMessage::Done(_) | ZkipMessage::Err { .. } => return Ok(()),
                                                            _ => continue,
                                                        },
                                                        Err(e) => return Err(e),
                                                    }
                                                }
                                            }).await;
                                            if !matches!(drain_res, Ok(Ok(()))) {
                                                inner.alive.store(false, Ordering::Release);
                                            }
                                            break;
                                        }
                                    }
                                    ZkipMessage::Done(stats) => {
                                        let _ = tx.send(EngineEvent::Done(stats)).await;
                                        break;
                                    }
                                    ZkipMessage::Err { code, message } => {
                                        let _ = tx.send(EngineEvent::Error { code, message }).await;
                                        break;
                                    }
                                    ZkipMessage::KvDelta(_) | ZkipMessage::Pong(_) => continue,
                                    _ => continue,
                                }
                            }
                            Err(e) => {
                                inner.alive.store(false, Ordering::Release);
                                let _ = tx
                                    .send(EngineEvent::Error {
                                        code: 500,
                                        message: e.to_string(),
                                    })
                                    .await;
                                break;
                            }
                        }
                    }
                }
            }
        });

        Ok((req_id, rx))
    }

    pub async fn park(&self) -> WorkerResult<()> {
        let req_id = self.inner.next_req_id.fetch_add(1, Ordering::Relaxed);
        let mut client = self.inner.client.lock().await;
        client.send_park(req_id).await?;
        let frame = client.read_frame().await?;
        match frame.message {
            ZkipMessage::Parked => Ok(()),
            ZkipMessage::Err { code, message } => Err(WorkerError::Engine { code, message }),
            other => Err(WorkerError::Internal(format!(
                "expected Parked, got {:?}",
                other.opcode()
            ))),
        }
    }

    pub async fn resume(&self) -> WorkerResult<()> {
        let req_id = self.inner.next_req_id.fetch_add(1, Ordering::Relaxed);
        let mut client = self.inner.client.lock().await;
        client.send_resume(req_id).await?;
        let frame = client.read_frame().await?;
        match frame.message {
            ZkipMessage::Resumed => Ok(()),
            ZkipMessage::Err { code, message } => Err(WorkerError::Engine { code, message }),
            other => Err(WorkerError::Internal(format!(
                "expected Resumed, got {:?}",
                other.opcode()
            ))),
        }
    }

    /// Graceful `Quit` followed by child exit wait and kill fallback.
    pub async fn shutdown(&self) {
        self.inner.alive.store(false, Ordering::Release);
        {
            let mut client = self.inner.client.lock().await;
            let req_id = self.inner.next_req_id.fetch_add(1, Ordering::Relaxed);
            let _ = tokio::time::timeout(Duration::from_secs(2), client.send_quit(req_id)).await;
        }
        let mut child_guard = self.inner.child.lock().await;
        if let Some(mut child) = child_guard.take() {
            match tokio::time::timeout(Duration::from_secs(5), child.wait()).await {
                Ok(_) => {}
                Err(_) => {
                    let _ = child.start_kill();
                    let _ = child.wait().await;
                }
            }
        }
        let _ = std::fs::remove_file(&self.inner.uds_path);
    }

    /// Mark engine crashed (used by supervisor/tests).
    pub fn mark_dead(&self) {
        self.inner.alive.store(false, Ordering::Release);
    }

    /// Send a raw frame directly (helper for advanced control/tests).
    pub async fn write_raw_frame(&self, frame: &ZkipFrame) -> WorkerResult<()> {
        let mut client = self.inner.client.lock().await;
        client.write_frame(frame).await?;
        Ok(())
    }
}

/// Build CLI arguments for spawning an engine subprocess, resolving logical model names
/// against `models_dir` and using `--model-dir` / `--spec-mode` for `zako-lamq14`.
pub fn build_engine_args_in(
    engine_bin: &Path,
    entry: &ModelPoolEntry,
    uds_path: &Path,
    models_dir: &Path,
) -> Vec<String> {
    let is_lamq14 = entry.is_lamq14()
        || engine_bin
            .file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|s| s.to_ascii_lowercase().contains("lamq14"));

    let mut args = vec![
        "--ipc-uds".to_string(),
        uds_path.to_string_lossy().into_owned(),
    ];

    if let Some(model_path) = entry.resolve_model_path_in(models_dir) {
        if is_lamq14 {
            args.push("--model-dir".to_string());
        } else {
            args.push("--model".to_string());
        }
        args.push(model_path.to_string_lossy().into_owned());
    }

    if let Some(assistant_path) = &entry.assistant {
        args.push("--assistant".to_string());
        args.push(assistant_path.to_string_lossy().into_owned());
    }
    if let Some(dflash_path) = &entry.dflash {
        args.push("--dflash".to_string());
        args.push(dflash_path.to_string_lossy().into_owned());
    }
    if let Some(vision_path) = &entry.vision {
        args.push("--vision".to_string());
        args.push(vision_path.to_string_lossy().into_owned());
    }

    args.push("--max-seq".to_string());
    args.push(entry.max_seq.to_string());

    if !is_lamq14 || entry.max_slots > 1 {
        args.push("--max-slots".to_string());
        args.push(entry.max_slots.to_string());
    }

    args.push("--kv".to_string());
    args.push(entry.kv.as_str().to_string());

    if let Some(mode) = &entry.mode {
        if is_lamq14 {
            args.push("--spec-mode".to_string());
        } else {
            args.push("--mode".to_string());
        }
        args.push(mode.clone());
    }

    if is_lamq14 {
        if let Some(vram_mib) = entry.vram_target_mib {
            if vram_mib > 0.0 {
                args.push("--vram-target-mib".to_string());
                args.push((vram_mib.round() as u64).to_string());
            }
        }
    }

    for extra in &entry.extra_args {
        args.push(extra.clone());
    }

    args
}

/// Build CLI arguments using the default `models/` directory relative to the current working dir.
pub fn build_engine_args(
    engine_bin: &Path,
    entry: &ModelPoolEntry,
    uds_path: &Path,
) -> Vec<String> {
    let models_dir = PathBuf::from("models");
    build_engine_args_in(engine_bin, entry, uds_path, &models_dir)
}

fn build_cuda_ld_library_path() -> String {
    let mut dirs: Vec<String> = std::env::var("LD_LIBRARY_PATH")
        .unwrap_or_default()
        .split(':')
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .collect();
    let mut push_if_dir = |p: &Path| {
        if p.is_dir() {
            if let Some(s) = p.to_str() {
                if !dirs.iter().any(|existing| existing == s) {
                    dirs.push(s.to_string());
                }
            }
        }
    };
    for fixed in [
        "/usr/local/cuda/lib64",
        "/usr/local/cuda/targets/x86_64-linux/lib",
        "/usr/local/cuda/targets/sbsa-linux/lib",
    ] {
        push_if_dir(Path::new(fixed));
    }
    if let Ok(rd) = std::fs::read_dir("/usr/local") {
        let mut cuda_dirs: Vec<PathBuf> = rd
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("cuda-"))
            })
            .collect();
        cuda_dirs.sort();
        cuda_dirs.reverse();
        for base in cuda_dirs {
            push_if_dir(&base.join("lib64"));
            push_if_dir(&base.join("targets/x86_64-linux/lib"));
            push_if_dir(&base.join("targets/sbsa-linux/lib"));
        }
    }
    dirs.join(":")
}

fn spawn_engine_child(
    engine_bin: &Path,
    entry: &ModelPoolEntry,
    uds_path: &Path,
) -> WorkerResult<Child> {
    let mut cmd = Command::new(engine_bin);
    for arg in build_engine_args(engine_bin, entry, uds_path) {
        cmd.arg(arg);
    }
    let ld_path = build_cuda_ld_library_path();
    if !ld_path.is_empty() {
        cmd.env("LD_LIBRARY_PATH", ld_path);
    }
    cmd.kill_on_drop(true);
    let child = cmd.spawn().map_err(|e| {
        WorkerError::Internal(format!(
            "failed to spawn engine {}: {e}",
            engine_bin.display()
        ))
    })?;
    Ok(child)
}

/// Supervisor helper that checks liveness and restarts a crashed subprocess with bounded retries.
pub async fn ensure_engine_alive(
    entry: &ModelPoolEntry,
    existing: Option<&EngineHandle>,
    max_restarts: u64,
    ready_timeout: Duration,
) -> WorkerResult<EngineHandle> {
    if let Some(handle) = existing {
        if handle.is_alive() {
            return Ok(handle.clone());
        }
        let prev = handle.restart_count();
        if prev >= max_restarts {
            return Err(WorkerError::Internal(format!(
                "engine '{}' exceeded max restarts ({max_restarts})",
                entry.model_id
            )));
        }
        handle.shutdown().await;
        let uds_path = format!(
            "/dev/shm/zako_ipc_{}_{}_{}.sock",
            std::process::id(),
            entry.model_id.replace('/', "_"),
            prev + 1
        );
        let new_handle = EngineHandle::spawn_subprocess(entry, uds_path, ready_timeout).await?;
        new_handle
            .inner
            .restart_count
            .store(prev + 1, Ordering::Release);
        return Ok(new_handle);
    }

    let uds_path = format!(
        "/dev/shm/zako_ipc_{}_{}_0.sock",
        std::process::id(),
        entry.model_id.replace('/', "_")
    );
    EngineHandle::spawn_subprocess(entry, uds_path, ready_timeout).await
}
