use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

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

/// Phases of one engine request, measured on that request's single monotonic clock.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum StreamPhase {
    /// Waiting for an idle `ZKIP` connection.
    IdleWait,
    /// Writing the `Add` frame.
    Add,
    /// Waiting for the first `Tok` frame after `Add`.
    FirstToken,
    /// Waiting for the terminal `Done` frame.
    Done,
    /// Waiting for the terminal frame after a dropped consumer sent `Cancel`.
    Drain,
}

/// One timed phase. `start`/`end` are offsets from the request's monotonic origin.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamSpan {
    pub phase: StreamPhase,
    pub start: Duration,
    pub end: Duration,
}

const MAX_STREAM_TIMINGS: usize = 64;

/// Bounded per-handle record of finished request timings, readable exactly once.
struct StreamTimings {
    records: std::sync::Mutex<VecDeque<(u64, Vec<StreamSpan>)>>,
    changed: tokio::sync::watch::Sender<u64>,
}

impl StreamTimings {
    fn new() -> Self {
        let (changed, _) = tokio::sync::watch::channel(0u64);
        Self {
            records: std::sync::Mutex::new(VecDeque::new()),
            changed,
        }
    }

    fn publish(&self, req_id: u64, spans: Vec<StreamSpan>) {
        if let Ok(mut records) = self.records.lock() {
            records.push_back((req_id, spans));
            while records.len() > MAX_STREAM_TIMINGS {
                records.pop_front();
            }
        }
        self.changed
            .send_modify(|generation| *generation = generation.wrapping_add(1));
    }

    fn take(&self, req_id: u64) -> Option<Vec<StreamSpan>> {
        let mut records = self.records.lock().ok()?;
        let index = records.iter().position(|(id, _)| *id == req_id)?;
        records.remove(index).map(|(_, spans)| spans)
    }
}

/// Closes one phase at a time against a single monotonic origin and publishes once.
struct SpanRecorder {
    origin: Instant,
    phase_start: Instant,
    spans: Vec<StreamSpan>,
    timings: Arc<StreamTimings>,
    req_id: u64,
    published: bool,
}

impl SpanRecorder {
    fn new(timings: Arc<StreamTimings>, req_id: u64) -> Self {
        let origin = Instant::now();
        Self {
            origin,
            phase_start: origin,
            spans: Vec::with_capacity(4),
            timings,
            req_id,
            published: false,
        }
    }

    fn mark(&mut self, phase: StreamPhase) {
        let start = self.phase_start;
        self.mark_from(phase, start);
    }

    fn mark_from(&mut self, phase: StreamPhase, start: Instant) {
        let now = Instant::now();
        self.spans.push(StreamSpan {
            phase,
            start: start.duration_since(self.origin),
            end: now.duration_since(self.origin),
        });
        self.phase_start = now;
    }

    fn publish(&mut self) {
        if !self.published {
            self.published = true;
            self.timings
                .publish(self.req_id, std::mem::take(&mut self.spans));
        }
    }
}

impl Drop for SpanRecorder {
    fn drop(&mut self) {
        self.publish();
    }
}

/// Abstract engine client so tests can inject mock/UDS engines without spawning a GPU process.
#[derive(Clone)]
pub struct EngineHandle {
    inner: Arc<EngineInner>,
    replica: Option<Arc<EngineInner>>,
    timings: Arc<StreamTimings>,
}

struct EngineInner {
    uds_path: PathBuf,
    ready_info: ReadyInfo,
    client: Mutex<ZkipClient>,
    next_req_id: AtomicU64,
    alive: Arc<AtomicBool>,
    ready_deadline: tokio::time::Instant,
    child: Mutex<Option<Child>>,
    restart_count: AtomicU64,
}

impl EngineInner {
    fn live(&self) -> bool {
        if let Ok(mut child) = self.child.try_lock() {
            if child
                .as_mut()
                .is_some_and(|c| !matches!(c.try_wait(), Ok(None)))
            {
                self.alive.store(false, Ordering::Release);
            }
        }
        self.alive.load(Ordering::Acquire)
    }
}

// A slow prefill has no deadline. Once a foreign response arrives, bound the
// wait for a matching frame even if the engine keeps sending stale responses.
async fn read_response(client: &mut ZkipClient, req_id: u64) -> WorkerResult<ZkipFrame> {
    let mut deadline = None;
    loop {
        let frame = match deadline {
            None => client.read_frame().await?,
            Some(at) => tokio::time::timeout_at(at, client.read_frame())
                .await
                .map_err(|_| {
                    WorkerError::Internal(format!("timed out resynchronizing request {req_id}"))
                })??,
        };
        if !matches!(
            frame.message,
            ZkipMessage::Tok(_) | ZkipMessage::Done(_) | ZkipMessage::Err { .. }
        ) {
            continue;
        }
        if frame.req_id == req_id {
            return Ok(frame);
        }
        deadline.get_or_insert_with(|| tokio::time::Instant::now() + Duration::from_secs(5));
    }
}

async fn read_control_frame(client: &mut ZkipClient) -> WorkerResult<ZkipFrame> {
    loop {
        let frame = client.read_frame().await?;
        if matches!(frame.message, ZkipMessage::KvDelta(_)) {
            continue;
        }
        return Ok(frame);
    }
}

impl EngineHandle {
    /// Connect to an already-running `ZKIP` v1 UDS engine server and wait for `Ready`.
    pub async fn connect_uds(
        uds_path: impl Into<PathBuf>,
        child: Option<Child>,
        ready_timeout: Duration,
    ) -> WorkerResult<Self> {
        Self::connect_until(
            uds_path.into(),
            child,
            tokio::time::Instant::now() + ready_timeout,
            Arc::new(AtomicBool::new(true)),
        )
        .await
    }

    async fn connect_until(
        uds_path: PathBuf,
        mut child: Option<Child>,
        deadline: tokio::time::Instant,
        alive: Arc<AtomicBool>,
    ) -> WorkerResult<Self> {
        let mut client = loop {
            match tokio::time::timeout_at(deadline, ZkipClient::connect(&uds_path))
                .await
                .map_err(|_| WorkerError::Internal("timed out connecting to ZKIP".into()))?
            {
                Ok(c) => break c,
                Err(e) => {
                    if let Some(process) = child.as_mut() {
                        if let Ok(Some(status)) = process.try_wait() {
                            return Err(WorkerError::Internal(format!(
                                "engine exited before Ready: {status}"
                            )));
                        }
                    }
                    if tokio::time::Instant::now() >= deadline {
                        return Err(WorkerError::Ipc(e));
                    }
                    tokio::time::sleep_until(
                        deadline.min(tokio::time::Instant::now() + Duration::from_millis(25)),
                    )
                    .await;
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
            replica: None,
            timings: Arc::new(StreamTimings::new()),
            inner: Arc::new(EngineInner {
                uds_path,
                ready_info,
                client: Mutex::new(client),
                next_req_id: AtomicU64::new(1),
                alive,
                ready_deadline: deadline,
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
        let result = async {
            let mut handle = Self::connect_uds(&uds_path, Some(child), ready_timeout).await?;
            if crate::pool::native_batch(entry) {
                handle.connect_batch_peer(entry.max_seq).await?;
            }
            Ok(handle)
        }
        .await;
        if result.is_err() {
            let _ = std::fs::remove_file(uds_path);
        }
        result
    }

    pub fn uds_path(&self) -> &Path {
        &self.inner.uds_path
    }

    pub fn ready_info(&self) -> ReadyInfo {
        self.inner.ready_info
    }

    pub fn is_alive(&self) -> bool {
        self.inner.live() || self.replica.as_ref().is_some_and(|r| r.live())
    }

    /// Wait for request `req_id` to finish, then take its ordered timing spans once.
    ///
    /// Returns `None` on timeout, or when the record was already taken or evicted by
    /// newer requests.
    pub async fn take_stream_timings(
        &self,
        req_id: u64,
        timeout: Duration,
    ) -> Option<Vec<StreamSpan>> {
        let mut changed = self.timings.changed.subscribe();
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            if let Some(spans) = self.timings.take(req_id) {
                return Some(spans);
            }
            match tokio::time::timeout_at(deadline, changed.changed()).await {
                Ok(Ok(())) => {}
                _ => return None,
            }
        }
    }

    pub(crate) async fn connect_batch_peer(&mut self, ctx: u32) -> WorkerResult<()> {
        const CAP_NATIVE_BATCH: u32 = 1 << 8;
        let validate = |info: ReadyInfo| {
            if info.caps_flags & CAP_NATIVE_BATCH == 0 || info.max_slots != 2 || info.max_ctx != ctx
            {
                return Err(WorkerError::Internal(format!(
                    "expected native batch Ready with two {ctx}-token slots, got {info:?}"
                )));
            }
            Ok(())
        };
        validate(self.ready_info())?;
        if let Some(peer) = &self.replica {
            return validate(peer.ready_info);
        }
        // Both transports die with the same child. Only the primary owns the process.
        let peer = Self::connect_until(
            self.inner.uds_path.clone(),
            None,
            self.inner.ready_deadline,
            self.inner.alive.clone(),
        )
        .await?;
        validate(peer.ready_info())?;
        self.pair(peer);
        if !self.has_live_pair() {
            return Err(WorkerError::Internal(
                "native batch child exited during startup".into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn pair(&mut self, other: Self) {
        self.replica = Some(other.inner);
    }

    pub(crate) fn has_live_pair(&self) -> bool {
        self.replica
            .as_ref()
            .is_some_and(|r| r.live() && self.inner.live())
    }

    // The client lock is the one generation permit for each socket. Race both
    // locks so a queued request can use whichever child drains first.
    async fn idle_client(&self) -> Option<(&EngineInner, tokio::sync::MutexGuard<'_, ZkipClient>)> {
        loop {
            let first = &*self.inner;
            let second = self.replica.as_deref().filter(|r| r.live());
            let (engine, client) = match (first.live(), second) {
                (true, Some(other)) => tokio::select! {
                    // Keep serial traffic on the primary for prefix cache reuse.
                    biased;
                    lock = first.client.lock() => (first, lock),
                    lock = other.client.lock() => (other, lock),
                },
                (true, None) => (first, first.client.lock().await),
                (false, Some(other)) => (other, other.client.lock().await),
                (false, None) => return None,
            };
            if engine.live() {
                return Some((engine, client));
            }
        }
    }

    pub fn restart_count(&self) -> u64 {
        self.inner.restart_count.load(Ordering::Acquire)
    }

    /// Send `Ping` and verify matching `Pong`.
    pub async fn ping(&self, payload: Vec<u8>) -> WorkerResult<Vec<u8>> {
        let req_id = self.inner.next_req_id.fetch_add(1, Ordering::Relaxed);
        let mut client = self.inner.client.lock().await;
        client.send_ping(req_id, payload).await?;
        let frame = read_control_frame(&mut client).await?;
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
        let handle = self.clone();

        tokio::spawn(async move {
            let mut recorder = SpanRecorder::new(handle.timings.clone(), req_id);
            let idle = tokio::select! {
                biased;
                _ = tx.closed() => None,
                idle = handle.idle_client() => Some(idle),
            };
            recorder.mark(StreamPhase::IdleWait);
            let Some(Some((inner, mut client))) = idle else {
                if !tx.is_closed() {
                    let _ = tx
                        .send(EngineEvent::Error {
                            code: 500,
                            message: "engine process is not alive".into(),
                        })
                        .await;
                }
                return;
            };
            if tx.is_closed() {
                return;
            }
            let add = client.send_add(req_id, flags, req).await;
            recorder.mark(StreamPhase::Add);
            if let Err(e) = add {
                inner.alive.store(false, Ordering::Release);
                let _ = tx
                    .send(EngineEvent::Error {
                        code: 500,
                        message: e.to_string(),
                    })
                    .await;
                return;
            }

            let mut first_token = true;
            loop {
                let response = tokio::select! {
                    biased;
                    _ = tx.closed() => break,
                    response = read_response(&mut client, req_id) => response,
                };
                let frame = match response {
                    Ok(frame) => frame,
                    Err(e) => {
                        inner.alive.store(false, Ordering::Release);
                        let _ = tx
                            .send(EngineEvent::Error {
                                code: 500,
                                message: e.to_string(),
                            })
                            .await;
                        return;
                    }
                };
                match frame.message {
                    ZkipMessage::Tok(tokens) => {
                        if first_token {
                            first_token = false;
                            recorder.mark(StreamPhase::FirstToken);
                        }
                        let in_think = (frame.flags & zako_ipc::FLAG_IN_THINK) != 0;
                        if tx
                            .send(EngineEvent::Tokens { tokens, in_think })
                            .await
                            .is_err()
                        {
                            break;
                        }
                    }
                    ZkipMessage::Done(stats) => {
                        recorder.mark(StreamPhase::Done);
                        recorder.publish();
                        let _ = tx.send(EngineEvent::Done(stats)).await;
                        return;
                    }
                    ZkipMessage::Err { code, message } => {
                        recorder.publish();
                        let _ = tx.send(EngineEvent::Error { code, message }).await;
                        return;
                    }
                    _ => continue,
                }
            }

            // Both receiver-drop paths keep the lock through the matching terminal frame.
            let cancel_at = Instant::now();
            let drain = tokio::time::timeout(Duration::from_secs(5), async {
                client.send_cancel(req_id).await?;
                loop {
                    let frame = read_response(&mut client, req_id).await?;
                    if matches!(
                        frame.message,
                        ZkipMessage::Done(_) | ZkipMessage::Err { .. }
                    ) {
                        return Ok::<_, WorkerError>(());
                    }
                }
            })
            .await;
            recorder.mark_from(StreamPhase::Drain, cancel_at);
            // Publish only after the terminal frame (or failed drain), so timings
            // cannot be taken while the engine slot is still reserved.
            recorder.publish();
            if !matches!(drain, Ok(Ok(()))) {
                // Without a terminal frame the connection may still carry the old
                // request; never hand it to the next request.
                inner.alive.store(false, Ordering::Release);
            }
        });

        Ok((req_id, rx))
    }

    pub async fn park(&self) -> WorkerResult<()> {
        let req_id = self.inner.next_req_id.fetch_add(1, Ordering::Relaxed);
        let mut client = self.inner.client.lock().await;
        client.send_park(req_id).await?;
        let frame = read_control_frame(&mut client).await?;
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
        let frame = read_control_frame(&mut client).await?;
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
        self.mark_dead();
        if let Some(other) = &self.replica {
            tokio::join!(Self::stop(&self.inner), Self::stop(other));
        } else {
            Self::stop(&self.inner).await;
        }
    }

    async fn stop(inner: &EngineInner) {
        let _ = tokio::time::timeout(Duration::from_secs(2), async {
            let mut client = inner.client.lock().await;
            let req_id = inner.next_req_id.fetch_add(1, Ordering::Relaxed);
            client.send_quit(req_id).await
        })
        .await;
        let mut child_guard = inner.child.lock().await;
        if let Some(mut child) = child_guard.take() {
            match tokio::time::timeout(Duration::from_secs(5), child.wait()).await {
                Ok(_) => {}
                Err(_) => {
                    let _ = child.start_kill();
                    let _ = child.wait().await;
                }
            }
        }
        let _ = std::fs::remove_file(&inner.uds_path);
    }

    /// Mark engine crashed (used by supervisor/tests).
    pub fn mark_dead(&self) {
        self.inner.alive.store(false, Ordering::Release);
        if let Some(other) = &self.replica {
            other.alive.store(false, Ordering::Release);
        }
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

    let native = crate::pool::native_batch(entry);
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
    if native {
        args.push((u64::from(entry.max_seq) * 2).to_string());
        args.push("--ipc-batch".into());
    } else {
        args.push(entry.max_seq.to_string());
    }

    if !is_lamq14 || entry.max_slots > 1 {
        args.push("--max-slots".to_string());
        args.push(if native { 2 } else { entry.max_slots }.to_string());
    }

    args.push("--kv".to_string());
    args.push(entry.kv.as_str().to_string());

    if !native {
        if let Some(mode) = &entry.mode {
            args.push(if is_lamq14 { "--spec-mode" } else { "--mode" }.into());
            args.push(mode.clone());
        }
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

    if native {
        args.extend(["--mode".into(), "hybrid".into()]);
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
    if entry.extra_args.iter().any(|arg| arg == "--ipc-batch") {
        return Err(WorkerError::BadRequest(
            "--ipc-batch is reserved for native dispatch".into(),
        ));
    }
    let mut cmd = Command::new(engine_bin);
    if crate::pool::native_batch(entry) {
        if entry.max_seq <= 16 || entry.max_seq > i32::MAX as u32 / 2 || entry.max_seq % 16 != 0 {
            return Err(WorkerError::BadRequest(
                "invalid native batch slot context".into(),
            ));
        }
        cmd.env("BW_PAGED_KV", "0")
            .env("ZAKO_BATCH_FAIR_PREFILL", "1")
            .env("ZAKO_BATCH_INTERACTIVE_PREFILL", "1")
            .env_remove("ZAKO_CHUNKED_PREFILL_TOKENS");
    }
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
