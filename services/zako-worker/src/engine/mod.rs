use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio::process::{Child, Command};
use tokio::sync::{mpsc, oneshot, Mutex, Notify, OwnedSemaphorePermit, RwLock, Semaphore};
use zako_ipc::{
    AddRequest, DoneStats, ReadyInfo, ZkipClient, ZkipFrame, ZkipMessage, ZkipReader, ZkipWriter,
    FLAG_HAS_VIS_SHM,
};

use crate::domain::{ModelPoolEntry, WorkerError, WorkerResult};

/// Streaming events emitted by an engine slot during generation.
#[derive(Debug, Clone)]
pub enum EngineEvent {
    Tokens { tokens: Vec<u32>, in_think: bool, logprobs: Option<Vec<zako_ipc::TokenLogprob>> },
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

const CAP_NATIVE_BATCH: u32 = 1 << 8;
const STREAM_FRAME_CHAN_CAP: usize = 64;

enum PendingReq {
    Stream {
        tx: mpsc::Sender<Result<ZkipFrame, String>>,
        overflowed: Arc<AtomicBool>,
        terminal_seen: Arc<AtomicBool>,
        overflow_notify: Arc<Notify>,
    },
    Control(oneshot::Sender<WorkerResult<ZkipFrame>>),
}

struct PendingTable {
    map: HashMap<u64, PendingReq>,
    closed_error: Option<String>,
}

struct EngineInner {
    uds_path: PathBuf,
    model_id: String,
    ready_info: ReadyInfo,
    writer: Mutex<ZkipWriter>,
    pending: Arc<std::sync::Mutex<PendingTable>>,
    slots: Arc<Semaphore>,
    conn_slots: usize,
    control_inflight: RwLock<()>,
    next_req_id: AtomicU64,
    alive: Arc<AtomicBool>,
    ready_deadline: tokio::time::Instant,
    child: Mutex<Option<Child>>,
    restart_count: AtomicU64,
    reader_task: tokio::task::JoinHandle<()>,
}

impl Drop for EngineInner {
    fn drop(&mut self) {
        self.reader_task.abort();
    }
}

impl EngineInner {
    fn live(&self) -> bool {
        if let Ok(mut child) = self.child.try_lock() {
            if child
                .as_mut()
                .is_some_and(|c| !matches!(c.try_wait(), Ok(None)))
            {
                self.mark_dead_with_error("engine process exited".to_string());
            }
        }
        self.alive.load(Ordering::Acquire)
    }

    fn mark_dead_with_error(&self, err_msg: String) {
        self.alive.store(false, Ordering::Release);
        self.slots.close();
        let drained = {
            if let Ok(mut table) = self.pending.lock() {
                table.closed_error.get_or_insert(err_msg.clone());
                std::mem::take(&mut table.map)
            } else {
                HashMap::new()
            }
        };
        fail_pending_waiters(drained, &err_msg);
    }

    fn register_stream(
        &self,
        req_id: u64,
        tx: mpsc::Sender<Result<ZkipFrame, String>>,
        overflowed: Arc<AtomicBool>,
        terminal_seen: Arc<AtomicBool>,
        overflow_notify: Arc<Notify>,
    ) -> Result<(), String> {
        let mut table = self
            .pending
            .lock()
            .map_err(|_| "pending table lock poisoned".to_string())?;
        if let Some(err) = &table.closed_error {
            return Err(err.clone());
        }
        table.map.insert(
            req_id,
            PendingReq::Stream {
                tx,
                overflowed,
                terminal_seen,
                overflow_notify,
            },
        );
        Ok(())
    }

    fn register_control(
        &self,
        req_id: u64,
        tx: oneshot::Sender<WorkerResult<ZkipFrame>>,
    ) -> WorkerResult<()> {
        let mut table = self
            .pending
            .lock()
            .map_err(|_| WorkerError::Internal("pending table lock poisoned".to_string()))?;
        if let Some(err) = &table.closed_error {
            return Err(WorkerError::Internal(err.clone()));
        }
        table.map.insert(req_id, PendingReq::Control(tx));
        Ok(())
    }

    fn remove_pending(&self, req_id: u64) {
        if let Ok(mut table) = self.pending.lock() {
            table.map.remove(&req_id);
        }
    }
}

fn fail_pending_waiters(drained: HashMap<u64, PendingReq>, err_msg: &str) {
    for (_, waiter) in drained {
        match waiter {
            PendingReq::Stream { tx, .. } => {
                let _ = tx.try_send(Err(err_msg.to_string()));
            }
            PendingReq::Control(tx) => {
                let _ = tx.send(Err(WorkerError::Internal(err_msg.to_string())));
            }
        }
    }
}

static KV_DELTA_TX: std::sync::OnceLock<tokio::sync::mpsc::Sender<(String, zako_ipc::KvDelta)>> =
    std::sync::OnceLock::new();

/// Register a non-blocking channel sink that forwards engine `ZkipMessage::KvDelta`
/// frames to the cluster gateway without ever stalling inference.
pub fn install_kv_delta_sender(tx: tokio::sync::mpsc::Sender<(String, zako_ipc::KvDelta)>) {
    let _ = KV_DELTA_TX.set(tx);
}

fn spawn_reader_task(
    mut reader: ZkipReader,
    pending: Arc<std::sync::Mutex<PendingTable>>,
    alive: Arc<AtomicBool>,
    slots: Arc<Semaphore>,
    model_id: String,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut kv_delta_overflowed = false;
        loop {
            match reader.read_frame().await {
                Ok(frame) => {
                    if let ZkipMessage::KvDelta(delta) = frame.message {
                        if delta.clear || !delta.inserted.is_empty() || !delta.evicted.is_empty() {
                            if let Some(tx) = KV_DELTA_TX.get() {
                                if kv_delta_overflowed {
                                    let resync = zako_ipc::KvDelta {
                                        clear: true,
                                        inserted: Vec::new(),
                                        evicted: Vec::new(),
                                    };
                                    if tx.try_send((model_id.clone(), resync)).is_ok() {
                                        kv_delta_overflowed = false;
                                        if tx.try_send((model_id.clone(), delta)).is_err() {
                                            kv_delta_overflowed = true;
                                        }
                                    }
                                } else if tx.try_send((model_id.clone(), delta)).is_err() {
                                    kv_delta_overflowed = true;
                                }
                            }
                        }
                        continue;
                    }
                    let req_id = frame.req_id;
                    let is_terminal = matches!(
                        frame.message,
                        ZkipMessage::Done(_)
                            | ZkipMessage::Err { .. }
                            | ZkipMessage::Pong(_)
                            | ZkipMessage::Parked
                            | ZkipMessage::Resumed
                    );
                    let control_target = {
                        let Ok(mut table) = pending.lock() else {
                            break;
                        };
                        if is_terminal {
                            match table.map.remove(&req_id) {
                                Some(PendingReq::Stream {
                                    tx,
                                    overflowed,
                                    terminal_seen,
                                    overflow_notify,
                                }) => {
                                    terminal_seen.store(true, Ordering::Release);
                                    if !overflowed.load(Ordering::Acquire)
                                        && matches!(
                                            tx.try_send(Ok(frame)),
                                            Err(mpsc::error::TrySendError::Full(_))
                                        )
                                    {
                                        overflowed.store(true, Ordering::Release);
                                    }
                                    overflow_notify.notify_waiters();
                                    None
                                }
                                Some(PendingReq::Control(tx)) => Some((tx, frame)),
                                None => None,
                            }
                        } else {
                            match table.map.get(&req_id) {
                                Some(PendingReq::Stream {
                                    tx,
                                    overflowed,
                                    overflow_notify,
                                    ..
                                }) => {
                                    if overflowed.load(Ordering::Acquire) {
                                        // Keep the entry alive until the terminal frame arrives so
                                        // the consumer can drain or cancel cleanly without dropping
                                        // engine slot synchronization.
                                    } else {
                                        match tx.try_send(Ok(frame)) {
                                            Ok(()) => {}
                                            Err(mpsc::error::TrySendError::Full(_)) => {
                                                overflowed.store(true, Ordering::Release);
                                                overflow_notify.notify_waiters();
                                            }
                                            Err(mpsc::error::TrySendError::Closed(_)) => {
                                                table.map.remove(&req_id);
                                            }
                                        }
                                    }
                                    None
                                }
                                _ => None,
                            }
                        }
                    };
                    if let Some((tx, frame)) = control_target {
                        let _ = tx.send(Ok(frame));
                    }
                }
                Err(e) => {
                    let err_msg = e.to_string();
                    alive.store(false, Ordering::Release);
                    slots.close();
                    let drained = {
                        if let Ok(mut table) = pending.lock() {
                            table.closed_error.get_or_insert(err_msg.clone());
                            std::mem::take(&mut table.map)
                        } else {
                            HashMap::new()
                        }
                    };
                    fail_pending_waiters(drained, &err_msg);
                    break;
                }
            }
        }
    })
}

impl EngineHandle {
    /// Connect to an already-running `ZKIP` v1 UDS engine server and wait for `Ready`.
    pub async fn connect_uds(
        uds_path: impl Into<PathBuf>,
        child: Option<Child>,
        ready_timeout: Duration,
    ) -> WorkerResult<Self> {
        let path = uds_path.into();
        let fallback_id = path.file_stem().and_then(|s| s.to_str()).unwrap_or("").to_owned();
        Self::connect_until(
            path,
            child,
            tokio::time::Instant::now() + ready_timeout,
            Arc::new(AtomicBool::new(true)),
            fallback_id,
        )
        .await
    }

    pub async fn connect_uds_for_model(
        uds_path: impl Into<PathBuf>,
        child: Option<Child>,
        ready_timeout: Duration,
        model_id: String,
    ) -> WorkerResult<Self> {
        Self::connect_until(
            uds_path.into(),
            child,
            tokio::time::Instant::now() + ready_timeout,
            Arc::new(AtomicBool::new(true)),
            model_id,
        )
        .await
    }

    async fn connect_until(
        uds_path: PathBuf,
        mut child: Option<Child>,
        deadline: tokio::time::Instant,
        alive: Arc<AtomicBool>,
        model_id: String,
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

        let (reader, writer) = client.into_split();
        let conn_slots = if ready_info.caps_flags & CAP_NATIVE_BATCH != 0 {
            1
        } else {
            ready_info.max_slots.max(1) as usize
        };
        let slots = Arc::new(Semaphore::new(conn_slots));
        let pending = Arc::new(std::sync::Mutex::new(PendingTable {
            map: HashMap::new(),
            closed_error: None,
        }));
        let reader_task = spawn_reader_task(
            reader,
            Arc::clone(&pending),
            Arc::clone(&alive),
            Arc::clone(&slots),
            model_id.clone(),
        );

        Ok(Self {
            replica: None,
            timings: Arc::new(StreamTimings::new()),
            inner: Arc::new(EngineInner {
                uds_path,
                model_id,
                ready_info,
                writer: Mutex::new(writer),
                pending,
                slots,
                conn_slots,
                control_inflight: RwLock::new(()),
                next_req_id: AtomicU64::new(1),
                alive,
                ready_deadline: deadline,
                child: Mutex::new(child),
                restart_count: AtomicU64::new(0),
                reader_task,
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
            let mut handle = Self::connect_uds_for_model(&uds_path, Some(child), ready_timeout, entry.model_id.clone()).await?;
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
            self.inner.model_id.clone(),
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

    // Acquire one generation slot permit on a live connection, preferring the primary
    // for prefix cache reuse and spilling to the replica when paired.
    async fn acquire_slot(&self) -> Option<(Arc<EngineInner>, OwnedSemaphorePermit)> {
        loop {
            let first = self.inner.live().then(|| Arc::clone(&self.inner));
            let second = self.replica.as_ref().filter(|r| r.live()).cloned();
            let acquired = match (first, second) {
                (Some(first), Some(other)) => {
                    // Prefer the connection with fewer in-flight requests, breaking ties
                    // toward primary for serial prefix cache reuse.
                    let first_busy = first
                        .conn_slots
                        .saturating_sub(first.slots.available_permits());
                    let other_busy = other
                        .conn_slots
                        .saturating_sub(other.slots.available_permits());
                    let fast = if other_busy < first_busy {
                        Arc::clone(&other.slots)
                            .try_acquire_owned()
                            .ok()
                            .map(|p| (Arc::clone(&other), p))
                    } else {
                        Arc::clone(&first.slots)
                            .try_acquire_owned()
                            .ok()
                            .map(|p| (Arc::clone(&first), p))
                    };
                    if fast.is_some() {
                        fast
                    } else {
                        tokio::select! {
                            biased;
                            permit = Arc::clone(&first.slots).acquire_owned() => {
                                permit.ok().map(|p| (first, p))
                            }
                            permit = Arc::clone(&other.slots).acquire_owned() => {
                                permit.ok().map(|p| (other, p))
                            }
                        }
                    }
                }
                (Some(first), None) => Arc::clone(&first.slots)
                    .acquire_owned()
                    .await
                    .ok()
                    .map(|p| (first, p)),
                (None, Some(other)) => Arc::clone(&other.slots)
                    .acquire_owned()
                    .await
                    .ok()
                    .map(|p| (other, p)),
                (None, None) => return None,
            };
            if let Some((engine, permit)) = acquired {
                if engine.live() {
                    return Some((engine, permit));
                }
            }
            if !self.is_alive() {
                return None;
            }
        }
    }

    pub fn restart_count(&self) -> u64 {
        self.inner.restart_count.load(Ordering::Acquire)
    }

    async fn send_control_frame_on(
        inner: &EngineInner,
        frame: ZkipFrame,
    ) -> WorkerResult<ZkipFrame> {
        let _control_guard = inner.control_inflight.read().await;
        // On single-slot connections, serialize control frames behind any active
        // generation or cancel-drain so Cancel reaches the engine before Ping.
        let _slot_permit = if inner.conn_slots == 1 {
            Some(
                Arc::clone(&inner.slots)
                    .acquire_owned()
                    .await
                    .map_err(|_| WorkerError::Internal("engine process is not alive".to_string()))?,
            )
        } else {
            None
        };
        let req_id = frame.req_id;
        let (tx, rx) = oneshot::channel();
        inner.register_control(req_id, tx)?;
        let write_res = {
            let mut writer = inner.writer.lock().await;
            writer.write_frame(&frame).await
        };
        if let Err(e) = write_res {
            inner.remove_pending(req_id);
            inner.mark_dead_with_error(e.to_string());
            return Err(WorkerError::Ipc(e));
        }
        match tokio::time::timeout(Duration::from_secs(10), rx).await {
            Ok(Ok(res)) => res,
            Ok(Err(_)) => Err(WorkerError::Internal(
                "engine UDS stream closed before control reply".to_string(),
            )),
            Err(_) => {
                inner.remove_pending(req_id);
                Err(WorkerError::Internal(
                    "engine control frame timed out after 10s".to_string(),
                ))
            }
        }
    }

    async fn send_control_frame(&self, frame: ZkipFrame) -> WorkerResult<ZkipFrame> {
        if let Some(other) = &self.replica {
            let replica_req_id = other.next_req_id.fetch_add(1, Ordering::Relaxed);
            let replica_frame =
                ZkipFrame::new(replica_req_id, frame.flags, frame.message.clone());
            let (primary_res, replica_res) = tokio::join!(
                Self::send_control_frame_on(&self.inner, frame),
                Self::send_control_frame_on(other, replica_frame),
            );
            replica_res?;
            primary_res
        } else {
            Self::send_control_frame_on(&self.inner, frame).await
        }
    }

    /// Send `Ping` and verify matching `Pong`.
    pub async fn ping(&self, payload: Vec<u8>) -> WorkerResult<Vec<u8>> {
        let req_id = self.inner.next_req_id.fetch_add(1, Ordering::Relaxed);
        let frame = self
            .send_control_frame(ZkipFrame::new(req_id, 0, ZkipMessage::Ping(payload)))
            .await?;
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
    /// Multiplexes up to `max_slots` concurrent in-flight requests on a single UDS socket,
    /// immediately propagates downstream receiver drop (`tx.closed()`) to a `ZKIP` `Cancel`
    /// frame, and holds the slot permit until the engine's terminal `Done`/`Err` frame arrives.
    pub async fn generate_stream_with_flags(
        &self,
        req: AddRequest,
        extra_flags: u32,
    ) -> WorkerResult<(u64, mpsc::Receiver<EngineEvent>)> {
        self.generate_stream_with_flags_and_guards(req, extra_flags, Vec::new())
            .await
    }

    pub async fn generate_stream_with_flags_and_guards(
        &self,
        req: AddRequest,
        extra_flags: u32,
        guards: Vec<Box<dyn std::any::Any + Send + Sync>>,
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
            let _guards = guards;
            let mut recorder = SpanRecorder::new(handle.timings.clone(), req_id);
            let slot = tokio::select! {
                biased;
                _ = tx.closed() => None,
                slot = handle.acquire_slot() => Some(slot),
            };
            recorder.mark(StreamPhase::IdleWait);
            let Some(Some((inner, _permit))) = slot else {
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

            let (frame_tx, mut frame_rx) = mpsc::channel(STREAM_FRAME_CHAN_CAP);
            let overflowed = Arc::new(AtomicBool::new(false));
            let terminal_seen = Arc::new(AtomicBool::new(false));
            let overflow_notify = Arc::new(Notify::new());
            if let Err(msg) = inner.register_stream(
                req_id,
                frame_tx,
                Arc::clone(&overflowed),
                Arc::clone(&terminal_seen),
                Arc::clone(&overflow_notify),
            ) {
                let _ = tx
                    .send(EngineEvent::Error {
                        code: 500,
                        message: msg,
                    })
                    .await;
                return;
            }

            let add = {
                let mut writer = inner.writer.lock().await;
                writer.send_add(req_id, flags, req).await
            };
            recorder.mark(StreamPhase::Add);
            if let Err(e) = add {
                inner.remove_pending(req_id);
                inner.mark_dead_with_error(e.to_string());
                let _ = tx
                    .send(EngineEvent::Error {
                        code: 500,
                        message: e.to_string(),
                    })
                    .await;
                return;
            }

            let mut first_token = true;
            let mut consumer_overflow = false;
            loop {
                let response = tokio::select! {
                    biased;
                    _ = tx.closed() => break,
                    _ = overflow_notify.notified() => {
                        if overflowed.load(Ordering::Acquire) {
                            consumer_overflow = true;
                            break;
                        }
                        continue;
                    }
                    response = frame_rx.recv() => response,
                };
                let frame = match response {
                    Some(Ok(frame)) => frame,
                    Some(Err(msg)) => {
                        inner.mark_dead_with_error(msg.clone());
                        let _ = tx
                            .send(EngineEvent::Error {
                                code: 500,
                                message: msg,
                            })
                            .await;
                        return;
                    }
                    None => {
                        if overflowed.load(Ordering::Acquire) {
                            consumer_overflow = true;
                            break;
                        }
                        let msg = "engine UDS stream closed".to_string();
                        inner.mark_dead_with_error(msg.clone());
                        let _ = tx
                            .send(EngineEvent::Error {
                                code: 500,
                                message: msg,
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
                            .send(EngineEvent::Tokens { tokens, in_think, logprobs: None })
                            .await
                            .is_err()
                        {
                            break;
                        }
                    }
                    ZkipMessage::TokLogprobs { tokens, logprobs } => {
                        if first_token {
                            first_token = false;
                            recorder.mark(StreamPhase::FirstToken);
                        }
                        let in_think = (frame.flags & zako_ipc::FLAG_IN_THINK) != 0;
                        if tx
                            .send(EngineEvent::Tokens {
                                tokens,
                                in_think,
                                logprobs: Some(logprobs),
                            })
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

            // Receiver dropped or stream buffer overflowed: keep the slot permit
            // until the matching terminal frame arrives (or terminate the stuck engine).
            if terminal_seen.load(Ordering::Acquire) {
                inner.remove_pending(req_id);
                recorder.publish();
                if consumer_overflow && !tx.is_closed() {
                    let _ = tx
                        .send(EngineEvent::Error {
                            code: 503,
                            message: "slow consumer: stream buffer overflow".into(),
                        })
                        .await;
                }
                return;
            }
            enum DrainErr {
                Write(WorkerError),
                Transport(String),
            }
            let cancel_at = Instant::now();
            let drain = tokio::time::timeout(Duration::from_secs(5), async {
                {
                    let mut writer = inner.writer.lock().await;
                    writer
                        .send_cancel(req_id)
                        .await
                        .map_err(|e| DrainErr::Write(WorkerError::Ipc(e)))?;
                }
                if terminal_seen.load(Ordering::Acquire) {
                    return Ok::<_, DrainErr>(());
                }
                if overflowed.load(Ordering::Acquire) {
                    loop {
                        if terminal_seen.load(Ordering::Acquire) {
                            return Ok::<_, DrainErr>(());
                        }
                        if !inner.alive.load(Ordering::Acquire) {
                            return Err(DrainErr::Transport(
                                "engine UDS stream closed during overflow drain".into(),
                            ));
                        }
                        tokio::select! {
                            _ = overflow_notify.notified() => {}
                            _ = tokio::time::sleep(Duration::from_millis(25)) => {}
                        }
                    }
                }
                loop {
                    tokio::select! {
                        biased;
                        _ = overflow_notify.notified() => {
                            if terminal_seen.load(Ordering::Acquire) {
                                return Ok::<_, DrainErr>(());
                            }
                            if overflowed.load(Ordering::Acquire) {
                                continue;
                            }
                        }
                        msg = frame_rx.recv() => {
                            match msg {
                                Some(Ok(frame)) => {
                                    if matches!(
                                        frame.message,
                                        ZkipMessage::Done(_) | ZkipMessage::Err { .. }
                                    ) {
                                        return Ok::<_, DrainErr>(());
                                    }
                                }
                                Some(Err(msg)) => return Err(DrainErr::Transport(msg)),
                                None => {
                                    if terminal_seen.load(Ordering::Acquire) {
                                        return Ok::<_, DrainErr>(());
                                    }
                                    return Err(DrainErr::Transport(
                                        "engine UDS stream closed during cancel drain".into(),
                                    ));
                                }
                            }
                        }
                    }
                }
            })
            .await;
            recorder.mark_from(StreamPhase::Drain, cancel_at);
            // Publish only after the terminal frame (or failed drain), so timings
            // cannot be taken while the engine slot is still reserved.
            recorder.publish();
            match drain {
                Ok(Ok(())) => {
                    inner.remove_pending(req_id);
                }
                Ok(Err(DrainErr::Write(e))) => {
                    inner.remove_pending(req_id);
                    inner.mark_dead_with_error(e.to_string());
                }
                Ok(Err(DrainErr::Transport(msg))) => {
                    inner.remove_pending(req_id);
                    inner.mark_dead_with_error(msg);
                }
                Err(_elapsed) => {
                    // Quarantine and kill the stuck engine so a single-slot connection
                    // cannot interleave a new Add with an orphan generation.
                    inner.remove_pending(req_id);
                    let reason = format!(
                        "cancel drain timed out after 5s for req_id={req_id}; terminating stuck engine"
                    );
                    eprintln!("[engine] {reason}");
                    handle.mark_dead();
                    inner.mark_dead_with_error(reason);
                    Self::kill_child_async(&inner);
                    if !Arc::ptr_eq(&inner, &handle.inner) {
                        Self::kill_child_async(&handle.inner);
                    }
                }
            }
            if consumer_overflow && !tx.is_closed() {
                let _ = tx
                    .send(EngineEvent::Error {
                        code: 503,
                        message: "slow consumer: stream buffer overflow".into(),
                    })
                    .await;
            }
        });

        Ok((req_id, rx))
    }

    pub async fn park(&self) -> WorkerResult<()> {
        let req_id = self.inner.next_req_id.fetch_add(1, Ordering::Relaxed);
        let frame = self
            .send_control_frame(ZkipFrame::new(req_id, 0, ZkipMessage::Park))
            .await?;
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
        let frame = self
            .send_control_frame(ZkipFrame::new(req_id, 0, ZkipMessage::Resume))
            .await?;
        match frame.message {
            ZkipMessage::Resumed => Ok(()),
            ZkipMessage::Err { code, message } => Err(WorkerError::Engine { code, message }),
            other => Err(WorkerError::Internal(format!(
                "expected Resumed, got {:?}",
                other.opcode()
            ))),
        }
    }

    fn kill_child_async(inner: &Arc<EngineInner>) {
        if let Ok(mut child_guard) = inner.child.try_lock() {
            if let Some(mut child) = child_guard.take() {
                let _ = child.start_kill();
                tokio::spawn(async move {
                    let _ = child.wait().await;
                });
            }
        } else {
            let inner_cl = Arc::clone(inner);
            tokio::spawn(async move {
                let mut child_guard = inner_cl.child.lock().await;
                if let Some(mut child) = child_guard.take() {
                    let _ = child.start_kill();
                    let _ = child.wait().await;
                }
            });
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

    #[cfg(unix)]
    fn signal_process_group(pid: u32, sig: i32) {
        extern "C" {
            fn kill(pid: i32, sig: i32) -> i32;
        }
        if let Ok(pgid) = i32::try_from(pid) {
            if pgid > 0 {
                unsafe {
                    let _ = kill(-pgid, sig);
                }
            }
        }
    }

    async fn stop(inner: &EngineInner) {
        const QUIT_TIMEOUT: Duration = Duration::from_millis(500);
        const TERM_TIMEOUT: Duration = Duration::from_millis(1500);
        const SIGTERM: i32 = 15;
        const SIGKILL: i32 = 9;

        let _ = tokio::time::timeout(QUIT_TIMEOUT, async {
            let _control_drain = inner.control_inflight.write().await;
            let mut writer = inner.writer.lock().await;
            let req_id = inner.next_req_id.fetch_add(1, Ordering::Relaxed);
            writer.send_quit(req_id).await
        })
        .await;
        inner.reader_task.abort();
        inner.mark_dead_with_error("engine shut down".to_string());
        let mut child_guard = inner.child.lock().await;
        if let Some(mut child) = child_guard.take() {
            let pid = child.id();
            match tokio::time::timeout(QUIT_TIMEOUT, child.wait()).await {
                Ok(_) => {}
                Err(_) => {
                    #[cfg(unix)]
                    if let Some(p) = pid {
                        Self::signal_process_group(p, SIGTERM);
                    }
                    match tokio::time::timeout(TERM_TIMEOUT, child.wait()).await {
                        Ok(_) => {}
                        Err(_) => {
                            #[cfg(unix)]
                            if let Some(p) = pid {
                                Self::signal_process_group(p, SIGKILL);
                            }
                            let _ = child.start_kill();
                            let _ = child.wait().await;
                        }
                    }
                }
            }
        }
        let _ = std::fs::remove_file(&inner.uds_path);
    }

    /// Mark engine crashed (used by supervisor/tests).
    pub fn mark_dead(&self) {
        self.inner.alive.store(false, Ordering::Release);
        self.inner.slots.close();
        if let Some(other) = &self.replica {
            other.alive.store(false, Ordering::Release);
            other.slots.close();
        }
    }

    /// Send a raw frame directly (helper for advanced control/tests).
    pub async fn write_raw_frame(&self, frame: &ZkipFrame) -> WorkerResult<()> {
        let mut writer = self.inner.writer.lock().await;
        writer.write_frame(frame).await?;
        Ok(())
    }
}

/// Build CLI arguments for spawning an engine subprocess, resolving logical model names
/// against `models_dir` and using `--model-dir` / `--spec-mode` for `zako-lamq14`.
pub fn validate_draft_len(engine_bin: &Path, entry: &ModelPoolEntry) -> Result<(), WorkerError> {
    let Some(draft_len) = entry.draft_len else {
        return Ok(());
    };
    if draft_len == 0 {
        return Ok(());
    }
    let bin_name = engine_bin
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("");
    let is_lamq14 = entry.is_lamq14() || bin_name.to_ascii_lowercase().contains("lamq14");
    if is_lamq14 {
        if matches!(draft_len, 4 | 8 | 12 | 16) {
            return Ok(());
        }
        return Err(WorkerError::BadRequest(format!(
            "unsupported draft_len {draft_len} for zako-lamq14 (supported: 0, 4, 8, 12, 16)"
        )));
    }
    if bin_name.contains("zako-core") {
        if (2..=8).contains(&draft_len) {
            return Ok(());
        }
        return Err(WorkerError::BadRequest(format!(
            "unsupported draft_len {draft_len} for zako-core (supported: 0 or 2..=8)"
        )));
    }
    if bin_name.contains("zako-gemma4") {
        if (1..=16).contains(&draft_len) {
            return Ok(());
        }
        return Err(WorkerError::BadRequest(format!(
            "unsupported draft_len {draft_len} for zako-gemma4 (supported: 0 or 1..=16)"
        )));
    }
    Err(WorkerError::BadRequest(format!(
        "draft_len {draft_len} is not supported by engine '{bin_name}'"
    )))
}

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
    if let Some(lora_path) = &entry.lora {
        args.push("--lora".to_string());
        args.push(lora_path.to_string_lossy().into_owned());
        if let Some(scale) = entry.lora_scale {
            args.push("--lora-scale".to_string());
            args.push(format!("{scale}"));
        }
    }

    let native_slots = entry.max_slots.clamp(2, 8);
    args.push("--max-seq".to_string());
    if native {
        let native_max_seq = (u64::from(entry.max_seq) * u64::from(native_slots)).min(262_144);
        args.push(native_max_seq.to_string());
        args.push("--ipc-batch".into());
    } else {
        args.push(entry.max_seq.to_string());
    }

    if !is_lamq14 || entry.max_slots > 1 {
        args.push("--max-slots".to_string());
        args.push(if native { native_slots } else { entry.max_slots }.to_string());
    }

    args.push("--kv".to_string());
    args.push(entry.kv.as_str().to_string());
    if entry.keep_l0_k && !matches!(entry.kv, crate::domain::config::KvMode::Bf16 | crate::domain::config::KvMode::Fp16) {
        args.push("--keep-l0-k".to_string());
    }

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

    if let Some(draft_len) = entry.draft_len {
        if draft_len > 0 {
            let bin_name = engine_bin
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("");
            if is_lamq14 || bin_name.contains("zako-core") {
                args.push("--df-verify-t".to_string());
                args.push(draft_len.to_string());
            } else if bin_name.contains("zako-gemma4") {
                args.push("--gamma".to_string());
                args.push(draft_len.to_string());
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
            .env("ZAKO_BATCH_INTERACTIVE_PREFILL_SLICE_MS", "250")
            .env("ZAKO_BATCH_INTERACTIVE_PREFILL_DECODE_MS", "150")
            .env_remove("ZAKO_CHUNKED_PREFILL_TOKENS");
    }
    validate_draft_len(engine_bin, entry)?;
    for arg in build_engine_args(engine_bin, entry, uds_path) {
        cmd.arg(arg);
    }
    let ld_path = build_cuda_ld_library_path();
    if !ld_path.is_empty() {
        cmd.env("LD_LIBRARY_PATH", ld_path);
    }
    #[cfg(unix)]
    cmd.process_group(0);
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

#[cfg(test)]
mod tests {
    use super::*;
    use zako_ipc::ZkipServer;

    fn sample_add() -> AddRequest {
        AddRequest {
            max_new: 16,
            temperature: 0.0,
            think_temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            top_k: 0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            seed: 42,
            think_budget: 0,
            grammar_mode: 0,
            mode_id: 0,
            stop_ids: vec![],
            prompt_ids: vec![1, 2, 3],
            vis_shm: String::new(),
            schema_keys: String::new(),
            top_logprobs: 0,
        }
    }

    fn sample_done(completion_tokens: u32) -> DoneStats {
        DoneStats {
            completion_tokens,
            cached_tokens: 0,
            prefill_tps: 1000.0,
            decode_tps: 100.0,
            avg_accept: 1.0,
            prefix_hit_ns: 0,
            vram_mib: 0.0,
            think_loop_cuts: 0,
        }
    }

    #[tokio::test]
    async fn multiplexed_single_uds_interleaves_concurrent_requests_and_ping() {
        let sock_path = format!("/dev/shm/zako_mux_test_{}.sock", std::process::id());
        let server = ZkipServer::bind_path(&sock_path).expect("bind mock mux UDS");

        let srv = tokio::spawn(async move {
            let mut conn = server.accept().await.expect("accept client");
            conn.write_frame(&ZkipFrame::new(
                0,
                0,
                ZkipMessage::Ready(ReadyInfo {
                    max_slots: 2,
                    max_ctx: 8192,
                    caps_flags: 0,
                }),
            ))
            .await
            .unwrap();

            // Must receive BOTH Add frames before sending any Tok frames (proves no serialization).
            let f1 = tokio::time::timeout(Duration::from_secs(2), conn.read_frame())
                .await
                .expect("first Add arrived")
                .expect("read first Add");
            let f2 = tokio::time::timeout(Duration::from_secs(2), conn.read_frame())
                .await
                .expect("second Add arrived while first still in flight")
                .expect("read second Add");
            assert!(matches!(f1.message, ZkipMessage::Add(_)));
            assert!(matches!(f2.message, ZkipMessage::Add(_)));
            let id1 = f1.req_id;
            let id2 = f2.req_id;
            assert_ne!(id1, id2);

            // Interleave Tok frames across both req_ids.
            conn.write_frame(&ZkipFrame::new(id1, 0, ZkipMessage::Tok(vec![101])))
                .await
                .unwrap();
            conn.write_frame(&ZkipFrame::new(id2, 0, ZkipMessage::Tok(vec![201])))
                .await
                .unwrap();

            // Handle a Ping while both streams remain open.
            let ping = tokio::time::timeout(Duration::from_secs(2), conn.read_frame())
                .await
                .expect("ping arrived during active streams")
                .expect("read ping");
            let ZkipMessage::Ping(payload) = ping.message else {
                panic!("expected Ping, got {:?}", ping.message.opcode());
            };
            conn.write_frame(&ZkipFrame::new(ping.req_id, 0, ZkipMessage::Pong(payload)))
                .await
                .unwrap();

            // Second interleaved Tok pair, then out-of-order Done (id2 before id1).
            conn.write_frame(&ZkipFrame::new(id1, 0, ZkipMessage::Tok(vec![102])))
                .await
                .unwrap();
            conn.write_frame(&ZkipFrame::new(id2, 0, ZkipMessage::Tok(vec![202])))
                .await
                .unwrap();
            conn.write_frame(&ZkipFrame::new(id2, 0, ZkipMessage::Done(sample_done(2))))
                .await
                .unwrap();
            conn.write_frame(&ZkipFrame::new(id1, 0, ZkipMessage::Done(sample_done(2))))
                .await
                .unwrap();
        });

        let handle = EngineHandle::connect_uds(&sock_path, None, Duration::from_secs(2))
            .await
            .expect("connect mux handle");

        let (id1, mut rx1) = handle.generate_stream(sample_add()).await.unwrap();
        let (id2, mut rx2) = handle.generate_stream(sample_add()).await.unwrap();

        // Both receive their first interleaved token before either finishes.
        let t1a = tokio::time::timeout(Duration::from_secs(2), rx1.recv())
            .await
            .expect("req1 first tok")
            .unwrap();
        let t2a = tokio::time::timeout(Duration::from_secs(2), rx2.recv())
            .await
            .expect("req2 first tok")
            .unwrap();
        assert!(matches!(t1a, EngineEvent::Tokens { tokens, .. } if tokens == [101]));
        assert!(matches!(t2a, EngineEvent::Tokens { tokens, .. } if tokens == [201]));

        // Ping succeeds concurrently while both streams are in flight.
        let pong = tokio::time::timeout(Duration::from_secs(2), handle.ping(b"mux-ok".to_vec()))
            .await
            .expect("pong timeout")
            .expect("pong ok");
        assert_eq!(pong, b"mux-ok");

        let t1b = rx1.recv().await.unwrap();
        let t2b = rx2.recv().await.unwrap();
        assert!(matches!(t1b, EngineEvent::Tokens { tokens, .. } if tokens == [102]));
        assert!(matches!(t2b, EngineEvent::Tokens { tokens, .. } if tokens == [202]));

        assert!(matches!(rx2.recv().await, Some(EngineEvent::Done(s)) if s.completion_tokens == 2));
        assert!(matches!(rx1.recv().await, Some(EngineEvent::Done(s)) if s.completion_tokens == 2));

        for req_id in [id1, id2] {
            let spans = handle
                .take_stream_timings(req_id, Duration::from_secs(2))
                .await
                .expect("spans recorded");
            let phases: Vec<StreamPhase> = spans.iter().map(|s| s.phase).collect();
            assert_eq!(
                phases,
                vec![
                    StreamPhase::IdleWait,
                    StreamPhase::Add,
                    StreamPhase::FirstToken,
                    StreamPhase::Done
                ]
            );
        }

        srv.await.unwrap();
        let _ = std::fs::remove_file(&sock_path);
    }

    #[tokio::test]
    async fn uds_eof_fails_all_concurrent_waiters_and_marks_dead() {
        let sock_path = format!("/dev/shm/zako_mux_eof_{}.sock", std::process::id());
        let server = ZkipServer::bind_path(&sock_path).expect("bind mock eof UDS");

        let srv = tokio::spawn(async move {
            let mut conn = server.accept().await.expect("accept client");
            conn.write_frame(&ZkipFrame::new(
                0,
                0,
                ZkipMessage::Ready(ReadyInfo {
                    max_slots: 2,
                    max_ctx: 8192,
                    caps_flags: 0,
                }),
            ))
            .await
            .unwrap();
            let _ = conn.read_frame().await.unwrap();
            let _ = conn.read_frame().await.unwrap();
            // Drop socket abruptly while both requests are in flight.
            drop(conn);
        });

        let handle = EngineHandle::connect_uds(&sock_path, None, Duration::from_secs(2))
            .await
            .expect("connect eof handle");
        let (_, mut rx1) = handle.generate_stream(sample_add()).await.unwrap();
        let (_, mut rx2) = handle.generate_stream(sample_add()).await.unwrap();

        let e1 = tokio::time::timeout(Duration::from_secs(2), rx1.recv())
            .await
            .expect("rx1 wakes on EOF");
        let e2 = tokio::time::timeout(Duration::from_secs(2), rx2.recv())
            .await
            .expect("rx2 wakes on EOF");
        assert!(matches!(e1, Some(EngineEvent::Error { .. })));
        assert!(matches!(e2, Some(EngineEvent::Error { .. })));
        assert!(!handle.is_alive());

        srv.await.unwrap();
        let _ = std::fs::remove_file(&sock_path);
    }

    #[test]
    fn validate_draft_len_enforces_per_engine_bounds() {
        let mut entry: ModelPoolEntry = serde_json::from_str(r#"{"model_id":"test"}"#).unwrap();
        entry.draft_len = Some(8);
        assert!(validate_draft_len(Path::new("/bin/zako-lamq14"), &entry).is_ok());
        assert!(validate_draft_len(Path::new("/bin/zako-core"), &entry).is_ok());
        assert!(validate_draft_len(Path::new("/bin/zako-gemma4"), &entry).is_ok());
        assert!(validate_draft_len(Path::new("/bin/zako-glimmer"), &entry).is_err());

        entry.draft_len = Some(6);
        assert!(validate_draft_len(Path::new("/bin/zako-lamq14"), &entry).is_err());
        assert!(validate_draft_len(Path::new("/bin/zako-core"), &entry).is_ok());

        entry.draft_len = Some(12);
        assert!(validate_draft_len(Path::new("/bin/zako-lamq14"), &entry).is_ok());
        assert!(validate_draft_len(Path::new("/bin/zako-core"), &entry).is_err());
        assert!(validate_draft_len(Path::new("/bin/zako-gemma4"), &entry).is_ok());

        entry.draft_len = Some(0);
        assert!(validate_draft_len(Path::new("/bin/zako-lamq14"), &entry).is_ok());
        assert!(validate_draft_len(Path::new("/bin/zako-glimmer"), &entry).is_ok());
    }

}
