use bytes::Bytes;
use hyper::body::{Body, Frame, Incoming, SizeHint};
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use crate::router::WorkerLease;
use crate::server::FeMetrics;

pub const SSE_KEEPALIVE_FRAME: &[u8] = b": keep-alive\n\n";

/// Zero-copy pass-through body that streams `Bytes` frames directly from upstream
/// to downstream without JSON re-parsing or GIL synchronization, while keeping the
/// `WorkerLease` alive until EOF or client disconnect and emitting periodic SSE
/// `: keep-alive` comments so intermediate proxies do not drop idle streams.
pub struct SsePassThroughBody {
    inner: Incoming,
    lease: WorkerLease,
    metrics: Option<(Arc<FeMetrics>, Instant)>,
    ttft_recorded: bool,
    duration_recorded: bool,
    keepalive: Option<(Duration, Pin<Box<tokio::time::Sleep>>)>,
    /// Tracks consecutive trailing newlines (`\r` ignored) across forwarded chunks.
    /// Starts at 2 (clean SSE event boundary); keep-alives are emitted only when >= 2.
    trailing_newlines: u8,
}

pub(crate) fn advance_sse_boundary(mut trailing_newlines: u8, bytes: &[u8]) -> u8 {
    for &b in bytes {
        match b {
            b'\n' => trailing_newlines = trailing_newlines.saturating_add(1).min(2),
            b'\r' => {}
            _ => trailing_newlines = 0,
        }
    }
    trailing_newlines
}

impl SsePassThroughBody {
    pub fn new(inner: Incoming, lease: WorkerLease) -> Self {
        Self {
            inner,
            lease,
            metrics: None,
            ttft_recorded: false,
            duration_recorded: false,
            keepalive: None,
            trailing_newlines: 2,
        }
    }

    pub fn with_metrics(mut self, metrics: Arc<FeMetrics>, started_at: Instant) -> Self {
        self.metrics = Some((metrics, started_at));
        self
    }

    pub fn with_keepalive(mut self, interval: Option<Duration>) -> Self {
        self.keepalive = interval
            .filter(|d| !d.is_zero())
            .map(|d| (d, Box::pin(tokio::time::sleep(d))));
        self
    }

    fn record_duration(&mut self) {
        if !self.duration_recorded {
            self.duration_recorded = true;
            if let Some((ref m, started)) = self.metrics {
                m.observe_upstream_duration(started.elapsed());
            }
        }
    }
}

impl Drop for SsePassThroughBody {
    fn drop(&mut self) {
        self.record_duration();
    }
}

impl Body for SsePassThroughBody {
    type Data = Bytes;
    type Error = hyper::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        let poll = Pin::new(&mut self.inner).poll_frame(cx);
        match poll {
            Poll::Ready(Some(Ok(ref frame))) => {
                if let Some(data) = frame.data_ref() {
                    if !data.is_empty() && !self.ttft_recorded {
                        self.ttft_recorded = true;
                        if let Some((ref m, started)) = self.metrics {
                            m.observe_upstream_ttft(started.elapsed());
                        }
                    }
                    self.trailing_newlines = advance_sse_boundary(self.trailing_newlines, data);
                    self.lease.record_chunk(data.len());
                }
                if let Some((interval, ref mut sleep)) = self.keepalive {
                    sleep.as_mut().reset(tokio::time::Instant::now() + interval);
                }
                poll
            }
            Poll::Ready(Some(Err(_))) | Poll::Ready(None) => {
                self.record_duration();
                poll
            }
            Poll::Pending => {
                if let Some((interval, ref mut sleep)) = self.keepalive {
                    if sleep.as_mut().poll(cx).is_ready() {
                        sleep.as_mut().reset(tokio::time::Instant::now() + interval);
                        let _ = sleep.as_mut().poll(cx);
                        if self.trailing_newlines >= 2 {
                            return Poll::Ready(Some(Ok(Frame::data(Bytes::from_static(
                                SSE_KEEPALIVE_FRAME,
                            )))));
                        }
                    }
                }
                Poll::Pending
            }
        }
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        self.inner.size_hint()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sse_boundary_blocks_mid_frame_and_allows_event_boundary() {
        let mut st = 2u8;
        st = advance_sse_boundary(st, b"data: {\"delta\": ");
        assert!(st < 2, "mid-JSON chunk must not be treated as event boundary");
        st = advance_sse_boundary(st, b"\"hi\"}\n");
        assert!(st < 2, "single newline is not a complete SSE event boundary");
        st = advance_sse_boundary(st, b"\n");
        assert_eq!(st, 2, "blank line completes SSE event boundary");
        st = advance_sse_boundary(st, b"data: ok\r\n\r\n");
        assert_eq!(st, 2, "CRLFCRLF completes SSE event boundary");
    }
}
