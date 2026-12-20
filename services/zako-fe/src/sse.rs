use bytes::Bytes;
use hyper::body::{Body, Frame, Incoming, SizeHint};
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Instant;

use crate::router::WorkerLease;
use crate::server::FeMetrics;

/// Zero-copy pass-through body that streams `Bytes` frames directly from upstream
/// to downstream without JSON re-parsing or GIL synchronization, while keeping the
/// `WorkerLease` alive until EOF or client disconnect.
pub struct SsePassThroughBody {
    inner: Incoming,
    lease: WorkerLease,
    metrics: Option<(Arc<FeMetrics>, Instant)>,
    ttft_recorded: bool,
    duration_recorded: bool,
}

impl SsePassThroughBody {
    pub fn new(inner: Incoming, lease: WorkerLease) -> Self {
        Self {
            inner,
            lease,
            metrics: None,
            ttft_recorded: false,
            duration_recorded: false,
        }
    }

    pub fn with_metrics(mut self, metrics: Arc<FeMetrics>, started_at: Instant) -> Self {
        self.metrics = Some((metrics, started_at));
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
                    self.lease.record_chunk(data.len());
                }
            }
            Poll::Ready(Some(Err(_))) | Poll::Ready(None) => {
                self.record_duration();
            }
            Poll::Pending => {}
        }
        poll
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        self.inner.size_hint()
    }
}
