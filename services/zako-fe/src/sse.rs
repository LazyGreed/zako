use bytes::Bytes;
use hyper::body::{Body, Frame, Incoming, SizeHint};
use std::pin::Pin;
use std::task::{Context, Poll};

use crate::router::WorkerLease;

/// Zero-copy pass-through body that streams `Bytes` frames directly from upstream
/// to downstream without JSON re-parsing or GIL synchronization, while keeping the
/// `WorkerLease` alive until EOF or client disconnect.
pub struct SsePassThroughBody {
    inner: Incoming,
    lease: WorkerLease,
}

impl SsePassThroughBody {
    pub fn new(inner: Incoming, lease: WorkerLease) -> Self {
        Self { inner, lease }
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
        if let Poll::Ready(Some(Ok(ref frame))) = poll {
            if let Some(data) = frame.data_ref() {
                self.lease.record_chunk(data.len());
            }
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
