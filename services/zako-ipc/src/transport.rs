use std::io::{self, IoSlice};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

use bytes::BytesMut;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{UnixListener, UnixStream};

use crate::codec::{decode_frame, encode_payload, AddRequest, ZkipFrame, ZkipMessage};
use crate::frame::{ZkipError, ZkipHeader, ZKIP_HEADER_LEN};

/// Write header + payload in O(1) syscalls via `writev` (`write_vectored`),
/// handling partial writes cleanly.
async fn write_vectored_all(
    stream: &mut UnixStream,
    header: &[u8; ZKIP_HEADER_LEN],
    payload: &[u8],
) -> io::Result<()> {
    let mut hdr_off = 0usize;
    let mut pay_off = 0usize;
    let total = ZKIP_HEADER_LEN + payload.len();
    let mut written_total = 0usize;

    while written_total < total {
        let n = if hdr_off < ZKIP_HEADER_LEN && pay_off < payload.len() {
            let bufs = [
                IoSlice::new(&header[hdr_off..]),
                IoSlice::new(&payload[pay_off..]),
            ];
            stream.write_vectored(&bufs).await?
        } else if hdr_off < ZKIP_HEADER_LEN {
            stream.write(&header[hdr_off..]).await?
        } else {
            stream.write(&payload[pay_off..]).await?
        };
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "unix stream closed during writev",
            ));
        }
        written_total += n;
        let hdr_rem = ZKIP_HEADER_LEN - hdr_off;
        if n <= hdr_rem {
            hdr_off += n;
        } else {
            hdr_off = ZKIP_HEADER_LEN;
            pay_off += n - hdr_rem;
        }
    }
    Ok(())
}

/// Framed async Unix Domain Socket connection with reusable I/O buffers.
pub struct ZkipConn {
    stream: UnixStream,
    read_buf: Vec<u8>,
    write_buf: BytesMut,
}

impl ZkipConn {
    pub fn new(stream: UnixStream) -> Self {
        Self {
            stream,
            read_buf: Vec::with_capacity(4096),
            write_buf: BytesMut::with_capacity(4096),
        }
    }

    /// O(1) framing read: `read_exact(24)` + validate header/cap + `read_exact(payload_len)`.
    pub async fn read_frame(&mut self) -> Result<ZkipFrame, ZkipError> {
        let mut hdr_buf = [0u8; ZKIP_HEADER_LEN];
        self.stream.read_exact(&mut hdr_buf).await?;
        let header = ZkipHeader::from_bytes(&hdr_buf)?;
        let n = header.payload_len as usize;
        if self.read_buf.len() < n {
            self.read_buf.resize(n, 0);
        }
        if n > 0 {
            self.stream.read_exact(&mut self.read_buf[..n]).await?;
        }
        decode_frame(&header, &self.read_buf[..n])
    }

    /// O(1) framing write: encode payload into reusable buffer, then single `writev`
    /// of 24-byte header + payload.
    pub async fn write_frame(&mut self, frame: &ZkipFrame) -> Result<(), ZkipError> {
        let header = encode_payload(frame.req_id, frame.flags, &frame.message, &mut self.write_buf)?;
        let hdr_bytes = header.to_bytes();
        write_vectored_all(&mut self.stream, &hdr_bytes, &self.write_buf).await?;
        Ok(())
    }

    pub fn into_inner(self) -> UnixStream {
        self.stream
    }
}

/// Worker-side UDS listener bound at `/dev/shm/zako_ipc_<pid>_<slot>.sock` (`0600`).
/// Automatically unlinks the socket path on `Drop`.
pub struct ZkipServer {
    listener: UnixListener,
    path: PathBuf,
}

impl ZkipServer {
    pub fn default_socket_path(slot: u32) -> PathBuf {
        PathBuf::from(format!("/dev/shm/zako_ipc_{}_{}.sock", std::process::id(), slot))
    }

    pub fn bind_slot(slot: u32) -> Result<Self, ZkipError> {
        Self::bind_path(Self::default_socket_path(slot))
    }

    pub fn bind_path(path: impl Into<PathBuf>) -> Result<Self, ZkipError> {
        let path = path.into();
        if path.exists() {
            let _ = std::fs::remove_file(&path);
        }
        let listener = UnixListener::bind(&path)?;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600))?;
        Ok(Self { listener, path })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub async fn accept(&self) -> Result<ZkipConn, ZkipError> {
        let (stream, _) = self.listener.accept().await?;
        Ok(ZkipConn::new(stream))
    }
}

impl Drop for ZkipServer {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Async UDS client connecting to a `ZkipServer`.
pub struct ZkipClient {
    conn: ZkipConn,
}

impl ZkipClient {
    pub async fn connect(path: impl AsRef<Path>) -> Result<Self, ZkipError> {
        let stream = UnixStream::connect(path).await?;
        Ok(Self {
            conn: ZkipConn::new(stream),
        })
    }

    pub async fn read_frame(&mut self) -> Result<ZkipFrame, ZkipError> {
        self.conn.read_frame().await
    }

    pub async fn write_frame(&mut self, frame: &ZkipFrame) -> Result<(), ZkipError> {
        self.conn.write_frame(frame).await
    }

    pub async fn send_add(
        &mut self,
        req_id: u64,
        flags: u32,
        req: AddRequest,
    ) -> Result<(), ZkipError> {
        self.write_frame(&ZkipFrame::new(req_id, flags, ZkipMessage::Add(req)))
            .await
    }

    pub async fn send_cancel(&mut self, req_id: u64) -> Result<(), ZkipError> {
        self.write_frame(&ZkipFrame::new(req_id, 0, ZkipMessage::Cancel))
            .await
    }

    pub async fn send_ping(&mut self, req_id: u64, payload: Vec<u8>) -> Result<(), ZkipError> {
        self.write_frame(&ZkipFrame::new(req_id, 0, ZkipMessage::Ping(payload)))
            .await
    }

    pub async fn send_quit(&mut self, req_id: u64) -> Result<(), ZkipError> {
        self.write_frame(&ZkipFrame::new(req_id, 0, ZkipMessage::Quit))
            .await
    }

    pub async fn send_park(&mut self, req_id: u64) -> Result<(), ZkipError> {
        self.write_frame(&ZkipFrame::new(req_id, 0, ZkipMessage::Park))
            .await
    }

    pub async fn send_resume(&mut self, req_id: u64) -> Result<(), ZkipError> {
        self.write_frame(&ZkipFrame::new(req_id, 0, ZkipMessage::Resume))
            .await
    }
}
