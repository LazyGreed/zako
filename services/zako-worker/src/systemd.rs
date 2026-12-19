//! Pure-Rust systemd `sd_notify` (`READY=1`, `WATCHDOG=1`, `STOPPING=1`) over `NOTIFY_SOCKET`.

use std::time::Duration;

#[cfg(unix)]
fn send_notify(state: &str) {
    use std::os::unix::net::UnixDatagram;

    let Ok(sock_path) = std::env::var("NOTIFY_SOCKET") else {
        return;
    };
    if sock_path.is_empty() {
        return;
    }
    let Ok(sock) = UnixDatagram::unbound() else {
        return;
    };
    let _ = sock.set_nonblocking(true);
    if let Some(abstract_name) = sock_path.strip_prefix('@') {
        #[cfg(target_os = "linux")]
        {
            use std::os::linux::net::SocketAddrExt;
            use std::os::unix::net::SocketAddr;
            if let Ok(addr) = SocketAddr::from_abstract_name(abstract_name.as_bytes()) {
                let _ = sock.send_to_addr(state.as_bytes(), &addr);
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = abstract_name;
        }
    } else if sock_path.starts_with('/') {
        let _ = sock.send_to(state.as_bytes(), &sock_path);
    }
}

#[cfg(not(unix))]
fn send_notify(_state: &str) {}

/// Notify systemd that the service has finished starting up and is ready.
pub fn notify_ready() {
    send_notify("READY=1");
}

/// Notify systemd that the service is beginning graceful shutdown.
pub fn notify_stopping() {
    send_notify("STOPPING=1");
}

/// Spawn a Tokio watchdog task pinging `WATCHDOG=1` every `WATCHDOG_USEC / 2` if enabled.
pub fn spawn_watchdog() -> Option<tokio::task::JoinHandle<()>> {
    let usec: u64 = std::env::var("WATCHDOG_USEC").ok()?.parse().ok()?;
    if usec == 0 {
        return None;
    }
    if let Ok(pid_str) = std::env::var("WATCHDOG_PID") {
        if let Ok(pid) = pid_str.parse::<u32>() {
            if pid != std::process::id() {
                return None;
            }
        }
    }
    let period = Duration::from_micros((usec / 2).max(1_000_000));
    Some(tokio::spawn(async move {
        let mut ticker = tokio::time::interval(period);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            ticker.tick().await;
            send_notify("WATCHDOG=1");
        }
    }))
}
