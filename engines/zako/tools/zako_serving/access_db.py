"""Thread-local SQLite connection pool and schema/settings persistence for access control."""
from __future__ import annotations

import contextlib
import json
import os
import pathlib
import secrets
import sqlite3
import threading
import time
from typing import Any, Iterator, Mapping

from .access_types import (
    DEFAULT_ADMIN_PASSWORD,
    _FALSY_ENV,
    _LEGACY_DEFAULT_ADMIN_PASSWORDS,
    _SESSION_SECRET_KEY,
    _SETTINGS_ALL_FIELDS,
    _SETTINGS_BOOL_FIELDS,
    _SETTINGS_INT_FIELDS,
    _TRUTHY_ENV,
    AccessControlError,
    GlobalSettings,
    _generate_raw_key,
    _hash_api_key,
    _hash_password,
    _is_default_admin_password,
    _make_key_prefix,
    _validate_bool,
    _validate_positive_int,
    _verify_password,
)
from .model_configs import DEFAULT_MODEL_PRESETS, calculate_model_resources


class SQLitePool:
    """Thread-local SQLite connection pool with WAL concurrent reads and a write lock.

    File-backed databases allocate one connection per thread (configured with
    WAL journal mode, synchronous=NORMAL, busy_timeout=5000, foreign_keys=ON,
    temp_store=MEMORY) so concurrent handler threads perform lock-free reads
    while mutating transactions serialize on a lightweight reentrant write lock.

    ``:memory:`` databases use a single shared connection serialized via the
    write lock for both reads and writes.
    """

    def __init__(self, db_path: str | pathlib.Path | None = None) -> None:
        self._write_lock = threading.RLock()
        self._pool_lock = threading.Lock()
        self._local = threading.local()
        self._conns: set[sqlite3.Connection] = set()
        self._shared_conn: sqlite3.Connection | None = None
        self._closed = False

        if db_path is None:
            resolved = pathlib.Path.home() / ".config" / "zako" / "access.db"
            self._is_memory = False
            self._db_target = str(resolved)
        elif str(db_path) == ":memory:":
            self._is_memory = True
            self._db_target = ":memory:"
        else:
            resolved = pathlib.Path(db_path).expanduser()
            self._is_memory = False
            self._db_target = str(resolved)

        if not self._is_memory:
            db_file = pathlib.Path(self._db_target)
            parent = db_file.parent
            parent_existed = parent.exists()
            parent.mkdir(parents=True, exist_ok=True)
            if not parent_existed:
                try:
                    os.chmod(parent, 0o700)
                except OSError:
                    pass
            # SQLite derives WAL/SHM mode from the database; create it privately before opening.
            fd = os.open(
                self._db_target,
                os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0),
                0o600,
            )
            try:
                os.fchmod(fd, 0o600)
            finally:
                os.close(fd)
            for suffix in ("-wal", "-shm"):
                sidecar = pathlib.Path(self._db_target + suffix)
                if sidecar.exists():
                    os.chmod(sidecar, 0o600)

        # Open and configure the initial connection.
        if self._is_memory:
            self._shared_conn = self._open_connection(initial=True)
        else:
            self._local.conn = self._open_connection(initial=True)

    @property
    def is_memory(self) -> bool:
        return self._is_memory

    @property
    def db_target(self) -> str:
        return self._db_target

    @property
    def write_lock(self) -> threading.RLock:
        return self._write_lock

    def _open_connection(self, *, initial: bool = False) -> sqlite3.Connection:
        conn = sqlite3.connect(
            self._db_target,
            check_same_thread=False,
            timeout=30.0,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA temp_store = MEMORY")
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 5000")
        if not self._is_memory:
            if initial:
                conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
        with self._pool_lock:
            if self._closed:
                conn.close()
                raise sqlite3.ProgrammingError("Cannot operate on a closed database.")
            self._conns.add(conn)
        return conn

    @property
    def conn(self) -> sqlite3.Connection:
        if self._closed:
            raise sqlite3.ProgrammingError("Cannot operate on a closed database.")
        if self._is_memory:
            assert self._shared_conn is not None
            return self._shared_conn
        c: sqlite3.Connection | None = getattr(self._local, "conn", None)
        if c is None:
            c = self._open_connection(initial=False)
            self._local.conn = c
        return c

    @contextlib.contextmanager
    def read_conn(self) -> Iterator[sqlite3.Connection]:
        """Yield a connection for read queries (lock-free on WAL file DBs)."""
        if self._is_memory:
            with self._write_lock:
                yield self.conn
        else:
            yield self.conn

    @contextlib.contextmanager
    def write_conn(self) -> Iterator[sqlite3.Connection]:
        """Yield a connection serialized under the lightweight write lock."""
        with self._write_lock:
            yield self.conn

    def close(self) -> None:
        """Close all tracked thread-local (or shared :memory:) SQLite connections."""
        with self._write_lock:
            with self._pool_lock:
                if self._closed:
                    return
                self._closed = True
                conns = list(self._conns)
                self._conns.clear()
                self._shared_conn = None
                self._local = threading.local()
            for c in conns:
                try:
                    c.close()
                except sqlite3.Error:
                    pass


class AccessDBMixin:
    """Database schema initialization, bootstrap admin, and global settings."""

    def _init_db(self) -> None:
        self._conn.execute("PRAGMA foreign_keys = ON")
        if not self._is_memory:
            self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.execute("PRAGMA synchronous = NORMAL")

        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                username TEXT NOT NULL UNIQUE,
                role TEXT NOT NULL DEFAULT 'user',
                enabled INTEGER NOT NULL DEFAULT 1,
                max_ctx INTEGER,
                max_tokens INTEGER,
                max_rpm INTEGER,
                max_concurrent INTEGER,
                allowed_models TEXT NOT NULL DEFAULT '["*"]',
                total_requests INTEGER NOT NULL DEFAULT 0,
                total_prompt_tokens INTEGER NOT NULL DEFAULT 0,
                total_completion_tokens INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL,
                last_seen_at REAL
            );

            CREATE TABLE IF NOT EXISTS api_keys (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                name TEXT NOT NULL DEFAULT 'default',
                key_hash TEXT NOT NULL UNIQUE,
                key_prefix TEXT NOT NULL,
                enabled INTEGER NOT NULL DEFAULT 1,
                created_at REAL NOT NULL,
                expires_at REAL,
                last_used_at REAL,
                total_requests INTEGER NOT NULL DEFAULT 0,
                policy_json TEXT
            );

            CREATE TABLE IF NOT EXISTS usage_by_model (
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                model TEXT NOT NULL,
                total_requests INTEGER NOT NULL DEFAULT 0,
                total_prompt_tokens INTEGER NOT NULL DEFAULT 0,
                total_completion_tokens INTEGER NOT NULL DEFAULT 0,
                total_errors INTEGER NOT NULL DEFAULT 0,
                total_latency_ms REAL NOT NULL DEFAULT 0.0,
                max_latency_ms REAL NOT NULL DEFAULT 0.0,
                last_used_at REAL,
                PRIMARY KEY (user_id, model)
            );

            CREATE INDEX IF NOT EXISTS idx_api_keys_user_id ON api_keys(user_id);
            CREATE INDEX IF NOT EXISTS idx_api_keys_key_hash ON api_keys(key_hash);
            CREATE INDEX IF NOT EXISTS idx_usage_by_model_user_id ON usage_by_model(user_id);

            CREATE TABLE IF NOT EXISTS model_configs (
                model_id TEXT PRIMARY KEY,
                display_name TEXT NOT NULL,
                track TEXT NOT NULL DEFAULT 'auto',
                quant TEXT NOT NULL DEFAULT 'q4_k_xl',
                tier TEXT NOT NULL DEFAULT 'auto',
                max_ctx INTEGER NOT NULL DEFAULT 32768,
                max_tokens INTEGER NOT NULL DEFAULT 32768,
                max_slots INTEGER NOT NULL DEFAULT 1,
                kv_mode TEXT NOT NULL DEFAULT 'int8',
                weights_gib REAL NOT NULL DEFAULT 18.0,
                num_layers INTEGER NOT NULL DEFAULT 40,
                num_kv_heads INTEGER NOT NULL DEFAULT 4,
                head_dim INTEGER NOT NULL DEFAULT 256,
                dflash_gib REAL NOT NULL DEFAULT 0.45,
                runtime_overhead_gib REAL NOT NULL DEFAULT 1.2,
                rpm_limit INTEGER,
                tpm_limit INTEGER,
                enabled INTEGER NOT NULL DEFAULT 1,
                keep_hot INTEGER NOT NULL DEFAULT 0,
                idle_timeout_sec INTEGER NOT NULL DEFAULT 300,
                notes TEXT NOT NULL DEFAULT '',
                updated_at REAL NOT NULL
            );
            """
        )

        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                expires_at INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS sessions_user_idx ON sessions(user_id);
            CREATE INDEX IF NOT EXISTS sessions_expiry_idx ON sessions(expires_at);
        """)

        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS operator_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL NOT NULL,
                actor_id TEXT NOT NULL,
                actor_name TEXT NOT NULL,
                method TEXT NOT NULL,
                route TEXT NOT NULL,
                status INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS node_policies (
                node_name TEXT PRIMARY KEY,
                hold INTEGER NOT NULL DEFAULT 0,
                weight REAL,
                concurrency_cap INTEGER,
                max_memory_gib REAL,
                url TEXT,
                tier TEXT,
                max_ctx INTEGER,
                max_concurrent INTEGER,
                draining INTEGER,
                updated_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS audit_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL NOT NULL,
                event_type TEXT NOT NULL,
                actor_id TEXT NOT NULL DEFAULT '',
                actor_name TEXT NOT NULL DEFAULT '',
                target_type TEXT NOT NULL DEFAULT '',
                target_id TEXT NOT NULL DEFAULT '',
                details TEXT NOT NULL DEFAULT '{}'
            );
            CREATE INDEX IF NOT EXISTS audit_events_type_idx ON audit_events(event_type);
            CREATE TABLE IF NOT EXISTS routing_groups (
                name TEXT PRIMARY KEY,
                members_json TEXT NOT NULL,
                strategy TEXT NOT NULL DEFAULT 'priority',
                description TEXT NOT NULL DEFAULT '',
                updated_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS warm_schedules (
                node_name TEXT NOT NULL,
                model_id TEXT NOT NULL,
                enabled INTEGER NOT NULL DEFAULT 1,
                timezone TEXT NOT NULL DEFAULT '+07:00',
                days_json TEXT NOT NULL DEFAULT '["mon","tue","wed","thu","fri","sat","sun"]',
                warm_start TEXT NOT NULL DEFAULT '08:00',
                warm_end TEXT NOT NULL DEFAULT '23:00',
                cold_idle_timeout_sec INTEGER NOT NULL DEFAULT 300,
                unload_on_cold INTEGER NOT NULL DEFAULT 0,
                updated_at REAL NOT NULL,
                PRIMARY KEY (node_name, model_id)
            );
        """)

        np_cols = {r[1] for r in self._conn.execute("PRAGMA table_info(node_policies)").fetchall()}
        for col_name, col_def in (
            ("max_memory_gib", "REAL"),
            ("url", "TEXT"),
            ("tier", "TEXT"),
            ("max_ctx", "INTEGER"),
            ("max_concurrent", "INTEGER"),
            ("draining", "INTEGER"),
        ):
            if col_name not in np_cols:
                self._conn.execute(f"ALTER TABLE node_policies ADD COLUMN {col_name} {col_def}")

        # Safe additive schema migrations for existing SQLite WAL databases.
        user_cols = {r[1] for r in self._conn.execute("PRAGMA table_info(users)").fetchall()}
        for col_name, col_def in (
            ("email", "TEXT"),
            ("password_hash", "TEXT"),
            ("must_change_password", "INTEGER NOT NULL DEFAULT 0"),
            ("total_errors", "INTEGER NOT NULL DEFAULT 0"),
            ("total_latency_ms", "REAL NOT NULL DEFAULT 0.0"),
            ("max_latency_ms", "REAL NOT NULL DEFAULT 0.0"),
            ("totp_secret", "TEXT"),
            ("totp_enabled", "INTEGER NOT NULL DEFAULT 0"),
            ("totp_pending_secret", "TEXT"),
            ("totp_last_step", "INTEGER NOT NULL DEFAULT -1"),
        ):
            if col_name not in user_cols:
                self._conn.execute(f"ALTER TABLE users ADD COLUMN {col_name} {col_def}")
        self._conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_users_email_unique ON users(email) WHERE email IS NOT NULL"
        )


        key_cols = {r[1] for r in self._conn.execute("PRAGMA table_info(api_keys)").fetchall()}
        for col_name, col_def in (
            ("total_prompt_tokens", "INTEGER NOT NULL DEFAULT 0"),
            ("total_completion_tokens", "INTEGER NOT NULL DEFAULT 0"),
            ("total_errors", "INTEGER NOT NULL DEFAULT 0"),
            ("total_latency_ms", "REAL NOT NULL DEFAULT 0.0"),
            ("max_latency_ms", "REAL NOT NULL DEFAULT 0.0"),
            ("policy_json", "TEXT"),
        ):
            if col_name not in key_cols:
                self._conn.execute(f"ALTER TABLE api_keys ADD COLUMN {col_name} {col_def}")

        sec_row = self._conn.execute(
            "SELECT value FROM settings WHERE key = ?", (_SESSION_SECRET_KEY,)
        ).fetchone()
        if sec_row is None or not sec_row["value"]:
            env_sec = (os.environ.get("ZAKO_SESSION_SECRET") or "").strip()
            sec_hex = env_sec if env_sec else secrets.token_hex(32)
            self._conn.execute(
                "INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)",
                (_SESSION_SECRET_KEY, sec_hex),
            )
            self._session_secret = sec_hex.encode("utf-8")
        else:
            self._session_secret = str(sec_row["value"]).encode("utf-8")

        # Ensure default settings keys exist without overwriting existing values.
        defaults = GlobalSettings().to_dict()
        for key, value in defaults.items():
            self._conn.execute(
                "INSERT OR IGNORE INTO settings (key, value) VALUES (?, ?)",
                (key, json.dumps(value)),
            )

        # Seed default model configs only if the table is empty.
        mc_cols = {r[1] for r in self._conn.execute("PRAGMA table_info(model_configs)").fetchall()}
        for col_name, col_def in (
            ("keep_hot", "INTEGER NOT NULL DEFAULT 0"),
            ("idle_timeout_sec", "INTEGER NOT NULL DEFAULT 300"),
        ):
            if col_name not in mc_cols:
                self._conn.execute(f"ALTER TABLE model_configs ADD COLUMN {col_name} {col_def}")

        mc_count = int(self._conn.execute("SELECT COUNT(*) FROM model_configs").fetchone()[0])
        if mc_count == 0:
            now_ts = time.time()
            presets_iter = (
                DEFAULT_MODEL_PRESETS.values()
                if isinstance(DEFAULT_MODEL_PRESETS, Mapping)
                else DEFAULT_MODEL_PRESETS
            )
            for preset in presets_iter:
                self._conn.execute(
                    """
                    INSERT OR IGNORE INTO model_configs (
                        model_id, display_name, track, quant, tier,
                        max_ctx, max_tokens, max_slots, kv_mode,
                        weights_gib, num_layers, num_kv_heads, head_dim,
                        dflash_gib, runtime_overhead_gib, rpm_limit, tpm_limit,
                        enabled, keep_hot, idle_timeout_sec, notes, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        preset["model_id"],
                        preset.get("display_name", preset["model_id"]),
                        preset.get("track", "auto"),
                        preset.get("quant", "q4_k_xl"),
                        preset.get("tier", "auto"),
                        int(preset.get("max_ctx", 32768)),
                        int(preset.get("max_tokens", 32768)),
                        int(preset.get("max_slots", 1)),
                        preset.get("kv_mode", "int8"),
                        float(preset.get("weights_gib", 18.0)),
                        int(preset.get("num_layers", 40)),
                        int(preset.get("num_kv_heads", 4)),
                        int(preset.get("head_dim", 256)),
                        float(preset.get("dflash_gib", 0.45)),
                        float(preset.get("runtime_overhead_gib", 1.2)),
                        preset.get("rpm_limit"),
                        preset.get("tpm_limit"),
                        1 if preset.get("enabled", True) else 0,
                        1 if preset.get("keep_hot", False) else 0,
                        int(preset.get("idle_timeout_sec", 300)),
                        str(preset.get("notes", "")),
                        float(preset.get("updated_at", now_ts)),
                    ),
                )
        self._conn.commit()

    def _apply_init_auth_override(self, require_auth: bool | None) -> None:
        if require_auth is not None:
            self._set_setting_value("auth_enabled", bool(require_auth))
            return
        env_val = os.environ.get("ZAKO_AUTH_ENABLED")
        if env_val is not None:
            normalized = env_val.strip().lower()
            if normalized in _TRUTHY_ENV:
                self._set_setting_value("auth_enabled", True)
            elif normalized in _FALSY_ENV:
                self._set_setting_value("auth_enabled", False)

    def _set_setting_value(self, key: str, value: Any) -> None:
        self._conn.execute(
            "INSERT INTO settings (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, json.dumps(value)),
        )
        self._conn.commit()

    def _bootstrap_admin(self, bootstrap_admin_key: str | None) -> None:
        env_pw = (os.environ.get("ZAKO_ADMIN_PASSWORD") or "").strip()
        raw_key = (bootstrap_admin_key or os.environ.get("ZAKO_ADMIN_KEY") or "").strip()
        admin_pw = env_pw or DEFAULT_ADMIN_PASSWORD
        must_change = 0 if env_pw else 1
        row = self._conn.execute(
            """
            SELECT id, username, role, password_hash, must_change_password
            FROM users
            WHERE role IN ('super_admin', 'admin')
            ORDER BY
                CASE WHEN role = 'super_admin' THEN 0 ELSE 1 END,
                CASE WHEN LOWER(username) = 'admin' THEN 0 ELSE 1 END,
                created_at ASC,
                id ASC
            LIMIT 1
            """
        ).fetchone()
        if row is not None:
            updates: dict[str, Any] = {}
            if row["role"] != "super_admin":
                updates["role"] = "super_admin"
            pw_hash = row["password_hash"]
            if not pw_hash:
                updates["password_hash"] = _hash_password(admin_pw)
                updates["must_change_password"] = must_change
            elif _is_default_admin_password(pw_hash):
                if env_pw:
                    if not _verify_password(env_pw, pw_hash) or bool(row["must_change_password"]):
                        updates["password_hash"] = _hash_password(env_pw)
                        updates["must_change_password"] = 0
                elif not bool(row["must_change_password"]):
                    updates["must_change_password"] = 1
            if updates:
                set_clause = ", ".join(f"{col} = ?" for col in updates)
                self._conn.execute(
                    f"UPDATE users SET {set_clause} WHERE id = ?",
                    (*updates.values(), row["id"]),
                )
                self._conn.commit()
            self.bootstrap_admin_key = None
            return

        now = time.time()
        user_id = f"usr_{secrets.token_hex(8)}"
        self._conn.execute(
            """
            INSERT INTO users (
                id, username, email, password_hash, must_change_password,
                role, enabled, max_ctx, max_tokens, max_rpm,
                max_concurrent, allowed_models, total_requests,
                total_prompt_tokens, total_completion_tokens, created_at, last_seen_at
            ) VALUES (?, 'admin', 'admin@local', ?, ?, 'super_admin', 1, NULL, NULL, NULL, NULL, '["*"]', 0, 0, 0, ?, NULL)
            """,
            (user_id, _hash_password(admin_pw), must_change, now),
        )

        if raw_key:
            key_id = f"key_{secrets.token_hex(8)}"
            self._conn.execute(
                """
                INSERT INTO api_keys (
                    id, user_id, name, key_hash, key_prefix, enabled,
                    created_at, expires_at, last_used_at, total_requests
                ) VALUES (?, ?, 'bootstrap-admin', ?, ?, 1, ?, NULL, NULL, 0)
                """,
                (key_id, user_id, _hash_api_key(raw_key), _make_key_prefix(raw_key), now),
            )
            self.bootstrap_admin_key = raw_key
        else:
            self.bootstrap_admin_key = None
        self._conn.commit()

    def _load_settings(self) -> GlobalSettings:
        rows = self._conn.execute("SELECT key, value FROM settings").fetchall()
        data = GlobalSettings().to_dict()
        for row in rows:
            key = row["key"]
            if key in data:
                try:
                    data[key] = json.loads(row["value"])
                except json.JSONDecodeError:
                    pass
        return GlobalSettings(**data)

    def is_auth_enabled(self) -> bool:
        with self._db.read_conn():
            return self._load_settings().auth_enabled

    def get_settings(self) -> dict[str, Any]:
        with self._db.read_conn():
            return self._load_settings().to_dict()

    def update_settings(self, patch: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(patch, dict):
            raise AccessControlError(
                "Settings patch must be a JSON object",
                http_status=400,
                error_code="invalid_request",
            )
        unknown = set(patch.keys()) - _SETTINGS_ALL_FIELDS
        if unknown:
            raise AccessControlError(
                f"Unknown setting field(s): {', '.join(sorted(unknown))}",
                http_status=400,
                error_code="invalid_request",
            )

        validated: dict[str, Any] = {}
        for key, value in patch.items():
            if key in _SETTINGS_BOOL_FIELDS:
                validated[key] = _validate_bool(key, value)
            else:
                validated[key] = _validate_positive_int(key, value)

        with self._db.write_conn():
            for key, value in validated.items():
                self._conn.execute(
                    "INSERT INTO settings (key, value) VALUES (?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (key, json.dumps(value)),
                )
            self._record_audit_locked(
                "settings.updated",
                target_type="settings",
                details=validated,
            )
            self._conn.commit()
            return self._load_settings().to_dict()
