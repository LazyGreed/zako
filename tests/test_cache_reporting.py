"""GPU regression. Set ZAKO_TEST_CORE_CMD or ZAKO_TEST_LAMQ14_CMD to the
engine command with model arguments. The test supplies --ipc-uds.
"""
import os
import shlex
import socket
import struct
import subprocess
import tempfile
import time
import unittest


HEADER = struct.Struct("<4sHHQII")
ADD, READY, TOK, DONE = 0x01, 0x81, 0x82, 0x83


class CacheReporting(unittest.TestCase):
    def receive(self, stream, request_id, opcode):
        magic, version, op, rid, size, flags = HEADER.unpack(stream.read(HEADER.size))
        self.assertEqual((magic, version, rid, flags), (b"ZKIP", 1, request_id, 0))
        payload = stream.read(size)
        self.assertEqual(op, opcode, payload)
        return payload

    def generate(self, sock, stream, request_id, ids, expected_cached, count=1):
        # ZKIP v1 ADD, nospec sampling with a fixed seed.
        payload = struct.pack(
            "<I4fI3f4xQIHBBIHH", count, 0.8, 0.8, 0.95, 0, 40,
            0, 0, 1, 42, 0, 0, 0, 1, len(ids), 0, 0,
        )
        payload += struct.pack(f"<{len(ids)}I", *ids)
        sock.sendall(HEADER.pack(b"ZKIP", 1, ADD, request_id, len(payload), 0) + payload)
        token = self.receive(stream, request_id, TOK)
        done = self.receive(stream, request_id, DONE)
        self.assertEqual(struct.unpack_from("<II", done), (count, expected_cached))
        return token

    def check_engine(self, variable, restored):
        command = os.environ.get(variable)
        if not command:
            self.skipTest(f"set {variable} to run this GPU test")
        with tempfile.TemporaryDirectory() as directory, socket.socket(socket.AF_UNIX) as sock:
            path = os.path.join(directory, "engine.sock")
            args = shlex.split(command) + ["--ipc-uds", path]
            env = dict(os.environ, ZAKO_PREFIX_CACHE="1")
            core = variable == "ZAKO_TEST_CORE_CMD"
            if core:
                env.update(ZAKO_GDN_CHECKPOINT_INTERVAL="256", ZAKO_PREFIX_CACHE_SESSIONS="2",
                           ZAKO_PREFIX_CACHE_MB="256")
            proc = subprocess.Popen(args, env=env)
            try:
                sock.settimeout(180)
                deadline = time.monotonic() + 180
                while True:
                    try:
                        sock.connect(path)
                        break
                    except (FileNotFoundError, ConnectionRefusedError):
                        if proc.poll() is not None or time.monotonic() >= deadline:
                            raise
                        time.sleep(0.1)
                with sock.makefile("rb") as stream:
                    self.receive(stream, 0, READY)
                    ids = [9707, 1879] * 32 + [198]
                    count = 8 if core else 1
                    cold = self.generate(sock, stream, 1, ids, 0, count)
                    self.generate(sock, stream, 2, [13, 198], 0)
                    repeat = self.generate(sock, stream, 3, ids, restored, count)
                    if restored == len(ids):
                        self.assertEqual(repeat, cold)
                    extended = ids + [750, 9637]
                    extension = self.generate(sock, stream, 4, extended, 0 if core else restored, count)
                    self.generate(sock, stream, 5, [13, 198], 0)
                    if core:
                        shared = [13, 198] * 128
                        branch = shared + [750, 9637]
                        reference = self.generate(sock, stream, 6, branch, 0, count)
                        # Evict the exact entry, then rebuild the shared checkpoint via a sibling.
                        self.generate(sock, stream, 7, ids, 0)
                        self.generate(sock, stream, 8, shared + [198, 13], 0)
                        self.generate(sock, stream, 9, [13, 198], 0)
                        hit = self.generate(sock, stream, 10, branch, len(shared), count)
                        self.assertEqual(hit, reference)
                        # A checkpoint lacks logits, and changing total length invalidates its DFlash split.
                        self.generate(sock, stream, 11, branch + [13], 0)
                        self.generate(sock, stream, 12, shared, 0)
                        self.assertEqual(self.generate(sock, stream, 13, extended, 0, count), extension)
                sock.close()
                self.assertEqual(proc.wait(timeout=30), 0)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()

    def test_core(self):
        self.check_engine("ZAKO_TEST_CORE_CMD", 65)

    def test_lamq14(self):
        # LAMQ14 snapshots the first 64 tokens and recomputes the last token.
        self.check_engine("ZAKO_TEST_LAMQ14_CMD", 64)
