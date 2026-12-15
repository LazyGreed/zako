"""RFC 6238 TOTP & pure-Python QR Code SVG generator (stdlib only)."""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import struct
import time
import urllib.parse

# ---------------------------------------------------------------------------
# RFC 6238 TOTP
# ---------------------------------------------------------------------------


def _normalize_base32(secret: str) -> bytes:
    cleaned = "".join(secret.split()).upper().rstrip("=")
    if not cleaned:
        raise ValueError("TOTP secret must not be empty")
    pad_len = (-len(cleaned)) % 8
    return base64.b32decode(cleaned + ("=" * pad_len), casefold=True)


def generate_totp_secret(nbytes: int = 20) -> str:
    """Generate a random Base32-encoded TOTP secret without '=' padding."""
    if nbytes <= 0:
        raise ValueError("nbytes must be positive")
    raw = secrets.token_bytes(nbytes)
    return base64.b32encode(raw).decode("ascii").rstrip("=")


def build_otpauth_uri(
    secret: str,
    account_name: str,
    issuer: str = "Zako",
) -> str:
    """Build a standard otpauth://totp/... provisioning URI."""
    cleaned_secret = "".join(secret.split()).upper().rstrip("=")
    if not cleaned_secret:
        raise ValueError("TOTP secret must not be empty")
    if issuer:
        label = f"{issuer}:{account_name}"
        params = {
            "secret": cleaned_secret,
            "issuer": issuer,
            "algorithm": "SHA1",
            "digits": "6",
            "period": "30",
        }
    else:
        label = account_name
        params = {
            "secret": cleaned_secret,
            "algorithm": "SHA1",
            "digits": "6",
            "period": "30",
        }
    encoded_label = urllib.parse.quote(label, safe=":@")
    query = urllib.parse.urlencode(params)
    return f"otpauth://totp/{encoded_label}?{query}"


def compute_totp_code(
    secret: str,
    for_time: float | None = None,
    period: int = 30,
    digits: int = 6,
) -> str:
    """Compute the RFC 6238 TOTP code (HMAC-SHA1) for the given timestamp."""
    if period <= 0:
        raise ValueError("period must be positive")
    if digits <= 0:
        raise ValueError("digits must be positive")
    key = _normalize_base32(secret)
    ts = time.time() if for_time is None else float(for_time)
    counter = int(ts // period)
    msg = struct.pack(">Q", counter)
    digest = hmac.new(key, msg, hashlib.sha1).digest()
    offset = digest[-1] & 0x0F
    binary = struct.unpack(">I", digest[offset : offset + 4])[0] & 0x7FFFFFFF
    return str(binary % (10**digits)).zfill(digits)


def verify_totp_code(
    secret: str,
    code: str,
    *,
    window: int = 1,
    period: int = 30,
    digits: int = 6,
    for_time: float | None = None,
) -> bool:
    """Verify a TOTP code in constant time across [-window, +window] steps."""
    if window < 0:
        raise ValueError("window must be non-negative")
    candidate = code.strip()
    if len(candidate) != digits or not candidate.isdigit():
        return False
    ts = time.time() if for_time is None else float(for_time)
    matched = False
    for offset in range(-window, window + 1):
        expected = compute_totp_code(
            secret,
            for_time=ts + (offset * period),
            period=period,
            digits=digits,
        )
        if hmac.compare_digest(candidate, expected):
            matched = True
    return matched


# ---------------------------------------------------------------------------
# Pure-Python QR Code Generator (Byte mode, ECC Level L, Versions 1..10)
# ---------------------------------------------------------------------------

# GF(256) with primitive polynomial 0x11D (x^8 + x^4 + x^3 + x^2 + 1)
_GF_EXP = [0] * 512
_GF_LOG = [0] * 256
_x = 1
for _i in range(255):
    _GF_EXP[_i] = _x
    _GF_LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= 0x11D
for _i in range(255, 512):
    _GF_EXP[_i] = _GF_EXP[_i - 255]


def _gf_mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return _GF_EXP[_GF_LOG[a] + _GF_LOG[b]]


def _rs_generator_poly(degree: int) -> list[int]:
    poly = [1]
    for i in range(degree):
        next_poly = [0] * (len(poly) + 1)
        root = _GF_EXP[i]
        for j, coeff in enumerate(poly):
            next_poly[j] ^= coeff
            next_poly[j + 1] ^= _gf_mul(coeff, root)
        poly = next_poly
    return poly


def _rs_encode(data: list[int], ec_count: int) -> list[int]:
    gen = _rs_generator_poly(ec_count)
    buf = list(data) + [0] * ec_count
    for i in range(len(data)):
        coef = buf[i]
        if coef != 0:
            for j in range(1, len(gen)):
                buf[i + j] ^= _gf_mul(gen[j], coef)
    return buf[len(data) :]


# Version specs for Error Correction Level L, Versions 1..10:
# (version, total_codewords, ec_per_block, group1_blocks, group1_data, group2_blocks, group2_data)
_QR_L_SPECS: tuple[tuple[int, int, int, int, int, int, int], ...] = (
    (1, 26, 7, 1, 19, 0, 0),
    (2, 44, 10, 1, 34, 0, 0),
    (3, 70, 15, 1, 55, 0, 0),
    (4, 100, 20, 1, 80, 0, 0),
    (5, 134, 26, 1, 108, 0, 0),
    (6, 172, 18, 2, 68, 0, 0),
    (7, 196, 20, 2, 78, 0, 0),
    (8, 242, 24, 2, 97, 0, 0),
    (9, 292, 30, 2, 116, 0, 0),
    (10, 346, 18, 2, 68, 2, 69),
)

_ALIGNMENT_COORDS: dict[int, tuple[int, ...]] = {
    1: (),
    2: (6, 18),
    3: (6, 22),
    4: (6, 26),
    5: (6, 30),
    6: (6, 34),
    7: (6, 22, 38),
    8: (6, 24, 42),
    9: (6, 26, 46),
    10: (6, 28, 50),
}


def _select_version(payload_len: int) -> tuple[int, int, int, int, int, int, int]:
    for spec in _QR_L_SPECS:
        ver, _, _, g1_b, g1_d, g2_b, g2_d = spec
        total_data = g1_b * g1_d + g2_b * g2_d
        cc_bytes = 1 if ver <= 9 else 2
        # 4-bit mode + cc_bits + 4-bit terminator -> 1 + cc_bytes overhead bytes
        max_bytes = total_data - (1 + cc_bytes)
        if payload_len <= max_bytes:
            return spec
    raise ValueError(
        f"Data too long ({payload_len} bytes) for QR Versions 1..10 (Level L, max 271 bytes)"
    )


def _encode_codewords(payload: bytes, spec: tuple[int, int, int, int, int, int, int]) -> list[int]:
    ver, _, ec_per_block, g1_b, g1_d, g2_b, g2_d = spec
    total_data = g1_b * g1_d + g2_b * g2_d
    cc_bits = 8 if ver <= 9 else 16

    bits: list[int] = []

    def _push(val: int, width: int) -> None:
        for shift in range(width - 1, -1, -1):
            bits.append((val >> shift) & 1)

    _push(0b0100, 4)  # Byte mode
    _push(len(payload), cc_bits)
    for b in payload:
        _push(b, 8)

    capacity_bits = total_data * 8
    term_len = min(4, capacity_bits - len(bits))
    _push(0, term_len)
    while len(bits) % 8 != 0:
        bits.append(0)

    data_bytes = [
        sum(bits[i + k] << (7 - k) for k in range(8))
        for i in range(0, len(bits), 8)
    ]
    pad_cycle = (0xEC, 0x11)
    pad_idx = 0
    while len(data_bytes) < total_data:
        data_bytes.append(pad_cycle[pad_idx % 2])
        pad_idx += 1

    # Split into blocks and compute Reed-Solomon EC
    data_blocks: list[list[int]] = []
    ec_blocks: list[list[int]] = []
    pos = 0
    for _ in range(g1_b):
        blk = data_bytes[pos : pos + g1_d]
        pos += g1_d
        data_blocks.append(blk)
        ec_blocks.append(_rs_encode(blk, ec_per_block))
    for _ in range(g2_b):
        blk = data_bytes[pos : pos + g2_d]
        pos += g2_d
        data_blocks.append(blk)
        ec_blocks.append(_rs_encode(blk, ec_per_block))

    # Interleave data codewords, then EC codewords
    interleaved: list[int] = []
    max_data_len = max(len(b) for b in data_blocks)
    for i in range(max_data_len):
        for blk in data_blocks:
            if i < len(blk):
                interleaved.append(blk[i])
    for i in range(ec_per_block):
        for blk in ec_blocks:
            interleaved.append(blk[i])
    return interleaved


def _build_base_matrix(version: int) -> tuple[list[list[int]], list[list[bool]]]:
    size = 17 + 4 * version
    grid = [[0] * size for _ in range(size)]
    reserved = [[False] * size for _ in range(size)]

    def _set_fn(r: int, c: int, val: int) -> None:
        if 0 <= r < size and 0 <= c < size:
            grid[r][c] = val
            reserved[r][c] = True

    # Finder patterns + 1-module white separators
    for top, left in ((0, 0), (0, size - 7), (size - 7, 0)):
        for dr in range(-1, 8):
            for dc in range(-1, 8):
                r, c = top + dr, left + dc
                if 0 <= r < size and 0 <= c < size:
                    if 0 <= dr <= 6 and 0 <= dc <= 6:
                        is_dark = (
                            dr in (0, 6)
                            or dc in (0, 6)
                            or (2 <= dr <= 4 and 2 <= dc <= 4)
                        )
                        _set_fn(r, c, 1 if is_dark else 0)
                    else:
                        _set_fn(r, c, 0)

    # Alignment patterns (V2+)
    coords = _ALIGNMENT_COORDS[version]
    for r_center in coords:
        for c_center in coords:
            if (
                (r_center < 9 and c_center < 9)
                or (r_center < 9 and c_center >= size - 8)
                or (r_center >= size - 8 and c_center < 9)
            ):
                continue
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    is_dark = abs(dr) == 2 or abs(dc) == 2 or (dr == 0 and dc == 0)
                    _set_fn(r_center + dr, c_center + dc, 1 if is_dark else 0)

    # Timing patterns
    for i in range(8, size - 8):
        bit = 1 if i % 2 == 0 else 0
        if not reserved[6][i]:
            _set_fn(6, i, bit)
        if not reserved[i][6]:
            _set_fn(i, 6, bit)

    # Dark module
    _set_fn(4 * version + 9, 8, 1)

    # Reserve format info areas
    for i in range(9):
        if i != 6:
            reserved[8][i] = True
            reserved[i][8] = True
    for i in range(8):
        reserved[8][size - 1 - i] = True
        if i < 7:
            reserved[size - 1 - i][8] = True

    # Version info (V7+)
    if version >= 7:
        rem = version
        for _ in range(12):
            rem <<= 1
        for i in range(17, 11, -1):
            if rem & (1 << i):
                rem ^= 0x1F25 << (i - 12)
        ver_bits = (version << 12) | rem
        for i in range(18):
            bit = (ver_bits >> i) & 1
            r = i // 3
            c = size - 11 + (i % 3)
            _set_fn(r, c, bit)
            _set_fn(c, r, bit)

    return grid, reserved


def _place_codewords(
    grid: list[list[int]],
    reserved: list[list[bool]],
    codewords: list[int],
) -> None:
    size = len(grid)
    bits: list[int] = []
    for cw in codewords:
        for shift in range(7, -1, -1):
            bits.append((cw >> shift) & 1)

    bit_idx = 0
    upward = True
    col = size - 1
    while col > 0:
        if col == 6:
            col -= 1
        rows = range(size - 1, -1, -1) if upward else range(size)
        for row in rows:
            for dc in (0, -1):
                c = col + dc
                if not reserved[row][c]:
                    if bit_idx < len(bits):
                        grid[row][c] = bits[bit_idx]
                        bit_idx += 1
                    else:
                        grid[row][c] = 0
        upward = not upward
        col -= 2


def _mask_bit(mask_id: int, r: int, c: int) -> bool:
    if mask_id == 0:
        return (r + c) % 2 == 0
    if mask_id == 1:
        return r % 2 == 0
    if mask_id == 2:
        return c % 3 == 0
    if mask_id == 3:
        return (r + c) % 3 == 0
    if mask_id == 4:
        return ((r // 2) + (c // 3)) % 2 == 0
    if mask_id == 5:
        return ((r * c) % 2) + ((r * c) % 3) == 0
    if mask_id == 6:
        return (((r * c) % 2) + ((r * c) % 3)) % 2 == 0
    return (((r + c) % 2) + ((r * c) % 3)) % 2 == 0


def _format_bits_level_l(mask_id: int) -> int:
    # EC Level L = 01
    data = (0b01 << 3) | mask_id
    rem = data << 10
    for i in range(14, 9, -1):
        if rem & (1 << i):
            rem ^= 0x537 << (i - 10)
    return ((data << 10) | rem) ^ 0x5412


def _apply_format_info(grid: list[list[int]], mask_id: int) -> None:
    size = len(grid)
    fmt = _format_bits_level_l(mask_id)
    for i in range(15):
        bit = (fmt >> i) & 1
        # Copy 1: around top-left finder
        if i < 6:
            grid[8][i] = bit
        elif i < 8:
            grid[8][i + 1] = bit
        elif i == 8:
            grid[7][8] = bit
        else:
            grid[14 - i][8] = bit

        # Copy 2: bottom-left & top-right
        if i < 8:
            grid[size - 1 - i][8] = bit
        else:
            grid[8][size - 15 + i] = bit


def _penalty_score(grid: list[list[int]]) -> int:
    size = len(grid)
    score = 0

    # Rule 1: 5+ consecutive same-color modules in row/col
    for line in grid:
        run_val = line[0]
        run_len = 1
        for val in line[1:]:
            if val == run_val:
                run_len += 1
            else:
                if run_len >= 5:
                    score += 3 + (run_len - 5)
                run_val = val
                run_len = 1
        if run_len >= 5:
            score += 3 + (run_len - 5)

    for c in range(size):
        run_val = grid[0][c]
        run_len = 1
        for r in range(1, size):
            val = grid[r][c]
            if val == run_val:
                run_len += 1
            else:
                if run_len >= 5:
                    score += 3 + (run_len - 5)
                run_val = val
                run_len = 1
        if run_len >= 5:
            score += 3 + (run_len - 5)

    # Rule 2: 2x2 blocks of same color
    for r in range(size - 1):
        row0 = grid[r]
        row1 = grid[r + 1]
        for c in range(size - 1):
            v = row0[c]
            if row0[c + 1] == v and row1[c] == v and row1[c + 1] == v:
                score += 3

    # Rule 3: 1:1:3:1:1:4 or 4:1:1:3:1:1 patterns
    p1 = (1, 0, 1, 1, 1, 0, 1, 0, 0, 0, 0)
    p2 = (0, 0, 0, 0, 1, 0, 1, 1, 1, 0, 1)
    for r in range(size):
        row = grid[r]
        for c in range(size - 10):
            seg = tuple(row[c : c + 11])
            if seg == p1 or seg == p2:
                score += 40
    for c in range(size):
        for r in range(size - 10):
            seg = tuple(grid[r + k][c] for k in range(11))
            if seg == p1 or seg == p2:
                score += 40

    # Rule 4: dark module proportion
    dark = sum(sum(row) for row in grid)
    total = size * size
    pct = (dark * 100) / total
    prev5 = int(pct // 5) * 5
    next5 = prev5 + 5
    score += min(abs(prev5 - 50) // 5, abs(next5 - 50) // 5) * 10

    return score


def _encode_qr_matrix(data: str) -> list[list[int]]:
    payload = data.encode("utf-8")
    spec = _select_version(len(payload))
    version = spec[0]
    codewords = _encode_codewords(payload, spec)
    base_grid, reserved = _build_base_matrix(version)
    _place_codewords(base_grid, reserved, codewords)

    size = len(base_grid)
    best_grid: list[list[int]] | None = None
    best_score = 1 << 60

    for mask_id in range(8):
        cand = [row[:] for row in base_grid]
        for r in range(size):
            for c in range(size):
                if not reserved[r][c] and _mask_bit(mask_id, r, c):
                    cand[r][c] ^= 1
        _apply_format_info(cand, mask_id)
        sc = _penalty_score(cand)
        if sc < best_score:
            best_score = sc
            best_grid = cand

    assert best_grid is not None
    return best_grid


def generate_qr_svg(data: str, *, box_size: int = 6, border: int = 2) -> str:
    """Render a QR code for `data` as a crisp standalone SVG string."""
    if box_size <= 0:
        raise ValueError("box_size must be positive")
    if border < 0:
        raise ValueError("border must be non-negative")
    matrix = _encode_qr_matrix(data)
    n = len(matrix)
    dim = (n + 2 * border) * box_size

    paths: list[str] = []
    for r, row in enumerate(matrix):
        y = (r + border) * box_size
        c = 0
        while c < n:
            if row[c]:
                start = c
                while c < n and row[c]:
                    c += 1
                x = (start + border) * box_size
                w = (c - start) * box_size
                paths.append(f"M{x} {y}h{w}v{box_size}h-{w}z")
            else:
                c += 1

    path_d = "".join(paths)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'viewBox="0 0 {dim} {dim}" width="{dim}" height="{dim}" '
        f'shape-rendering="crispEdges">'
        f'<rect width="100%" height="100%" fill="#ffffff"/>'
        f'<path d="{path_d}" fill="#000000"/>'
        f"</svg>"
    )


def generate_qr_svg_data_uri(
    data: str,
    *,
    box_size: int = 6,
    border: int = 2,
) -> str:
    """Return a base64-encoded data:image/svg+xml URI for `data`."""
    svg = generate_qr_svg(data, box_size=box_size, border=border)
    b64 = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{b64}"
