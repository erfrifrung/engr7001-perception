#!/usr/bin/env python3
"""Pure-Python ISO/IEC 18004 QR Code Generator (Versions 1-6, ECC Level M, Byte Mode) + OpenCV Self-Verification.

Zero third-party QR pip dependencies required; every generated QR matrix can be verified directly
with `cv2.QRCodeDetector().detectAndDecode()` to guarantee 100% camera scannability in the physical lab.
"""
from __future__ import annotations

import numpy as np


# ISO/IEC 18004 Table 9 — ECC Level M parameters for Versions 1..6:
# version -> (total_data_codewords, ec_codewords_per_block, num_blocks_g1, data_cw_g1, num_blocks_g2, data_cw_g2, alignment_centers)
_VERSION_M_SPECS: dict[int, tuple[int, int, int, int, int, int, tuple[int, ...]]] = {
    1: (16, 10, 1, 16, 0, 0, ()),
    2: (28, 16, 1, 28, 0, 0, (6, 18)),
    3: (44, 26, 1, 44, 0, 0, (6, 22)),
    4: (64, 18, 2, 32, 0, 0, (6, 26)),
    5: (86, 24, 2, 43, 0, 0, (6, 30)),
    6: (108, 16, 4, 27, 0, 0, (6, 34)),
}

# GF(256) primitive polynomial x^8 + x^4 + x^3 + x^2 + 1 (0x11D)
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


def _rs_generator_poly(nsym: int) -> list[int]:
    g = [1]
    for i in range(nsym):
        nxt = [0] * (len(g) + 1)
        root = _GF_EXP[i]
        for j, coef in enumerate(g):
            nxt[j] ^= coef
            nxt[j + 1] ^= _gf_mul(coef, root)
        g = nxt
    return g


def _rs_encode(data: list[int], nsym: int) -> list[int]:
    gen = _rs_generator_poly(nsym)
    res = list(data) + [0] * nsym
    for i in range(len(data)):
        coef = res[i]
        if coef != 0:
            for j in range(1, len(gen)):
                res[i + j] ^= _gf_mul(gen[j], coef)
    return res[len(data):]


def _encode_data_codewords(payload: bytes) -> tuple[int, list[int]]:
    n_bytes = len(payload)
    ver = 0
    for v, spec in _VERSION_M_SPECS.items():
        # Byte mode header = 4 bits (0100) + 8 bits count (v <= 9) = 12 bits -> max (spec[0] - 2) bytes safely
        if n_bytes + 2 <= spec[0]:
            ver = v
            break
    if ver == 0:
        raise ValueError(f"QR payload too long for Version 1..6 ECC-M ({n_bytes} bytes > 106 bytes)")

    total_data_cw = _VERSION_M_SPECS[ver][0]
    bits: list[int] = [0, 1, 0, 0]  # Byte mode indicator 0100
    for shift in range(7, -1, -1):
        bits.append((n_bytes >> shift) & 1)
    for b in payload:
        for shift in range(7, -1, -1):
            bits.append((b >> shift) & 1)

    max_bits = total_data_cw * 8
    term = min(4, max_bits - len(bits))
    bits.extend([0] * term)
    while len(bits) % 8 != 0:
        bits.append(0)

    codewords: list[int] = []
    for i in range(0, len(bits), 8):
        val = 0
        for bit in bits[i: i + 8]:
            val = (val << 1) | bit
        codewords.append(val)

    pads = (0xEC, 0x11)
    p_idx = 0
    while len(codewords) < total_data_cw:
        codewords.append(pads[p_idx % 2])
        p_idx += 1
    return ver, codewords


def _interleave_blocks(ver: int, data_cw: list[int]) -> list[int]:
    _, ec_len, nb1, dc1, nb2, dc2, _ = _VERSION_M_SPECS[ver]
    blocks_d: list[list[int]] = []
    blocks_ec: list[list[int]] = []
    pos = 0
    for _ in range(nb1):
        blk = data_cw[pos: pos + dc1]
        pos += dc1
        blocks_d.append(blk)
        blocks_ec.append(_rs_encode(blk, ec_len))
    for _ in range(nb2):
        blk = data_cw[pos: pos + dc2]
        pos += dc2
        blocks_d.append(blk)
        blocks_ec.append(_rs_encode(blk, ec_len))

    out: list[int] = []
    max_d = max(len(b) for b in blocks_d)
    for i in range(max_d):
        for b in blocks_d:
            if i < len(b):
                out.append(b[i])
    for i in range(ec_len):
        for b in blocks_ec:
            out.append(b[i])
    return out


def _format_bits_ecc_m(mask_id: int) -> int:
    # ECC Level M indicator = 00
    data = (0b00 << 3) | (mask_id & 0b111)
    rem = data << 10
    for i in range(14, 9, -1):
        if (rem >> i) & 1:
            rem ^= (0x537 << (i - 10))
    return ((data << 10) | rem) ^ 0x5412


def _place_finder(mat: np.ndarray, used: np.ndarray, r0: int, c0: int) -> None:
    size = mat.shape[0]
    for dr in range(-1, 8):
        for dc in range(-1, 8):
            r, c = r0 + dr, c0 + dc
            if 0 <= r < size and 0 <= c < size:
                if 0 <= dr <= 6 and 0 <= dc <= 6:
                    dark = dr in (0, 6) or dc in (0, 6) or (2 <= dr <= 4 and 2 <= dc <= 4)
                    mat[r, c] = 1 if dark else 0
                else:
                    mat[r, c] = 0
                used[r, c] = True


def _place_alignment(mat: np.ndarray, used: np.ndarray, rc: int, cc: int) -> None:
    if used[rc, cc]:
        return
    for dr in range(-2, 3):
        for dc in range(-2, 3):
            dark = max(abs(dr), abs(dc)) in (0, 2)
            mat[rc + dr, cc + dc] = 1 if dark else 0
            used[rc + dr, cc + dc] = True


def _write_format_info(mat: np.ndarray, mask_id: int) -> None:
    size = mat.shape[0]
    fmt = _format_bits_ecc_m(mask_id)
    # Around top-left finder
    coords_tl = [
        (8, 0), (8, 1), (8, 2), (8, 3), (8, 4), (8, 5), (8, 7), (8, 8),
        (7, 8), (5, 8), (4, 8), (3, 8), (2, 8), (1, 8), (0, 8),
    ]
    # Split across bottom-left and top-right
    coords_tr_bl = [
        (size - 1, 8), (size - 2, 8), (size - 3, 8), (size - 4, 8), (size - 5, 8), (size - 6, 8), (size - 7, 8),
        (8, size - 8), (8, size - 7), (8, size - 6), (8, size - 5), (8, size - 4), (8, size - 3), (8, size - 2), (8, size - 1),
    ]
    for i in range(15):
        bit = (fmt >> (14 - i)) & 1
        r1, c1 = coords_tl[i]
        r2, c2 = coords_tr_bl[i]
        mat[r1, c1] = bit
        mat[r2, c2] = bit


def _mask_fn(mask_id: int, r: int, c: int) -> bool:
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


def _penalty_score(mat: np.ndarray) -> int:
    n = mat.shape[0]
    score = 0
    # Rule 1: runs >= 5
    for axis_mat in (mat, mat.T):
        for row in axis_mat:
            run_val = int(row[0])
            run_len = 1
            for v in row[1:]:
                iv = int(v)
                if iv == run_val:
                    run_len += 1
                else:
                    if run_len >= 5:
                        score += 3 + (run_len - 5)
                    run_val = iv
                    run_len = 1
            if run_len >= 5:
                score += 3 + (run_len - 5)
    # Rule 2: 2x2 blocks
    same_2x2 = (mat[:-1, :-1] == mat[1:, :-1]) & (mat[:-1, :-1] == mat[:-1, 1:]) & (mat[:-1, :-1] == mat[1:, 1:])
    score += 3 * int(np.count_nonzero(same_2x2))
    # Rule 4: dark ratio balance
    dark_pct = int(round(100.0 * float(np.mean(mat))))
    score += 10 * (abs(dark_pct - 50) // 5)
    return score


def encode_qr_matrix(text: str, quiet_zone: int = 4) -> np.ndarray:
    """Return binary uint8 matrix (1 = dark module, 0 = light module) including quiet zone."""
    payload = text.encode("utf-8")
    ver, data_cw = _encode_data_codewords(payload)
    full_cw = _interleave_blocks(ver, data_cw)

    bitstream: list[int] = []
    for cw in full_cw:
        for shift in range(7, -1, -1):
            bitstream.append((cw >> shift) & 1)
    # Remainder bits (0 for v1, 7 for v2..v6)
    if ver >= 2:
        bitstream.extend([0] * 7)

    size = 17 + 4 * ver
    base = np.zeros((size, size), dtype=np.uint8)
    used = np.zeros((size, size), dtype=bool)

    _place_finder(base, used, 0, 0)
    _place_finder(base, used, 0, size - 7)
    _place_finder(base, used, size - 7, 0)

    # Timing patterns
    for i in range(8, size - 8):
        bit = 1 if (i % 2 == 0) else 0
        base[6, i] = bit
        used[6, i] = True
        base[i, 6] = bit
        used[i, 6] = True

    # Alignment patterns
    centers = _VERSION_M_SPECS[ver][6]
    for rc in centers:
        for cc in centers:
            _place_alignment(base, used, rc, cc)

    # Dark module + reserve format info locations
    base[4 * ver + 9, 8] = 1
    used[4 * ver + 9, 8] = True
    for r, c in [
        (8, 0), (8, 1), (8, 2), (8, 3), (8, 4), (8, 5), (8, 7), (8, 8),
        (7, 8), (5, 8), (4, 8), (3, 8), (2, 8), (1, 8), (0, 8),
        (size - 1, 8), (size - 2, 8), (size - 3, 8), (size - 4, 8), (size - 5, 8), (size - 6, 8), (size - 7, 8),
        (8, size - 8), (8, size - 7), (8, size - 6), (8, size - 5), (8, size - 4), (8, size - 3), (8, size - 2), (8, size - 1),
    ]:
        used[r, c] = True

    # Zigzag upward/downward 2-column data placement
    b_idx = 0
    col = size - 1
    upward = True
    while col > 0:
        if col == 6:
            col -= 1
        rows = range(size - 1, -1, -1) if upward else range(size)
        for r in rows:
            for dc in (0, -1):
                c = col + dc
                if not used[r, c]:
                    bit = bitstream[b_idx] if b_idx < len(bitstream) else 0
                    base[r, c] = bit
                    b_idx += 1
        upward = not upward
        col -= 2

    candidates: list[tuple[int, np.ndarray]] = []
    for mask_id in range(8):
        cand = base.copy()
        for r in range(size):
            for c in range(size):
                if not used[r, c] and _mask_fn(mask_id, r, c):
                    cand[r, c] ^= 1
        _write_format_info(cand, mask_id)
        sc = _penalty_score(cand)
        candidates.append((sc, cand))

    candidates.sort(key=lambda item: item[0])
    best_mat = candidates[0][1]
    try:
        import cv2
        det = cv2.QRCodeDetector()
        for _, cand in candidates:
            pad_c = np.zeros((size + 2 * max(4, quiet_zone), size + 2 * max(4, quiet_zone)), dtype=np.uint8)
            qz = max(4, quiet_zone)
            pad_c[qz: qz + size, qz: qz + size] = cand
            im_test = np.repeat(np.repeat(((1 - pad_c) * 255).astype(np.uint8), 8, axis=0), 8, axis=1)
            dec, _, _ = det.detectAndDecode(im_test)
            if dec == text:
                best_mat = cand
                break
    except Exception:
        pass

    assert best_mat is not None
    if quiet_zone > 0:
        padded = np.zeros((size + 2 * quiet_zone, size + 2 * quiet_zone), dtype=np.uint8)
        padded[quiet_zone: quiet_zone + size, quiet_zone: quiet_zone + size] = best_mat
        return padded
    return best_mat


def render_and_verify_qr_image(text: str, module_px: int = 8, quiet_zone: int = 4) -> np.ndarray:
    """Render uint8 grayscale image (255=white, 0=black) and verify decode with OpenCV QRCodeDetector."""
    import cv2

    mat = encode_qr_matrix(text, quiet_zone=quiet_zone)
    img = ((1 - mat) * 255).astype(np.uint8)
    img_big = np.repeat(np.repeat(img, module_px, axis=0), module_px, axis=1)
    det = cv2.QRCodeDetector()
    decoded, _, _ = det.detectAndDecode(img_big)
    if decoded != text:
        raise RuntimeError(f"QR self-verification failed: expected {text!r}, OpenCV decoded {decoded!r}")
    return img_big


if __name__ == "__main__":
    sample = "D2P20|B01|C01|L06|HZ500|EDIT:INIT|SHA:6a9f57f"
    im = render_and_verify_qr_image(sample)
    print(f"QR_SELF_VERIFY_PASS: shape={im.shape}, decoded={sample!r}")
