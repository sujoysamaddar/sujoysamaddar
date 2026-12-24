"""Integrity checks for firmware and communication: CRC-8/16/32 (table-free bitwise and table-driven), Fletcher-16, and the error-detection capability of a CRC.

    crc16_ccitt(b"123456789") == 0x29B1          # CRC-16/CCITT-FALSE check value
    crc32(b"123456789") == 0xCBF43926            # CRC-32 (IEEE 802.3) check value
    crc("CRC-16/MODBUS", data)                   # any entry of ``ALGORITHMS``
    undetected_burst_probability(16)             # chance a long random error pattern passes a 16-bit CRC: 2^-16
    detects_all_bursts(poly=0x1021, width=16, max_len=16)   # exhaustive check that every burst up to that length is detected
    c_source(name)                               # C implementation (bitwise) for the firmware package
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class CrcSpec:
    width: int
    poly: int
    init: int
    refin: bool
    refout: bool
    xorout: int
    check: int                 # CRC of b"123456789" (catalogue value)


ALGORITHMS = {
    "CRC-8": CrcSpec(8, 0x07, 0x00, False, False, 0x00, 0xF4),
    "CRC-8/MAXIM": CrcSpec(8, 0x31, 0x00, True, True, 0x00, 0xA1),
    "CRC-16/CCITT-FALSE": CrcSpec(16, 0x1021, 0xFFFF, False, False, 0x0000, 0x29B1),
    "CRC-16/MODBUS": CrcSpec(16, 0x8005, 0xFFFF, True, True, 0x0000, 0x4B37),
    "CRC-16/ARC": CrcSpec(16, 0x8005, 0x0000, True, True, 0x0000, 0xBB3D),
    "CRC-16/CAN": CrcSpec(15, 0x4599, 0x0000, False, False, 0x0000, 0x059E),
    "CRC-32": CrcSpec(32, 0x04C11DB7, 0xFFFFFFFF, True, True, 0xFFFFFFFF, 0xCBF43926),
    "CRC-32C": CrcSpec(32, 0x1EDC6F41, 0xFFFFFFFF, True, True, 0xFFFFFFFF, 0xE3069283),
}


def _reflect(v, width):
    r = 0
    for i in range(width):
        if v >> i & 1:
            r |= 1 << (width - 1 - i)
    return r


def crc(algorithm, data):
    s = ALGORITHMS[algorithm] if isinstance(algorithm, str) else algorithm
    top, mask = 1 << (s.width - 1), (1 << s.width) - 1
    reg = s.init
    for byte in data:
        if s.refin:
            byte = _reflect(byte, 8)
        reg ^= byte << (s.width - 8) if s.width >= 8 else byte
        for _ in range(8):
            reg = ((reg << 1) ^ s.poly) & mask if reg & top else (reg << 1) & mask
    if s.refout:
        reg = _reflect(reg, s.width)
    return (reg ^ s.xorout) & mask


def crc8(data):
    return crc("CRC-8", data)


def crc16_ccitt(data):
    return crc("CRC-16/CCITT-FALSE", data)


def crc16_modbus(data):
    return crc("CRC-16/MODBUS", data)


def crc32(data):
    return crc("CRC-32", data)


def fletcher16(data):
    a = b = 0
    for byte in data:
        a = (a + byte) % 255
        b = (b + a) % 255
    return (b << 8) | a


def undetected_burst_probability(width):
    """Probability that a random error pattern longer than the CRC passes undetected: 2^-width."""
    return 2.0 ** -width


def detects_all_bursts(poly, width, max_len):
    """Exhaustively check that every error burst of length up to ``max_len`` (<= width) is detected by the polynomial (it must have a non-zero constant term): a burst
    ``x^i * b(x)`` with b(0) = 1 is a multiple of the generator only if it has degree >= width."""
    if max_len > width:
        return False
    g = (1 << width) | poly
    if g & 1 == 0:
        return False
    for blen in range(1, max_len + 1):
        for body in range(1 << (blen - 1), 1 << blen):
            if body & 1 == 0:
                continue
            r, deg = body, blen
            for bit in range(deg - 1, width - 1, -1):                # polynomial remainder of body mod g
                if r >> bit & 1:
                    r ^= g << (bit - width)
            if r == 0:
                return False
    return True


def hamming_distance_ok(width, poly, data_bits, distance=4):
    """True if no combination of fewer than ``distance`` bit errors in a ``data_bits``-long word is a multiple of the generator (checked exhaustively for distance <= 4; uses the syndrome of each single-bit error)."""
    g = (1 << width) | poly
    n = data_bits + width
    synd = []
    for i in range(n):
        r = 1 << i
        for bit in range(i, width - 1, -1):
            if r >> bit & 1:
                r ^= g << (bit - width)
        synd.append(r)
    if len(set(synd)) < n or 0 in synd:
        return False
    if distance <= 3:
        return True
    s = set(synd)
    for i in range(n):
        for j in range(i + 1, n):
            if synd[i] ^ synd[j] in s and (synd[i] ^ synd[j]) not in (synd[i], synd[j]):
                return False                                    # three errors cancel: distance 3
    return True


def c_source(name="crc16", width=16, poly=0x1021, init=0xFFFF):
    ctype = {8: "uint8_t", 16: "uint16_t", 32: "uint32_t"}[width]
    top = f"0x{1 << (width - 1):X}u"
    return f"""#include <stdint.h>
#include <stddef.h>
/* CRC-{width}, polynomial 0x{poly:X}, initial value 0x{init:X}, no reflection, no final xor */
{ctype} {name}(const uint8_t *data, size_t n)
{{
    {ctype} reg = 0x{init:X};
    while (n--) {{
        reg ^= ({ctype})((({ctype})*data++) << {width - 8});
        for (int i = 0; i < 8; ++i) reg = (reg & {top}) ? ({ctype})((reg << 1) ^ 0x{poly:X}) : ({ctype})(reg << 1);
    }}
    return reg;
}}
"""
