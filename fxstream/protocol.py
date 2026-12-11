"""Wire format for the cross-border FX matching binary stream.

A frame is a fixed header followed by a variable-length nested payload and a
CRC-32 trailer::

    offset  size  field
    ------  ----  ----------------------------------------------------------
    0       4     MAGIC            (0xF1 0x5A 0x0C 0x9E)
    4       4     total_len (LE)   total bytes of the whole frame
    8       1     kind             FrameKind
    9       1     header_check     crc32(magic|total_len|kind) & 0xFF
    10      ..    payload          variable-length TLV record
    end-4   4     crc32 (LE)       crc32(header_check|payload) i.e. over
                                   everything except the trailer

The one-byte ``header_check`` is what makes pseudo-magic bytes inside a payload
cheap to reject: a stray MAGIC that happens to appear in the payload almost
never has a consistent ``total_len``/``kind``/``header_check`` triple, so the
decoder can reject it *before* waiting for a whole frame body.  The CRC-32
trailer is the authoritative end-to-end check.

The payload is a sequence of ``tag, len16(LE), value`` TLVs.  Value widths are
variable: integers are encoded as 8-byte little-endian values but optional /
empty fields are omitted, strings and note blobs are length-prefixed, and the
``nested`` tag can carry a further binary sub-structure.  This gives the
"fixed header + variable nested payload" shape the channel carries.
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Iterable

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MAGIC: bytes = b"\xf1\x5a\x0c\x9e"

HEADER_LEN = 10          # magic(4) + total_len(4) + kind(1) + header_check(1)
TRAILER_LEN = 4          # crc32
MIN_FRAME_LEN = HEADER_LEN + TRAILER_LEN
MAX_FRAME_LEN = 1 << 20  # 1 MiB — bounds decoder buffering

_C_LEN = HEADER_LEN - 1  # crc32 input for header check (magic..kind, 9 bytes)


class FrameKind(IntEnum):
    QUOTE = 0         # price preview only — never touches position / quota
    NEW = 1           # register an order with its total quantity
    PARTIAL_FILL = 2  # incremental realised fill
    FULL_FILL = 3     # fill that completes the order
    CANCEL = 4        # close the *unfilled remainder* only
    CANCEL_ACK = 5    # acknowledgement, no position effect
    HEARTBEAT = 6     # liveness, no position effect


VALID_KINDS = frozenset(int(k) for k in FrameKind)

# TLV tags
_T_SEQ = 1
_T_ORDER = 2
_T_SETTLEMENT = 3
_T_TOTAL_QTY = 4
_T_QTY = 5
_T_PRICE = 6
_T_SIDE = 7
_T_CCY = 8
_T_COUNTERPARTY = 9
_T_NOTE = 10
_T_NESTED = 11


# ---------------------------------------------------------------------------
# Frame record
# ---------------------------------------------------------------------------


@dataclass
class Frame:
    """A decoded logical frame.

    Quantities and prices are integers (minor units / scaled price) so the
    accounting layer never suffers float drift.  ``side`` is ``"B"`` (buy,
    +qty), ``"S"`` (sell, -qty) or ``"N"`` (neutral).
    """

    kind: FrameKind = FrameKind.HEARTBEAT
    seq: int = 0
    order_id: int = 0
    settlement_id: int = 0
    total_qty: int = 0
    qty: int = 0
    price: int = 0
    side: str = "N"
    ccy: str = "USD"
    counterparty: str = ""
    note: bytes = b""
    nested: bytes = b""

    def __post_init__(self) -> None:
        if not isinstance(self.kind, FrameKind):
            self.kind = FrameKind(int(self.kind))
        self.side = _norm_side(self.side)
        if not isinstance(self.note, bytes):
            self.note = bytes(self.note)
        if not isinstance(self.nested, bytes):
            self.nested = bytes(self.nested)

    @property
    def sign(self) -> int:
        return 1 if self.side == "B" else (-1 if self.side == "S" else 0)


def _norm_side(side: str) -> str:
    s = (side or "N").upper()
    if s in ("B", "BUY", "+"):
        return "B"
    if s in ("S", "SELL", "-"):
        return "S"
    return "N"


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------


def _tlv(tag: int, value: bytes) -> bytes:
    if len(value) > 0xFFFF:
        raise ValueError(f"TLV tag {tag} value too long ({len(value)} bytes)")
    return bytes((tag,)) + struct.pack("<H", len(value)) + value


def _u64(v: int) -> bytes:
    return struct.pack("<Q", int(v) & 0xFFFFFFFFFFFFFFFF)


def encode_payload(frame: Frame) -> bytes:
    """Serialise the variable-length nested payload for *frame*."""
    parts: list[bytes] = []
    if frame.seq:
        parts.append(_tlv(_T_SEQ, _u64(frame.seq)))
    if frame.order_id:
        parts.append(_tlv(_T_ORDER, _u64(frame.order_id)))
    if frame.settlement_id:
        parts.append(_tlv(_T_SETTLEMENT, _u64(frame.settlement_id)))
    if frame.total_qty:
        parts.append(_tlv(_T_TOTAL_QTY, _u64(frame.total_qty)))
    if frame.qty:
        parts.append(_tlv(_T_QTY, _u64(frame.qty)))
    if frame.price:
        parts.append(_tlv(_T_PRICE, _u64(frame.price)))
    if frame.side != "N":
        parts.append(_tlv(_T_SIDE, frame.side.encode("ascii")))
    if frame.ccy:
        parts.append(_tlv(_T_CCY, frame.ccy.encode("utf-8")))
    if frame.counterparty:
        parts.append(_tlv(_T_COUNTERPARTY, frame.counterparty.encode("utf-8")))
    if frame.note:
        parts.append(_tlv(_T_NOTE, frame.note))
    if frame.nested:
        parts.append(_tlv(_T_NESTED, frame.nested))
    return b"".join(parts)


def encode_frame(frame: Frame) -> bytes:
    """Encode one frame to bytes, raising on oversize / unknown kind."""
    kind = int(frame.kind)
    if kind not in VALID_KINDS:
        raise ValueError(f"invalid frame kind: {kind}")
    payload = encode_payload(frame)
    total_len = HEADER_LEN + len(payload) + TRAILER_LEN
    if total_len > MAX_FRAME_LEN:
        raise ValueError(f"frame exceeds MAX_FRAME_LEN ({total_len} bytes)")

    head9 = MAGIC + struct.pack("<I", total_len) + bytes((kind,))
    header_check = zlib.crc32(head9) & 0xFF
    body = head9 + bytes((header_check,)) + payload
    crc = zlib.crc32(body) & 0xFFFFFFFF
    return body + struct.pack("<I", crc)


def encode_stream(frames: Iterable[Frame]) -> bytes:
    """Encode an iterable of frames into one contiguous stream."""
    return b"".join(encode_frame(f) for f in frames)


def corrupt_crc(encoded: bytes, *, into: int = 1) -> bytes:
    """Return *encoded* with its CRC-32 trailer deliberately damaged.

    Used by scenarios / tests to emulate channel-bit-rot on the checksum while
    leaving the header (and therefore the frame length) intact.
    """
    if len(encoded) < MIN_FRAME_LEN:
        raise ValueError("frame too short to corrupt")
    flip = bytearray(encoded)
    flip[-1] ^= (0xFF if into == 1 else into) & 0xFF
    return bytes(flip)


# ---------------------------------------------------------------------------
# Decoding
# ---------------------------------------------------------------------------


@dataclass
class PayloadError(Exception):
    detail: str

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.detail


def decode_payload(raw: bytes) -> dict:
    """Decode a TLV payload into a field dict.  Tolerant of unknown tags.

    Raises :class:`PayloadError` on structural corruption (which normally can
    only be observed when the CRC itself happened to validate).
    """
    out: dict = {}
    i = 0
    n = len(raw)
    while i < n:
        if i + 3 > n:
            raise PayloadError(f"dangling TLV header at {i}")
        tag = raw[i]
        length = struct.unpack_from("<H", raw, i + 1)[0]
        i += 3
        if i + length > n:
            raise PayloadError(f"TLV tag {tag} overruns payload")
        value = raw[i:i + length]
        i += length
        if tag == _T_SEQ:
            out["seq"] = struct.unpack("<Q", value)[0] if len(value) == 8 else 0
        elif tag == _T_ORDER:
            out["order_id"] = struct.unpack("<Q", value)[0] if len(value) == 8 else 0
        elif tag == _T_SETTLEMENT:
            out["settlement_id"] = struct.unpack("<Q", value)[0] if len(value) == 8 else 0
        elif tag == _T_TOTAL_QTY:
            out["total_qty"] = struct.unpack("<Q", value)[0] if len(value) == 8 else 0
        elif tag == _T_QTY:
            out["qty"] = struct.unpack("<Q", value)[0] if len(value) == 8 else 0
        elif tag == _T_PRICE:
            out["price"] = struct.unpack("<Q", value)[0] if len(value) == 8 else 0
        elif tag == _T_SIDE:
            out["side"] = value.decode("ascii", "replace")
        elif tag == _T_CCY:
            out["ccy"] = value.decode("utf-8", "replace")
        elif tag == _T_COUNTERPARTY:
            out["counterparty"] = value.decode("utf-8", "replace")
        elif tag == _T_NOTE:
            out["note"] = value
        elif tag == _T_NESTED:
            out["nested"] = value
        # unknown tags are ignored, keeping the parser forward-compatible
    return out


def decode_frame_bytes(
    kind: int, payload: bytes, *, validate_kind: bool = True
) -> Frame:
    fields = decode_payload(payload)
    if validate_kind and kind not in VALID_KINDS:
        raise ValueError(f"invalid frame kind: {kind}")
    return Frame(
        kind=FrameKind(kind),
        seq=int(fields.get("seq", 0)),
        order_id=int(fields.get("order_id", 0)),
        settlement_id=int(fields.get("settlement_id", 0)),
        total_qty=int(fields.get("total_qty", 0)),
        qty=int(fields.get("qty", 0)),
        price=int(fields.get("price", 0)),
        side=fields.get("side", "N"),
        ccy=fields.get("ccy", "USD"),
        counterparty=fields.get("counterparty", ""),
        note=fields.get("note", b""),
        nested=fields.get("nested", b""),
    )


def peek_header(
    buf: bytes | bytearray | memoryview, offset: int = 0
) -> tuple:
    """Classify a potential header at *offset*.

    Returns one of:

    * ``("ok", kind, total_len, header_check, crc_at)`` — a fully valid header;
    * ``("short",)`` — not enough bytes yet to decide (magic may be present but
      the 10-byte header is incomplete); the caller should wait for more;
    * ``("bad",)`` — definitely not a header (magic / length / kind / check
      mismatch); the caller should advance one byte.
    """
    end = offset + HEADER_LEN
    n = len(buf)
    if n < offset + 4:
        return ("short",)
    if bytes(buf[offset:offset + 4]) != MAGIC:
        return ("bad",)
    if n < end:
        return ("short",)
    total_len = struct.unpack_from("<I", buf, offset + 4)[0]
    kind = buf[offset + 8]
    header_check = buf[offset + 9]
    if not (MIN_FRAME_LEN <= total_len <= MAX_FRAME_LEN):
        return ("bad",)
    if kind not in VALID_KINDS:
        return ("bad",)
    if (zlib.crc32(bytes(buf[offset:offset + _C_LEN])) & 0xFF) != header_check:
        return ("bad",)
    return ("ok", kind, total_len, header_check, offset + total_len - TRAILER_LEN)
