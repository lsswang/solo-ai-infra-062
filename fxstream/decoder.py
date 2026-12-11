"""Incremental, bounded-memory, loss-resilient frame decoder.

Design (and the architectural trade-off the brief asks to leave room for)
-----------------------------------------------------------------------
The decoder is a *streaming state machine* with a byte-granular resync
fallback.  It keeps one small rolling buffer of not-yet-consumed bytes and a
"pending frame" fast path; it never materialises a list of all frames.  The
buffer is compacted lazily (amortised), so feeding an entire multi-megabyte
stream in a single call is still O(n) — not O(n²).

Two families were on the table:

* **Short-lookahead ring buffer** — verify `total_len`/`header_check` up front
  and slide a window to the next plausible header.  This minimises wasted
  backtracking on clean streams but the ring bookkeeping costs a little on
  every byte.
* **Minimal streaming FSM with byte-step fallback** — trust the header, walk
  the frame, and on a checksum failure drop a single byte and re-scan.  This
  is the leanest on memory and fastest on clean data; on *dense* corruption the
  one-byte back-scan can cost O(payload) per bad frame.

This implementation is the second family, with one ring-buffer-style trick
folded in: the one-byte ``header_check`` rejects pseudo-magic *before* paying
for a frame body, and a cached pending header means the per-byte cost on a
frame split across chunks is O(1) rather than re-validating the header each
time.  The trade-off is documented here so the console can choose the variant
it wants; both fit in 44 MB.

Guarantees
----------
* byte-by-byte feed of arbitrary short slices, headers/payloads split across
  chunks;
* MAGIC bytes embedded inside a payload never desynchronise the stream (the
  whole valid frame is consumed in one hop);
* on a CRC failure the decoder resyncs to the *next* plausible header and keeps
  the already-decoded frames before it;
* truncated tails (a valid-looking header with an incomplete body, or <4
  trailing bytes) are held, and reported as truncated on :meth:`finish`, never
  emitted.
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass

from .protocol import (
    HEADER_LEN,
    MAGIC,
    TRAILER_LEN,
    Frame,
    FrameKind,
    decode_frame_bytes,
    peek_header,
)

# Physically drop the consumed prefix from the buffer once this many bytes have
# accumulated in front of the scan position.  Sized so the amortised copy cost
# is negligible while extra resident bytes stay tiny relative to the 44 MB cap.
_SLICE_THRESHOLD = 1 << 18  # 256 KiB


@dataclass
class DecodedFrame:
    """A successfully decoded frame plus its absolute byte span in the stream."""

    frame: Frame
    start: int  # absolute offset of the frame's first byte
    end: int    # absolute offset one past the frame's last byte

    @property
    def kind(self) -> FrameKind:
        return self.frame.kind

    def __getattr__(self, name: str):
        # delegate field access to the wrapped frame (decoded.seq, .qty, ...)
        try:
            return getattr(self.frame, name)
        except AttributeError:  # pragma: no cover - defensive
            raise AttributeError(name) from None


class StreamDecoder:
    """Streaming decoder.  Feed any slice sizes; consume via :meth:`feed`."""

    __slots__ = (
        "_buf",
        "_base",        # absolute stream offset of _buf[0]
        "_scan",        # index in _buf of the next position to consider
        "_pending",     # cached (total_len, kind) of a header awaiting its body
        "_stats",
        "_track",
        "first_valid_offset",
        "first_preview_offset",
        "last_resume_offset",
        "resume_offsets",
    )

    def __init__(self, *, track_resume_offsets: bool = True):
        self._buf = bytearray()
        self._base = 0
        self._scan = 0
        self._pending = None  # (total_len, kind)
        self.first_valid_offset = None
        self.first_preview_offset = None
        self.last_resume_offset = None
        self.resume_offsets: list[int] = []
        self._track = track_resume_offsets
        self._stats = {
            "frames": 0,
            "bytes_in_frames": 0,
            "crc_rejected": 0,
            "headers_rejected": 0,
            "skipped_bytes": 0,
            "truncated_tail": 0,
        }

    # -- public ---------------------------------------------------------

    def feed(self, chunk) -> list[DecodedFrame]:
        """Append *chunk* (bytes/bytearray/memoryview or a single int byte)."""
        if isinstance(chunk, int):
            self._buf.append(chunk)
        else:
            self._buf.extend(chunk)
        out: list[DecodedFrame] = []
        self._drain(out)
        return out

    def feed_one(self, byte: int) -> list[DecodedFrame]:
        """Single-byte fast path (used by the byte-by-byte throughput test)."""
        self._buf.append(byte)
        out: list[DecodedFrame] = []
        self._drain(out)
        return out

    def finish(self) -> list[DecodedFrame]:
        """End of stream: flush nothing, but classify any truncated tail."""
        self._drain([])  # make final progress with the bytes already buffered
        tail_bytes = len(self._buf) - self._scan
        if tail_bytes > 0:
            self._stats["truncated_tail"] += tail_bytes
        self._buf.clear()
        self._scan = 0
        self._pending = None
        return []

    def diagnostics(self) -> dict:
        d = dict(self._stats)
        d.update(
            first_valid_offset=self.first_valid_offset,
            first_preview_offset=self.first_preview_offset,
            last_resume_offset=self.last_resume_offset,
            resume_offsets=list(self.resume_offsets),
            base=self._base,
            buffered=len(self._buf) - self._scan,
        )
        return d

    # convenience accessors
    @property
    def frames_decoded(self) -> int:
        return self._stats["frames"]

    @property
    def crc_rejected(self) -> int:
        return self._stats["crc_rejected"]

    # -- internals ------------------------------------------------------

    def _slice(self) -> None:
        """Amortised compaction: drop bytes physically consumed before _scan."""
        n = self._scan
        if n <= 0:
            return
        del self._buf[:n]
        self._base += n
        self._scan = 0

    def _maybe_slice(self, pos: int) -> None:
        """Compact only when consumed >= threshold AND at least half the buffer.

        The "at least half" rule makes the total copy cost geometric — O(n)
        across the whole stream even when a multi-megabyte stream arrives in a
        single ``feed`` call — while the threshold avoids needless small copies.
        """
        if pos >= _SLICE_THRESHOLD and pos * 2 >= len(self._buf):
            self._slice()

    def _drain(self, out: list[DecodedFrame]) -> None:
        buf = self._buf
        while True:
            # -- pending frame fast path (header already validated) -----
            pend = self._pending
            if pend is not None:
                start = self._scan
                total, kind = pend
                avail = len(buf) - start
                if avail < total:
                    # still waiting for the body; drop consumed prefix, keep frame
                    self._maybe_slice(start)
                    return
                end = start + total
                want = struct.unpack_from("<I", buf, end - TRAILER_LEN)[0]
                got = zlib.crc32(bytes(buf[start:end - TRAILER_LEN])) & 0xFFFFFFFF
                if got == want:
                    abs_start = self._base + start
                    frame = decode_frame_bytes(kind, buf[start + HEADER_LEN:end - TRAILER_LEN])
                    out.append(DecodedFrame(frame, abs_start, abs_start + total))
                    self._record_frame(frame, abs_start, total)
                    self._pending = None
                    self._scan = end
                    self._maybe_slice(end)
                    continue
                # checksum failure -> drop one byte and resync from the payload
                self._stats["crc_rejected"] += 1
                self._note_resume(self._base + start + 1)
                self._pending = None
                self._scan = start + 1
                continue

            # -- locate the next plausible header ----------------------
            i = buf.find(MAGIC, self._scan)
            if i < 0:
                # keep at most 3 trailing bytes so a MAGIC straddling the next
                # chunk boundary is still detectable
                keep_from = len(buf) - 3
                if keep_from < self._scan:
                    keep_from = self._scan
                self._stats["skipped_bytes"] += keep_from - self._scan
                self._scan = keep_from
                self._maybe_slice(keep_from)
                return

            if i > self._scan:
                self._stats["skipped_bytes"] += i - self._scan
            peek = peek_header(buf, i)
            tag = peek[0]
            if tag == "short":
                # magic present but header straddles the chunk boundary: wait
                self._scan = i
                self._maybe_slice(i)
                return
            if tag == "bad":
                # pseudo-magic or damaged header: not a frame start
                self._stats["headers_rejected"] += 1
                self._scan = i + 1
                continue

            _, kind, total, _hc, _crc_at = peek
            if len(buf) - i < total:
                # header valid but body split across chunks: cache & wait
                self._pending = (total, kind)
                self._scan = i
                self._maybe_slice(i)
                return

            end = i + total
            want = struct.unpack_from("<I", buf, end - TRAILER_LEN)[0]
            got = zlib.crc32(bytes(buf[i:end - TRAILER_LEN])) & 0xFFFFFFFF
            if got == want:
                abs_start = self._base + i
                frame = decode_frame_bytes(kind, buf[i + HEADER_LEN:end - TRAILER_LEN])
                out.append(DecodedFrame(frame, abs_start, abs_start + total))
                self._record_frame(frame, abs_start, total)
                self._scan = end
                self._maybe_slice(end)
                continue
            # checksum broken: step past one byte and slide to resync
            self._stats["crc_rejected"] += 1
            self._note_resume(self._base + i + 1)
            self._scan = i + 1

    def _record_frame(self, frame: Frame, abs_start: int, total: int) -> None:
        self._stats["frames"] += 1
        self._stats["bytes_in_frames"] += total
        if self.first_valid_offset is None:
            self.first_valid_offset = abs_start
        if frame.kind == FrameKind.QUOTE and self.first_preview_offset is None:
            self.first_preview_offset = abs_start

    def _note_resume(self, abs_offset: int) -> None:
        self.last_resume_offset = abs_offset
        if self._track:
            self.resume_offsets.append(abs_offset)
