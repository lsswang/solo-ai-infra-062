"""Scenario generator + CLI driver for the fxstream decoder.

The generator builds the 35,000-frame (~4 MB) mixed workload referenced by the
acceptance brief:

* quote previews,
* new orders,
* partial and full fills (some pushing a position over a credit red-line),
* cancel pings *after* partial fills (whose remainder-only semantics are tested),
* deliberately CRC-corrupted frames interleaved with the genuine ones,
* payloads that embed the frame MAGIC as "pseudo-magic" bytes,
* optionally a resume marker so the suffix can be re-read from an offset.

Run ``python -m fxstream.scenario --all`` to produce a JSON report covering the
decode timings, memory ceiling, and the clearing decisions.

The module is importable so tests can reuse :func:`build_workload`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import struct
import sys
import time
import tracemalloc
from dataclasses import dataclass, replace

from .clearing import ClearingDesk, ClearingRejected
from .decoder import StreamDecoder
from .ledger import PositionLedger
from .protocol import (
    MAGIC,
    Frame,
    FrameKind,
    corrupt_crc,
    encode_frame,
    encode_stream,
)


# ---------------------------------------------------------------------------
# Workload description
# ---------------------------------------------------------------------------


@dataclass
class Workload:
    frames: list[Frame]           # the *logical* frames that should be decodable
    good_bytes: bytes             # stream containing only valid frames
    mixed_bytes: bytes            # stream with good + corrupted frames interleaved
    corrupt_spans: list[tuple[int, int]]  # (start,end) of each corrupted frame
    resume_offset: int            # byte offset to resume re-reading from
    embedded_magic_in_payload: bool = True


def _embedded_payload() -> bytes:
    """A nested payload that deliberately contains the MAGIC byte pattern."""
    # nested blob of MAGIC repeated, wrapped so it looks like structured data
    blob = MAGIC * 3 + b"\x00\x01\x02" + MAGIC
    return blob


def _make_magic_laden_note() -> bytes:
    # a note that happens to be the MAGIC sequence — pseudo-magic in payload
    return MAGIC


def _var_note(i: int) -> bytes:
    """Deterministic variable-length note, some carrying embedded MAGIC.

    This makes the per-frame payload genuinely variable-length (the brief's
    "变长嵌套载荷") and seeds pseudo-magic bytes inside payloads on a schedule,
    while keeping the average frame size such that ~35k frames fill ~4 MB.
    """
    n = (i * 37) % 96
    if n == 0:
        return b""
    body = bytearray((i + j * 7) & 0xFF for j in range(n))
    if i % 23 == 0 and n >= 4:
        # overwrite a slice with the frame MAGIC -> pseudo-magic in the payload
        body[0:4] = MAGIC
    if i % 41 == 0 and n >= 8:
        body[4:8] = MAGIC
    return bytes(body)


def _nested_blob(i: int) -> bytes:
    """Optional nested binary sub-structure, occasionally containing MAGIC."""
    if i % 13 != 0:
        return b""
    blob = bytearray(b"\x01\x02\x03" + MAGIC * 2)
    for j in range(i % 5):
        blob.append(1)          # tag
        blob.append((i + j) & 0xFF)  # value
    return bytes(blob)


def build_workload(
    n_frames: int = 35_000,
    *,
    corruption_rate: float = 0.03,
    ccys=("USD", "EUR", "JPY"),
    counterparties=("ACME", "BETA", "GAMMA"),
    seed: int = 1234,
) -> Workload:
    """Build a reproducible mixed workload of ~n_frames logical frames."""
    import random

    rng = random.Random(seed)
    frames: list[Frame] = []
    seq = 1
    order_id = 1000
    settlement_id = 50_000

    # We will grow positions for a couple of counterparties to exercise the
    # credit red-line, while leaving others comfortably within their line.
    ccy_cycle = list(ccys)
    cp_cycle = list(counterparties)

    def next_seq() -> int:
        nonlocal seq
        s = seq
        seq += 1
        return s

    # Prime some NEW orders, each with a total quantity.
    open_orders: list[dict] = []
    while len(frames) < n_frames // 8:
        order_id += 1
        ccy = ccy_cycle[order_id % len(ccy_cycle)]
        cp = cp_cycle[order_id % len(cp_cycle)]
        side = "B" if (order_id % 2 == 0) else "S"
        total = rng.choice([10, 25, 40, 100, 250, 500])
        note = _make_magic_laden_note() if (order_id % 7 == 0) else _var_note(order_id)
        nested = _embedded_payload() if (order_id % 11 == 0) else _nested_blob(order_id)
        f = Frame(
            kind=FrameKind.NEW,
            seq=next_seq(),
            order_id=order_id,
            total_qty=total,
            price=rng.randint(100_000, 200_000),
            side=side,
            ccy=ccy,
            counterparty=cp,
            note=note,
            nested=nested,
        )
        frames.append(f)
        open_orders.append(
            {"order_id": order_id, "total": total, "filled": 0,
             "side": side, "ccy": ccy, "cp": cp}
        )

    # Now emit fills + occasional cancels + quotes until we reach n_frames logical.
    while len(frames) < n_frames:
        roll = rng.random()
        if not open_orders:
            # replenish
            order_id += 1
            ccy = ccy_cycle[order_id % len(ccy_cycle)]
            cp = cp_cycle[order_id % len(cp_cycle)]
            f = Frame(kind=FrameKind.NEW, seq=next_seq(), order_id=order_id,
                      total_qty=rng.choice([10, 25, 40]),
                      price=rng.randint(100_000, 200_000),
                      side="B", ccy=ccy, counterparty=cp)
            frames.append(f)
            open_orders.append({"order_id": order_id, "total": f.total_qty,
                                "filled": 0, "side": "B", "ccy": ccy, "cp": cp})
            continue

        oo = open_orders[0]
        remaining = oo["total"] - oo["filled"]
        # attach a variable-length payload to every frame so the stream is the
        # "fixed header + variable nested payload" shape the channel carries
        extra = dict(note=_var_note(seq), nested=_nested_blob(seq))
        if seq % 23 == 0:
            extra["note"] = MAGIC * 2 + _var_note(seq + 1)

        if roll < 0.12:
            # quote preview — must never touch position/quota
            f = Frame(
                kind=FrameKind.QUOTE,
                seq=next_seq(),
                order_id=oo["order_id"],
                price=rng.randint(100_000, 200_000),
                side=oo["side"],
                ccy=oo["ccy"],
                counterparty=oo["cp"],
                **extra,
            )
            frames.append(f)
        elif roll < 0.55 and remaining > 0:
            # partial fill
            qty = rng.randint(1, remaining) if remaining > 1 else remaining
            f = Frame(
                kind=FrameKind.PARTIAL_FILL,
                seq=next_seq(),
                order_id=oo["order_id"],
                qty=qty,
                price=rng.randint(100_000, 200_000),
                side=oo["side"],
                ccy=oo["ccy"],
                counterparty=oo["cp"],
                **extra,
            )
            frames.append(f)
            oo["filled"] += qty
            if oo["filled"] >= oo["total"]:
                open_orders.pop(0)
        elif roll < 0.70 and remaining > 0:
            # full fill of whatever remains
            f = Frame(
                kind=FrameKind.FULL_FILL,
                seq=next_seq(),
                order_id=oo["order_id"],
                qty=remaining,
                price=rng.randint(100_000, 200_000),
                side=oo["side"],
                ccy=oo["ccy"],
                counterparty=oo["cp"],
                **extra,
            )
            frames.append(f)
            oo["filled"] += remaining
            open_orders.pop(0)
        elif roll < 0.82 and oo["filled"] > 0:
            # CANCEL补帧 *after* partial fills: must close remainder only
            f = Frame(
                kind=FrameKind.CANCEL,
                seq=next_seq(),
                order_id=oo["order_id"],
                qty=oo["filled"],          # reported realised qty
                total_qty=oo["total"],
                ccy=oo["ccy"],
                counterparty=oo["cp"],
                side=oo["side"],
                **extra,
            )
            frames.append(f)
            open_orders.pop(0)
        elif roll < 0.88:
            f = Frame(kind=FrameKind.CANCEL_ACK, seq=next_seq(),
                      order_id=oo["order_id"], ccy=oo["ccy"],
                      counterparty=oo["cp"], **extra)
            frames.append(f)
        else:
            f = Frame(kind=FrameKind.HEARTBEAT, seq=next_seq(),
                      ccy=oo["ccy"], counterparty=oo["cp"], **extra)
            frames.append(f)

    # --- materialise the good stream -----------------------------------
    good_parts: list[bytes] = []
    offsets: list[int] = []
    pos = 0
    for idx, f in enumerate(frames):
        b = encode_frame(f)
        offsets.append(pos)
        pos += len(b)
        good_parts.append(b)
    good_stream = b"".join(good_parts)

    # --- mixed stream: interleave CRC-corrupted frames -----------------
    # Corrupt a deterministic fraction; corrupted frames are placed *before*
    # genuine frames so a working decoder must reject them and immediately
    # relock to the following true frame.
    rng2 = random.Random(seed ^ 0xBEEF)
    mixed_parts: list[bytes] = []
    corrupt_spans: list[tuple[int, int]] = []
    genuine_starts: list[int] = []   # offsets (in the mixed stream) of real frames
    mpos = 0
    n_corrupt = int(len(frames) * corruption_rate)
    corrupt_indices = set(
        rng2.sample(range(len(frames)), min(n_corrupt, len(frames)))
    )
    # Holds reference to which logical frames actually appear in the mixed
    # stream (corrupted variants are NOT expected to decode).
    for idx, f in enumerate(frames):
        if idx in corrupt_indices:
            b = corrupt_crc(encode_frame(f))
            corrupt_spans.append((mpos, mpos + len(b)))
            mixed_parts.append(b)
            mpos += len(b)
        genuine_starts.append(mpos)
        b = encode_frame(f)
        mixed_parts.append(b)
        mpos += len(b)
    mixed_stream = b"".join(mixed_parts)

    # resume offset: start of a *genuine* frame roughly 2/3 through the mixed
    # stream (must be a real frame boundary, not a corrupted-frame boundary).
    target = len(mixed_stream) * 2 // 3
    ra = next((off for off in genuine_starts if off >= target),
              genuine_starts[-1])

    return Workload(
        frames=frames,
        good_bytes=good_stream,
        mixed_bytes=mixed_stream,
        corrupt_spans=corrupt_spans,
        resume_offset=ra,
    )


# ---------------------------------------------------------------------------
# Driver: timings, memory, resume, clearing
# ---------------------------------------------------------------------------


def decode_bytes(data: bytes, *, chunk: int = 65536, track_resume=False):
    dec = StreamDecoder(track_resume_offsets=track_resume)
    out = []
    for i in range(0, len(data), chunk):
        out.extend(dec.feed(data[i:i + chunk]))
    dec.finish()
    return dec, out


def decode_byte_by_byte(data: bytes):
    dec = StreamDecoder(track_resume_offsets=False)
    out = []
    feed_one = dec.feed_one
    for b in data:
        got = feed_one(b)
        if got:
            out.extend(got)
    dec.finish()
    return dec, out


def _peak_memory_mb() -> float:
    # RSS from /proc where available, else tracemalloc fallback handled by caller
    try:
        with open("/proc/self/statm", "r") as fh:
            fields = fh.read().split()
        rss_pages = int(fields[1])
        page = os.sysconf("SC_PAGE_SIZE")
        return rss_pages * page / (1024 * 1024)
    except Exception:
        return -1.0


def run_report(*, n_frames=35_000, chunk=65536) -> dict:
    wl = build_workload(n_frames=n_frames)
    report: dict = {
        "n_logical_frames": len(wl.frames),
        "good_stream_bytes": len(wl.good_bytes),
        "mixed_stream_bytes": len(wl.mixed_bytes),
        "corrupt_frames": len(wl.corrupt_spans),
        "bytes_per_frame": round(len(wl.good_bytes) / max(1, len(wl.frames)), 2),
    }

    # ---- long-chunk decode: streaming consumer, no frame-list retention ---
    # This is the headline timing/memory path: frames are applied to the ledger
    # and dropped as they arrive, so peak memory stays bounded.
    gc.collect()
    rss_before = _peak_memory_mb()
    t0 = time.perf_counter()
    dec = StreamDecoder(track_resume_offsets=True)
    led = PositionLedger()
    data = wl.mixed_bytes
    n_out = 0
    for i in range(0, len(data), chunk):
        for d in dec.feed(data[i:i + chunk]):
            led.apply(d.frame)
            n_out += 1
    dec.finish()
    t_mixed = time.perf_counter() - t0
    rss_peakish = _peak_memory_mb()
    diag = dec.diagnostics()
    report["long_chunk_seconds"] = round(t_mixed, 4)
    report["long_chunk_frames"] = n_out
    report["crc_rejected"] = diag["crc_rejected"]
    report["headers_rejected"] = diag["headers_rejected"]
    report["skipped_bytes"] = diag["skipped_bytes"]
    report["resume_offsets"] = diag["resume_offsets"][:20]
    report["resume_count"] = len(diag["resume_offsets"])
    report["first_valid_offset"] = diag["first_valid_offset"]
    report["first_preview_offset"] = diag["first_preview_offset"]
    report["last_resume_offset"] = diag["last_resume_offset"]
    report["rss_mb_streaming"] = round(rss_peakish, 2)
    report["rss_mb_before_decode"] = round(rss_before, 2)
    report["ledger"] = led.snapshot()

    # ---- byte-by-byte decode: stopwatch only (count, no retention) -------
    gc.collect()
    t0 = time.perf_counter()
    dec2 = StreamDecoder(track_resume_offsets=False)
    n_byte = 0
    feed_one = dec2.feed_one
    for b in data:
        if feed_one(b):
            n_byte += 1
    dec2.finish()
    t_byte = time.perf_counter() - t0
    report["byte_by_byte_seconds"] = round(t_byte, 4)
    report["byte_by_byte_frames"] = n_byte
    report["byte_by_byte_crc_rejected"] = dec2.diagnostics()["crc_rejected"]
    report["byte_by_byte_ok"] = n_byte == n_out

    # ---- chunk-split equivalence ----------------------------------------
    report["chunk_equivalence"] = _check_chunk_equivalence(wl.mixed_bytes)

    # ---- resume from offset, no recompute ------------------------------
    report["resume"] = _check_resume(wl)

    # ---- clearing desk ---------------------------------------------------
    report["clearing"] = _clearing_scenario(led)

    return report


def _check_chunk_equivalence(data: bytes) -> dict:
    """All splits must decode to the same valid frames with the same spans."""
    ref_dec, ref = decode_bytes(data, chunk=len(data) if data else 1)
    ref_key = [(d.start, d.end, int(d.kind), d.seq) for d in ref]
    splits = [1, 2, 3, 5, 7, 13, 17, 64, 255, 1024, 4096, len(data) if data else 1]
    mismatches = []
    for c in splits:
        if c <= 0:
            continue
        _, got = decode_bytes(data, chunk=c)
        key = [(d.start, d.end, int(d.kind), d.seq) for d in got]
        if key != ref_key:
            mismatches.append({
                "chunk": c,
                "expected_frames": len(ref_key),
                "got_frames": len(key),
                "first_diff": _first_diff(ref_key, key),
            })
    return {
        "reference_frames": len(ref_key),
        "splits_tested": len(splits),
        "mismatches": mismatches,
        "ok": not mismatches,
    }


def _first_diff(a, b):
    for i in range(min(len(a), len(b))):
        if a[i] != b[i]:
            return {"index": i, "expected": a[i], "got": b[i]}
    if len(a) != len(b):
        return {"index": min(len(a), len(b)), "expected_len": len(a), "got_len": len(b)}
    return None


def _check_resume(wl: Workload) -> dict:
    """Feed the stream up to the resume offset, then a second decoder from the
    offset; the suffix must yield the same frames with no recomputed positions.

    Positions from the first decoder are booked; replaying the suffix must be
    idempotent for any frame already applied (seq-dedup) and produce no spurious
    position change for frames whose effects were already counted.
    """
    ra = wl.resume_offset
    prefix = wl.mixed_bytes[:ra]
    suffix = wl.mixed_bytes[ra:]

    dec1, out1 = decode_bytes(prefix, chunk=65536)
    led = PositionLedger()
    for d in out1:
        led.apply(d.frame)
    pos_after_prefix = dict(led.book.net)

    # Second decoder reads the suffix only ("断开重读" from the byte offset).
    dec2, out2 = decode_bytes(suffix, chunk=65536, track_resume=False)
    # Apply suffix on a *fresh* ledger to show the suffix is self-consistent,
    # and on the continued ledger to show no double-count (idempotent by seq).
    led2 = PositionLedger()
    for d in out2:
        led2.apply(d.frame)

    continued = PositionLedger()
    for d in out1:
        continued.apply(d.frame)
    for d in out2:
        continued.apply(d.frame)
    net_continued = dict(continued.book.net)
    duplicates = continued.ignored_duplicates

    # full-stream net for comparison
    _, out_full = decode_bytes(wl.mixed_bytes, chunk=65536)
    full = PositionLedger()
    for d in out_full:
        full.apply(d.frame)

    return {
        "resume_offset": ra,
        "prefix_bytes": len(prefix),
        "prefix_frames": len(out1),
        "suffix_frames": len(out2),
        "suffix_first_start": (out2[0].start + ra) if out2 else None,
        "position_after_prefix": pos_after_prefix,
        "position_after_continue": net_continued,
        "position_full": dict(full.book.net),
        "resume_equals_full": net_continued == dict(full.book.net),
        "duplicates_skipped": duplicates,
        "suffix_selfconsistent": dict(led2.book.net),
    }


def _clearing_scenario(led: PositionLedger) -> dict:
    """Self-contained clearing-console exercise.

    We drive a dedicated ledger (separate from the big decode) through a known
    fill sequence so the verdict transitions are exact and reproducible:

      * settlement 1 — cleared while accumulated is *within* the credit line
        (verdict: released);
      * the *same* settlement 1 concept, after more fills push accumulated past
        the red-line — clearing it again flips to reject (credit_limit_exceeded)
        while the confirmed net position is left untouched;
      * a sibling currency that is neither halted nor short of credit clears
        smoothly;
      * turning on that sibling's currency-halt switch, and *lowering* the
        counterparty credit, each stop the next clearing on the spot without
        moving any compliant position;
      * a sealed certificate stays byte-identical after a later cancel.
    """
    from .protocol import Frame, FrameKind

    book = PositionLedger()
    desk = ClearingDesk(book)
    desk.register("ACME", credit_limit=1_000)
    desk.register("GAMMA", credit_limit=10**9)

    def fill(order, qty, ccy="USD", cp="ACME", side="B", kind=FrameKind.PARTIAL_FILL):
        book.apply(Frame(kind=kind, seq=0, order_id=order, qty=qty,
                         total_qty=10**9, side=side, ccy=ccy, counterparty=cp))

    decisions = []

    # --- USD / ACME: cross the red-line in two stages -------------------
    fill(1, 600, ccy="USD", cp="ACME")            # accumulated 600 <= 1000
    accumulated = book.realised("USD")
    try:
        cert = desk.clear(101, "ACME", "USD", accumulated=accumulated)
        decisions.append({"settlement": 101, "ccy": "USD", "verdict": "released",
                          "accumulated": accumulated,
                          "certificate": cert.as_dict()})
    except ClearingRejected as e:
        decisions.append({"settlement": 101, "ccy": "USD", "verdict": "rejected",
                          "reason": e.reason, "detail": e.detail})

    net_before = book.position("USD")
    fill(2, 800, ccy="USD", cp="ACME")            # accumulated 1400 > 1000
    accumulated = book.realised("USD")
    try:
        cert = desk.clear(102, "ACME", "USD", accumulated=accumulated)
        decisions.append({"settlement": 102, "ccy": "USD", "verdict": "released",
                          "accumulated": accumulated,
                          "certificate": cert.as_dict()})
    except ClearingRejected as e:
        decisions.append({"settlement": 102, "ccy": "USD", "verdict": "rejected",
                          "reason": e.reason, "detail": e.detail,
                          "position_unchanged": book.position("USD") == net_before})

    # --- EUR / GAMMA: ample credit, unhalted -> clears -----------------
    fill(3, 40, ccy="EUR", cp="GAMMA", side="S")
    eur_net = book.position("EUR")
    try:
        cert = desk.clear(201, "GAMMA", "EUR", accumulated=book.realised("EUR"))
        decisions.append({"settlement": 201, "ccy": "EUR", "verdict": "released",
                          "certificate": cert.as_dict()})
    except ClearingRejected as e:  # pragma: no cover
        decisions.append({"settlement": 201, "ccy": "EUR", "verdict": "rejected",
                          "reason": e.reason, "detail": e.detail})

    # --- halt EUR: next clearing stopped on the spot, position untouched -
    desk.halt("EUR")
    eur_before = book.position("EUR")
    try:
        cert = desk.clear(202, "GAMMA", "EUR", accumulated=1)
        decisions.append({"settlement": 202, "ccy": "EUR", "verdict": "released",
                          "certificate": cert.as_dict()})
    except ClearingRejected as e:
        decisions.append({"settlement": 202, "ccy": "EUR", "verdict": "rejected",
                          "reason": e.reason, "detail": e.detail,
                          "position_untouched": book.position("EUR") == eur_before})

    # --- shrink ACME credit: stop even though position is unchanged ----
    desk.register("ACME", credit_limit=10**9)      # temporarily generous
    try:
        desk.clear(103, "ACME", "USD", accumulated=100)
    except ClearingRejected:  # pragma: no cover
        pass
    usd_before = book.position("USD")
    desk.lower_credit("ACME", max(10, book.realised("USD") // 2))
    try:
        cert = desk.clear(104, "ACME", "USD", accumulated=book.realised("USD"))
        decisions.append({"settlement": 104, "ccy": "USD", "verdict": "released",
                          "certificate": cert.as_dict()})
    except ClearingRejected as e:
        decisions.append({"settlement": 104, "ccy": "USD", "verdict": "rejected",
                          "reason": e.reason, "detail": e.detail,
                          "position_unchanged": book.position("USD") == usd_before})

    # --- immutability: a late cancel must not rewrite a sealed cert ----
    sealed = desk.certificate(101)
    sealed_snapshot = sealed.as_dict() if sealed else None
    book.apply(Frame(kind=FrameKind.CANCEL, order_id=999999, total_qty=0))
    sealed_after = desk.certificate(101)
    sealed_immutable = (sealed_snapshot == (sealed_after.as_dict() if sealed_after else None))

    return {
        "realised_by_ccy": {c: book.realised(c) for c in book.book.realised_gross},
        "net_by_ccy": dict(book.book.net),
        "decisions": decisions,
        "halted_ccys": sorted(desk.halted),
        "sealed_immutable": sealed_immutable,
        "certificates": desk.certificates_snapshot(),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="fxstream scenario driver")
    ap.add_argument("--all", action="store_true", help="emit the full JSON report")
    ap.add_argument("--frames", type=int, default=35_000)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    report = run_report(n_frames=args.frames)
    text = json.dumps(report, indent=2, default=str)
    if args.out:
        with open(args.out, "w") as fh:
            fh.write(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
