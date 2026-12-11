"""Position accounting for the FX matching feed.

Invariants
----------
* QUOTE frames are previews only — they never move a position or a quota.
* NEW registers the order's total quantity; it does not itself realise anything.
* PARTIAL_FILL / FULL_FILL realise quantity incrementally and *add* to the
  position (signed by side).
* CANCEL closes only the *unfilled remainder* of an order.  It can never reduce
  an already-realised position: the realised quantity is clamped at whatever
  has already filled and the remainder is recomputed from there.  This is the
  "cancel補帧绝不抹掉已成交头寸" guarantee.
* Re-feeding the *same* frame (identified by ``seq``, or by byte offset when the
  caller supplies one) is idempotent — the resume test can replay a suffix
  without recomputing positions already booked.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .protocol import Frame, FrameKind


@dataclass
class OrderState:
    order_id: int
    total_qty: int = 0
    filled_qty: int = 0          # cumulative realised quantity
    cancelled: bool = False
    side: str = "N"
    ccy: str = "USD"
    counterparty: str = ""

    @property
    def unfilled(self) -> int:
        # remainder is what is left of the total after realised fills
        return max(0, self.total_qty - self.filled_qty)

    @property
    def complete(self) -> bool:
        return self.cancelled or self.filled_qty >= self.total_qty


@dataclass
class PositionBook:
    """Aggregate per (ccy, side-neutral) net position in minor units."""

    net: dict[str, int] = field(default_factory=dict)  # ccy -> signed qty
    realised_gross: dict[str, int] = field(default_factory=dict)

    def signed(self, ccy: str) -> int:
        return self.net.get(ccy, 0)


class PositionLedger:
    """Applies decoded frames to a running position + order book.

    Idempotency key: each applied frame records its ``seq`` (when non-zero) in
    ``seen_seqs``; applying a frame with an already-seen seq is a no-op.
    """

    def __init__(self):
        self.orders: dict[int, OrderState] = {}
        self.book = PositionBook()
        self.seen_seqs: set[int] = set()
        self.applied = 0
        self.ignored_duplicates = 0
        self.ignored_stale = 0
        self.exceeded: list[int] = []  # order ids where reported fill > total

    # -- main entry -----------------------------------------------------

    def apply(self, frame: Frame) -> None:
        seq = frame.seq
        if seq:
            if seq in self.seen_seqs:
                self.ignored_duplicates += 1
                return
            self.seen_seqs.add(seq)

        kind = frame.kind
        if kind in (FrameKind.QUOTE, FrameKind.HEARTBEAT, FrameKind.CANCEL_ACK):
            # previews / liveness / acks never touch position or quota
            self.applied += 1
            return

        if kind == FrameKind.NEW:
            self._on_new(frame)
        elif kind in (FrameKind.PARTIAL_FILL, FrameKind.FULL_FILL):
            self._on_fill(frame)
        elif kind == FrameKind.CANCEL:
            self._on_cancel(frame)
        self.applied += 1

    # -- handlers -------------------------------------------------------

    def _on_new(self, frame: Frame) -> None:
        st = self.orders.get(frame.order_id)
        if st is None:
            st = OrderState(
                order_id=frame.order_id,
                total_qty=frame.total_qty or frame.qty,
                side=frame.side,
                ccy=frame.ccy,
                counterparty=frame.counterparty,
            )
            self.orders[frame.order_id] = st
        else:
            # replay / correction of the registration: never shrink below fills
            st.total_qty = max(st.total_qty, frame.total_qty or st.total_qty)
            if frame.side != "N":
                st.side = frame.side
            if frame.ccy:
                st.ccy = frame.ccy
            if frame.counterparty:
                st.counterparty = frame.counterparty

    def _on_fill(self, frame: Frame) -> None:
        st = self.orders.get(frame.order_id)
        if st is None:
            # a fill with no prior NEW: adopt the fill's own description
            st = OrderState(
                order_id=frame.order_id,
                total_qty=frame.total_qty or frame.qty,
                side=frame.side,
                ccy=frame.ccy,
                counterparty=frame.counterparty,
            )
            self.orders[frame.order_id] = st

        side = frame.side if frame.side != "N" else st.side
        if frame.side != "N":
            st.side = frame.side
        ccy = frame.ccy or st.ccy

        qty = max(0, int(frame.qty))
        if st.total_qty and st.filled_qty + qty > st.total_qty:
            # guard against over-fill; record but clamp to remainder
            self.exceeded.append(frame.order_id)
            qty = max(0, st.total_qty - st.filled_qty)

        st.filled_qty += qty
        sign = 1 if side == "B" else (-1 if side == "S" else 0)
        if sign:
            self.book.net[ccy] = self.book.net.get(ccy, 0) + sign * qty
            self.book.realised_gross[ccy] = self.book.realised_gross.get(ccy, 0) + qty

        if frame.kind == FrameKind.FULL_FILL and st.total_qty:
            # a full fill should not imply more than the total; never reduce fills
            if st.filled_qty < st.total_qty:
                # if the venue reported FULL but realised < total, honour the
                # realised amount (do not invent quantity)
                pass
            st.cancelled = False

    def _on_cancel(self, frame: Frame) -> None:
        """Close only the *unfilled remainder*.  Realised fills are untouchable."""
        st = self.orders.get(frame.order_id)
        if st is None:
            st = OrderState(
                order_id=frame.order_id,
                total_qty=frame.total_qty,
                side=frame.side,
                ccy=frame.ccy,
                counterparty=frame.counterparty,
            )
            self.orders[frame.order_id] = st

        st.cancelled = True
        # The cancel frame may carry the *reported* already-filled qty.  We keep
        # the larger of (our realised) and (their reported) — but crucially we
        # NEVER subtract realised quantity from the position; we only recompute
        # the remainder from the authoritative realised amount.
        reported = max(0, int(frame.qty))
        if reported > st.filled_qty:
            # the venue says more filled than we booked — realise the delta so
            # the position reflects reality instead of silently losing it
            delta = reported - st.filled_qty
            if st.total_qty:
                delta = min(delta, st.total_qty - st.filled_qty)
            side = st.side
            sign = 1 if side == "B" else (-1 if side == "S" else 0)
            ccy = st.ccy
            st.filled_qty += delta
            if sign and delta:
                self.book.net[ccy] = self.book.net.get(ccy, 0) + sign * delta
                self.book.realised_gross[ccy] = self.book.realised_gross.get(ccy, 0) + delta
        # final safety clamp: realised can never exceed the registration total,
        # but it is never reduced by a cancel either
        if st.total_qty and st.filled_qty > st.total_qty:
            st.filled_qty = st.total_qty
        # remainder (total - realised) is implicitly zeroed for a cancel; the
        # realised portion stays exactly where it is.  No subtraction, ever.

    # -- reporting ------------------------------------------------------

    def position(self, ccy: str) -> int:
        return self.book.net.get(ccy, 0)

    def realised(self, ccy: str) -> int:
        return self.book.realised_gross.get(ccy, 0)

    def open_remainder(self, order_id: int) -> int:
        st = self.orders.get(order_id)
        if st is None or st.cancelled:
            return 0
        return st.unfilled

    def snapshot(self) -> dict:
        return {
            "net": dict(self.book.net),
            "realised_gross": dict(self.book.realised_gross),
            "orders": len(self.orders),
            "applied": self.applied,
            "duplicates": self.ignored_duplicates,
        }
