"""fxstream — loss-resilient binary stream decoder for cross-border FX matching.

Public surface (stable, used by the console and tests):

    encode_frame(frame) -> bytes
    encode_stream(frames) -> bytes
    StreamDecoder            — incremental, bounded-memory frame decoder
    PositionLedger           — position accounting that never zeroes realized fills
    ClearingDesk             — clearing certificate issuer / position reconciliation

The wire format is documented in ``fxstream.protocol``.
"""

from .protocol import (
    MAGIC,
    Frame,
    FrameKind,
    encode_frame,
    encode_stream,
)
from .decoder import DecodedFrame, StreamDecoder
from .ledger import PositionBook, PositionLedger
from .clearing import (
    ClearingCertificate,
    ClearingDesk,
    ClearingRejected,
    CurrencyHalt,
    CreditLimitExceeded,
)

__all__ = [
    "MAGIC",
    "Frame",
    "FrameKind",
    "encode_frame",
    "encode_stream",
    "DecodedFrame",
    "StreamDecoder",
    "PositionBook",
    "PositionLedger",
    "ClearingCertificate",
    "ClearingDesk",
    "ClearingRejected",
    "CurrencyHalt",
    "CreditLimitExceeded",
]
