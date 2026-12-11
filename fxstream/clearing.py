"""Clearing console: confirms net positions, checks counterparty credit and
currency-halt switches, and issues immutable clearing certificates.

Rules
-----
* A settlement is cleared only if its *accumulated realised position* stays
  within the counterparty's credit line AND the currency is not halted.
* If accumulated fills push past the credit red-line, the verdict flips from
  "release" to "reject (credit limit exceeded)".
* A halted currency, or a counterparty whose credit has been *lowered*, is
  stopped on the spot — even if the position itself did not change.
* A separate, unhalted currency with ample credit continues to clear normally.
* Once a certificate is sealed it is immutable: later cancels / corrections
  cannot rewrite it (historic settlements are frozen).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .ledger import PositionLedger
from .protocol import Frame, FrameKind


class ClearingRejected(Exception):
    """Raised when a settlement is stopped (halt or credit)."""

    def __init__(self, reason: str, detail: dict | None = None):
        super().__init__(reason)
        self.reason = reason
        self.detail = detail or {}


class CreditLimitExceeded(ClearingRejected):
    def __init__(self, detail: dict):
        super().__init__("credit_limit_exceeded", detail)


class CurrencyHalt(ClearingRejected):
    def __init__(self, detail: dict):
        super().__init__("currency_halt", detail)


@dataclass(frozen=True)
class ClearingCertificate:
    settlement_id: int
    counterparty: str
    ccy: str
    net_position: int      # signed net position in this ccy at time of clearing
    accumulated: int       # accumulated realised (gross) for this settlement
    credit_limit: int
    credit_after: int      # remaining credit after this settlement
    issued_at: int         # monotonically increasing sequence
    status: str = "cleared"
    reason: str = ""

    def as_dict(self) -> dict:
        return {
            "settlement_id": self.settlement_id,
            "counterparty": self.counterparty,
            "ccy": self.ccy,
            "net_position": self.net_position,
            "accumulated": self.accumulated,
            "credit_limit": self.credit_limit,
            "credit_after": self.credit_after,
            "issued_at": self.issued_at,
            "status": self.status,
            "reason": self.reason,
        }


@dataclass
class Counterparty:
    name: str
    credit_limit: int
    consumed: int = 0

    @property
    def available(self) -> int:
        return self.credit_limit - self.consumed


class ClearingDesk:
    """Issues clearing certificates and reconciles confirmed net positions."""

    def __init__(self, ledger: PositionLedger | None = None):
        self.ledger = ledger or PositionLedger()
        self.counterparties: dict[str, Counterparty] = {}
        self.halted: set[str] = set()        # halted currencies
        self.certificates: dict[int, ClearingCertificate] = {}
        self._issue_seq = 0
        self.history: list[ClearingCertificate] = []

    # -- configuration --------------------------------------------------

    def register(self, name: str, credit_limit: int) -> Counterparty:
        cp = self.counterparties.get(name)
        if cp is None:
            cp = Counterparty(name=name, credit_limit=int(credit_limit))
            self.counterparties[name] = cp
        else:
            cp.credit_limit = int(credit_limit)
        return cp

    def set_credit(self, name: str, credit_limit: int) -> None:
        cp = self.counterparties.setdefault(
            name, Counterparty(name=name, credit_limit=int(credit_limit))
        )
        cp.credit_limit = int(credit_limit)

    def lower_credit(self, name: str, credit_limit: int) -> None:
        """Shrink a counterparty's credit line (used by the shrink test)."""
        cp = self.counterparties.setdefault(
            name, Counterparty(name=name, credit_limit=int(credit_limit))
        )
        # only ever lower; raising is done via set_credit
        cp.credit_limit = min(cp.credit_limit, int(credit_limit))

    def halt(self, ccy: str) -> None:
        self.halted.add(ccy.upper())

    def resume(self, ccy: str) -> None:
        self.halted.discard(ccy.upper())

    def is_halted(self, ccy: str) -> bool:
        return ccy.upper() in self.halted

    # -- feed -----------------------------------------------------------

    def apply(self, frame: Frame) -> None:
        """Route a frame through the ledger (position side only)."""
        self.ledger.apply(frame)

    def apply_decoded(self, decoded) -> None:
        self.apply(decoded.frame)

    # -- clearing -------------------------------------------------------

    def clear(
        self,
        settlement_id: int,
        counterparty: str,
        ccy: str,
        accumulated: int | None = None,
    ) -> ClearingCertificate:
        """Try to clear one settlement and seal a certificate.

        *accumulated* is the accumulated realised quantity for this settlement;
        default is the ledger's realised gross for this ccy.  A rejected
        settlement never issues a certificate; it raises instead.
        """
        ccy = ccy.upper()
        cp = self.counterparties.get(counterparty)

        if accumulated is None:
            accumulated = self.ledger.realised(ccy)

        # 1) currency halt switch: stop immediately, position untouched
        if self.is_halted(ccy):
            raise CurrencyHalt(
                {
                    "settlement_id": settlement_id,
                    "ccy": ccy,
                    "reason": "currency_halt",
                    "net_position": self.ledger.position(ccy),
                }
            )

        # 2) credit line: the *accumulated* position must stay within the line
        if cp is None:
            raise CreditLimitExceeded(
                {
                    "settlement_id": settlement_id,
                    "counterparty": counterparty,
                    "ccy": ccy,
                    "reason": "unknown_counterparty",
                    "accumulated": accumulated,
                }
            )

        prospective = cp.consumed + max(0, int(accumulated))
        if prospective > cp.credit_limit:
            raise CreditLimitExceeded(
                {
                    "settlement_id": settlement_id,
                    "counterparty": counterparty,
                    "ccy": ccy,
                    "reason": "credit_limit_exceeded",
                    "accumulated": int(accumulated),
                    "credit_limit": cp.credit_limit,
                    "consumed": cp.consumed,
                    "prospective": prospective,
                }
            )

        cp.consumed = prospective
        self._issue_seq += 1
        cert = ClearingCertificate(
            settlement_id=settlement_id,
            counterparty=counterparty,
            ccy=ccy,
            net_position=self.ledger.position(ccy),
            accumulated=int(accumulated),
            credit_limit=cp.credit_limit,
            credit_after=cp.available,
            issued_at=self._issue_seq,
            status="cleared",
        )
        self.certificates[settlement_id] = cert
        self.history.append(cert)
        return cert

    def reconcile(self, ccy: str, expected_net: int) -> dict:
        """Compare a confirmed net position with the counterparty's value."""
        actual = self.ledger.position(ccy)
        return {
            "ccy": ccy,
            "expected_net": expected_net,
            "actual_net": actual,
            "matches": actual == expected_net,
            "realised_gross": self.ledger.realised(ccy),
        }

    def certificate(self, settlement_id: int) -> ClearingCertificate | None:
        return self.certificates.get(settlement_id)

    def certificates_snapshot(self) -> list[dict]:
        # immutable sealed certificates, in issue order
        return [c.as_dict() for c in self.history]
