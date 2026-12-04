"""Matching engine + exact integer accounting.

Every fill moves `px * qty` of cash and `qty` of position between exactly two
accounts, so sum(position) == 0 and sum(cash) == 0 at all times (tested).
A rolling BLAKE2b digest over the fill stream makes runs bit-reproducible
and lets tests assert determinism cheaply.
"""
from __future__ import annotations

import hashlib
from typing import Optional

from .book import Order, OrderBook
from .core import BUY, Fill, Trade


class Account:
    __slots__ = ("pos", "cash", "fee_c")

    def __init__(self) -> None:
        self.pos = 0
        self.cash = 0
        self.fee_c = 0          # fees paid, in centi-ticks (negative = rebates earned); exact integers


VENUE = "VENUE"                 # receives every fee, so fees are conserved too


class Exchange:
    def __init__(self, maker_fee_c: int = 0, taker_fee_c: int = 0) -> None:
        self.maker_fee_c, self.taker_fee_c = maker_fee_c, taker_fee_c   # centi-ticks per lot
        self.book = OrderBook()
        self.accounts: dict[str, Account] = {}
        self.step = 0
        self.tape: list[Trade] = []                  # public prints this step
        self.fill_buf: dict[str, list[Fill]] = {}    # private reports this step
        self.rejects = 0
        self.n_fills = 0
        self._oid = 0
        self._digest = hashlib.blake2b(digest_size=16)

    # --------------------------------------------------------------- helpers
    def account(self, owner: str) -> Account:
        a = self.accounts.get(owner)
        if a is None:
            a = self.accounts[owner] = Account()
            self.fill_buf[owner] = []
        return a

    @property
    def digest(self) -> str:
        return self._digest.hexdigest()

    def drain(self, owner: str) -> tuple:
        buf = self.fill_buf.get(owner)
        if not buf:
            return ()
        out = tuple(buf)
        buf.clear()
        return out

    def _settle(self, agg_owner: str, agg_side: int, passive: Order, px: int, n: int) -> None:
        buyer, seller = (agg_owner, passive.owner) if agg_side == BUY else (passive.owner, agg_owner)
        b, s = self.account(buyer), self.account(seller)
        b.pos += n
        b.cash -= px * n
        s.pos -= n
        s.cash += px * n
        if self.maker_fee_c or self.taker_fee_c:
            self.account(agg_owner).fee_c += self.taker_fee_c * n
            self.account(passive.owner).fee_c += self.maker_fee_c * n
            self.account(VENUE).fee_c -= (self.taker_fee_c + self.maker_fee_c) * n
        self.tape.append(Trade(self.step, px, n, agg_side))
        self.fill_buf[agg_owner].append(Fill(self.step, 0, agg_side, px, n))
        self.fill_buf[passive.owner].append(Fill(self.step, passive.oid, passive.side, px, n))
        self.n_fills += 1
        self._digest.update(f"{self.step},{agg_owner},{passive.owner},{agg_side},{px},{n};".encode())

    # ------------------------------------------------------------------- API
    def limit(self, owner: str, side: int, px: int, qty: int, post_only: bool = False) -> Optional[int]:
        """Place a limit order. Marketable portion executes immediately unless
        `post_only`, in which case a crossing order is rejected (returns None)."""
        if qty <= 0:
            self.rejects += 1
            return None
        self.account(owner)
        opp_best = self.book.best(-side)
        crosses = opp_best is not None and (px >= opp_best if side == BUY else px <= opp_best)
        if crosses:
            if post_only:
                self.rejects += 1
                return None
            filled = self.book.sweep(side, qty, px, owner,
                                     lambda o, p, n: self._settle(owner, side, o, p, n))
            qty -= filled
            if qty == 0:
                return 0
        self._oid += 1
        self.book.add(Order(self._oid, owner, side, px, qty))
        return self._oid

    def market(self, owner: str, side: int, qty: int, limit_px: Optional[int] = None) -> int:
        """Immediate-or-cancel. Returns filled quantity."""
        if qty <= 0:
            return 0
        self.account(owner)
        return self.book.sweep(side, qty, limit_px, owner,
                               lambda o, p, n: self._settle(owner, side, o, p, n))

    def cancel(self, oid: int) -> bool:
        return self.book.cancel(oid)

    def begin_step(self, step: int) -> None:
        self.step = step
        self.tape = []

    # ----------------------------------------------------------- invariants
    def check_conservation(self) -> None:
        assert sum(a.pos for a in self.accounts.values()) == 0, "position not conserved"
        assert sum(a.cash for a in self.accounts.values()) == 0, "cash not conserved"
        assert sum(a.fee_c for a in self.accounts.values()) == 0, "fees not conserved"
        self.book.check()
