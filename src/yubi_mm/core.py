"""Shared value types.

Design rule: every price is an *integer number of ticks* and every size an
*integer number of lots*. Money (cash) is therefore exact integer arithmetic;
floats exist only in the strategy's beliefs and in the simulator's latent price.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple, Optional, Protocol

BUY = 1
SELL = -1


class Trade(NamedTuple):
    """A public print. `aggressor` is +1 if the buyer initiated."""
    step: int
    px: int
    qty: int
    aggressor: int


class Fill(NamedTuple):
    """A private execution report. `side` is from the owner's perspective."""
    step: int
    oid: int          # 0 for aggressive (IOC / marketable) executions
    side: int
    px: int
    qty: int


class Level(NamedTuple):
    px: int
    qty: int


@dataclass(frozen=True, slots=True)
class Quote:
    px: int
    qty: int


@dataclass(frozen=True, slots=True)
class Decision:
    """Declarative strategy output: the quotes I want resting *now*.

    The order manager reconciles this against live orders (keeping queue
    priority when nothing changed), so strategies never juggle order ids.
    `take_*` is an optional immediate (IOC) order, used only to cut inventory.
    """
    bid: Optional[Quote] = None
    ask: Optional[Quote] = None
    take_side: int = 0
    take_qty: int = 0


@dataclass(slots=True)
class Observation:
    step: int
    bids: tuple          # tuple[Level, ...] best first
    asks: tuple
    trades: tuple        # public tape since last observation
    fills: tuple         # my executions since last observation
    position: int
    cash: int
    my_bid: Optional[Quote]   # my resting quote (remaining qty)
    my_ask: Optional[Quote]

    @property
    def best_bid(self) -> Optional[int]:
        return self.bids[0].px if self.bids else None

    @property
    def best_ask(self) -> Optional[int]:
        return self.asks[0].px if self.asks else None

    @property
    def mid(self) -> Optional[float]:
        if self.bids and self.asks:
            return 0.5 * (self.bids[0].px + self.asks[0].px)
        return None


class Strategy(Protocol):
    """The only interface a competing agent has to implement."""
    name: str

    def decide(self, obs: Observation) -> Decision: ...
