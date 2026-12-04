"""ShieldMM: inventory-aware market maker with layered adverse-selection defence.

Quote = Avellaneda-Stoikov reservation price/spread, then *learned* defences:

  D1 impact-adjusted fair value   f = mid + lambda_hat * OFI      (online, forgetting LS, signed)
  D2 realised-markout spread      add-on per side from EWMA of post-fill markouts
  D3 flow-toxicity widening/pull  VPIN-style imbalance z-score on *executed* volume
  D4 inventory control            skew, size shrink, passive->IOC unwind
  D5 Glosten-Milgrom spread       half-spread >= E[mid move | taker side], from every public print
  D6 marginal-lot sizing          lot k shown only if takers of size >= k leave edge
  D7 predicted-move pull          no resting quote in the path of a move D1 itself forecasts

Signals come only from executed trades and our own fills (costly to fake), never from
displayed depth (free to spoof). Nothing is scenario-specific: every coefficient that
matters (lambda_hat, per-side markout, toxicity baseline) is estimated online.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, replace

from .core import Decision, Observation, Quote


@dataclass(frozen=True)
class ShieldParams:
    # sizing / limits
    base_qty: int = 3
    max_pos: int = 20
    unwind_frac: float = 0.8
    unwind_to_frac: float = 0.5
    # Avellaneda-Stoikov
    gamma: float = 0.10
    k: float = 1.2
    horizon: float = 25.0
    min_edge: float = 0.6
    half_scale: float = 0.7        # AS half-spread is a *preference*; competition caps it
    vol_alpha: float = 0.03
    # D1 impact model
    ofi_decay: float = 0.7
    rls_forget: float = 0.998
    rls_h: int = 4
    lam_max: float = 1.5
    lam_min: float = -1.5           # signed: D1 predicts the NEXT move; transient pushes revert (red-team fix)
    rls_prior: float = 1.0          # ridge shrinkage: noise-only regimes => lambda ~ 0
    # D2 markout
    markout_h: int = 6
    markout_alpha: float = 0.05
    markout_target: float = 0.0
    markout_kappa: float = 1.0
    markout_cap: float = 4.0
    markout_recover: float = 0.02   # no fills => no evidence: add-on decays back to neutral
    # D3 toxicity
    vpin_window: int = 20
    z_alpha: float = 0.01
    z_widen: float = 1.5
    z_pull: float = 3.5
    tox_kappa: float = 0.7
    pull_cooldown: int = 6
    # feed integrity: a gap in observations means I missed trades/fills -> my state is suspect
    degraded_steps: int = 10
    degraded_widen: float = 1.0
    explain: bool = False           # per-decision attribution (~8 us); on for `yubi_mm explain`
    penny_ticks: int = 1            # improve the best other quote by this much (0 = join)
    hysteresis: int = 2            # re-price a *better* quote only if >= this many ticks away
    # ablation switches
    use_impact: bool = True
    use_markout: bool = True
    use_toxicity: bool = True
    use_unwind: bool = True
    # D5 Glosten-Milgrom break-even spread from MARKET-WIDE markouts (every public print)
    use_gm: bool = True
    gm_h: int = 6
    gm_alpha: float = 0.03          # EWMA weight per lot
    gm_margin: float = 0.0          # ticks of profit required above break-even
    gm_recover: float = 0.005
    # D6 marginal-lot sizing: lot k of my quote only fills against takers of size >= k,
    # so quote lot k only if E[move | taker size >= k] leaves >= lot_margin ticks of edge
    use_lot_sizing: bool = True
    max_lots: int = 8
    lot_decay: float = 0.995
    lot_prior: float = 4.0          # pseudo-lots at zero information (shrinkage)
    lot_margin: float = 0.2
    # D7 (found by the attack search, exploit.py): momentum ignition pumps the price, then strikes back
    # through any resting quote. D1 already forecasts that reversal; don't stand in its way.
    use_pred_pull: bool = True
    pred_pull: float = 2.0          # ticks of forecast move (|lambda_hat * OFI|) that empties that side


class ShieldMM:
    name = "shield_mm"

    def __init__(self, params: ShieldParams = ShieldParams(), name: str | None = None):
        self.p = params
        if name:
            self.name = name
        self.prev_mid = None
        self.var = 0.2
        # sigma^2 is measured over the SAME horizon the inventory skew charges for (gamma*sigma^2*H):
        # a pump that reverts within H is no risk to inventory held for H (attack search finding)
        self._mids: deque = deque(maxlen=int(round(params.horizon)) + 1)
        # D1
        self.ofi = 0.0
        self.sxx, self.sxy, self.lam = 1e-3, 0.0, 0.0
        self._rls_q: deque = deque()
        # D2
        self._mo_q: deque = deque()
        self.edge_ewma = {1: params.markout_target, -1: params.markout_target}
        # D3
        self._win: deque = deque(maxlen=params.vpin_window)
        self.v_mean, self.v_var = 0.2, 0.02
        self.pull_until = {1: -1, -1: -1}
        self.z = 0.0
        self.prev_px = {1: None, -1: None}
        # D5
        self._gm_q: deque = deque()
        self.gm = {1: 0.0, -1: 0.0}     # E[signed mid move | taker side], ticks
        # feed integrity + explainability
        self.last_step = None
        self.degraded_until = -1
        self.feed_alerts = 0
        self.explain: dict = {}
        self.d7_pulled = 0              # side D7 emptied on the last decision (+1 bid, -1 ask), for explain
        # D6: per taker side, per size threshold k: decayed sums of (weight, signed move)
        K = params.max_lots
        self._lot_n = {1: [0.0] * (K + 1), -1: [0.0] * (K + 1)}
        self._lot_s = {1: [0.0] * (K + 1), -1: [0.0] * (K + 1)}
        self._sweep_q: deque = deque()

    # ---------------------------------------------------------------- venue
    def on_venue(self, venue, limits) -> None:
        """Adopt venue rules: maker fees raise the edge floor (rebates lower it), and my soft
        inventory limits follow the hard one so sizing/unwind stay consistent with the RiskGate."""
        fee_ticks = venue.maker_fee_c / 100
        self.p = replace(self.p, max_pos=limits.max_position,
                         min_edge=max(0.1, self.p.min_edge + fee_ticks),
                         gm_margin=self.p.gm_margin + max(0.0, fee_ticks))

    # ------------------------------------------------------------- signals
    def _update(self, obs: Observation, mid: float) -> None:
        p = self.p
        t = obs.step
        m_before = self.prev_mid if self.prev_mid is not None else mid
        self._mids.append(mid)
        if len(self._mids) == self._mids.maxlen:
            k = self._mids.maxlen - 1
            self.var += p.vol_alpha * ((mid - self._mids[0]) ** 2 / k - self.var)
        self.prev_mid = mid

        # signed executed flow
        buy_v = sum(x.qty for x in obs.trades if x.aggressor > 0)
        sell_v = sum(x.qty for x in obs.trades if x.aggressor < 0)
        self.ofi = p.ofi_decay * self.ofi + (buy_v - sell_v)

        # D1: delayed-label exponentially-weighted least squares, y = mid(t+h)-mid(t), x = OFI(t)
        self._rls_q.append((t, mid, self.ofi))
        while self._rls_q and t - self._rls_q[0][0] >= p.rls_h:
            _, m0, x0 = self._rls_q.popleft()
            y = mid - m0
            self.sxx = p.rls_forget * self.sxx + x0 * x0
            self.sxy = p.rls_forget * self.sxy + x0 * y
            self.lam = min(p.lam_max, max(p.lam_min, self.sxy / (self.sxx + p.rls_prior)))

        # D2: realised markout of my own fills, per side
        for f in obs.fills:
            if f.oid:                                   # passive fills only (adverse selection)
                self._mo_q.append((t + p.markout_h, f.side, f.px, f.qty))
        while self._mo_q and self._mo_q[0][0] <= t:
            _, side, px, qty = self._mo_q.popleft()
            e = side * (mid - px)                       # ticks earned per lot at horizon
            w = min(1.0, p.markout_alpha * qty)
            self.edge_ewma[side] += w * (e - self.edge_ewma[side])

        for side in (1, -1):                            # time decay toward neutral (anti-lock-out)
            self.edge_ewma[side] += p.markout_recover * (p.markout_target - self.edge_ewma[side])

        # D5: information content of ANY trade = taker-signed mid move h steps later,
        # measured from the mid the taker saw. Many more samples than my own fills.
        for x in obs.trades:
            self._gm_q.append((t + p.gm_h, x.aggressor, m_before, x.qty))
        while self._gm_q and self._gm_q[0][0] <= t:
            _, a, m0, qty = self._gm_q.popleft()
            w = min(0.5, p.gm_alpha * qty)
            self.gm[a] += w * (a * (mid - m0) - self.gm[a])
        for a in (1, -1):
            self.gm[a] -= p.gm_recover * self.gm[a]

        # D6: rebuild taker orders from the tape (consecutive same-side prints = one sweep)
        sweeps, cur_a, cur_q = [], 0, 0
        for x in obs.trades:
            if x.aggressor == cur_a:
                cur_q += x.qty
            else:
                if cur_q:
                    sweeps.append((cur_a, cur_q))
                cur_a, cur_q = x.aggressor, x.qty
        if cur_q:
            sweeps.append((cur_a, cur_q))
        for a, q in sweeps:
            self._sweep_q.append((t + p.gm_h, a, m_before, q))
        K = p.max_lots
        for a in (1, -1):
            n, sm = self._lot_n[a], self._lot_s[a]
            for k in range(1, K + 1):
                n[k] *= p.lot_decay
                sm[k] *= p.lot_decay
        while self._sweep_q and self._sweep_q[0][0] <= t:
            _, a, m0, q = self._sweep_q.popleft()
            mv = a * (mid - m0)
            n, sm = self._lot_n[a], self._lot_s[a]
            for k in range(1, min(q, K) + 1):
                n[k] += 1.0
                sm[k] += mv

        # D3: VPIN-style imbalance of executed volume, standardised against its own history
        self._win.append((buy_v, sell_v))
        vb = sum(b for b, _ in self._win)
        vs = sum(s for _, s in self._win)
        tot = vb + vs
        v = abs(vb - vs) / tot if tot > 0 else 0.0
        conf = min(1.0, tot / 12.0)                      # little volume => little evidence
        sd = math.sqrt(max(self.v_var, 1e-4))
        self.z = conf * (v - self.v_mean) / sd
        self.v_var += p.z_alpha * ((v - self.v_mean) ** 2 - self.v_var)
        self.v_mean += p.z_alpha * (v - self.v_mean)
        self.flow_dir = 1 if vb > vs else -1

    # ------------------------------------------------------------- decision
    def decide(self, obs: Observation) -> Decision:
        p = self.p
        # ---- feed integrity: never quote on data I cannot trust -------------------------
        if self.last_step is not None and obs.step <= self.last_step:
            self.feed_alerts += 1                   # replayed / out-of-order packet: ignore it, pull
            self.explain = {"step": obs.step, "reasons": ["stale/duplicate observation -> pull"]}
            return Decision()
        gap = self.last_step is not None and obs.step > self.last_step + 1
        self.last_step = obs.step
        mid = obs.mid
        if mid is None or obs.best_bid >= obs.best_ask:
            self.explain = {"step": obs.step, "reasons": ["one-sided or crossed book -> pull"]}
            return Decision()
        if gap:                                     # missed updates: my fills/flow state is incomplete
            self.feed_alerts += 1
            self.degraded_until = obs.step + p.degraded_steps
        self._update(obs, mid)
        t, q = obs.step, obs.position
        degraded = t < self.degraded_until

        fv = mid + (self.lam * self.ofi if p.use_impact else 0.0)
        s2 = max(self.var, 0.05)
        r = fv - p.gamma * s2 * p.horizon * q                               # inventory skew
        half = max(p.min_edge, p.half_scale * (0.5 * p.gamma * s2 * p.horizon
                                               + math.log(1 + p.gamma / p.k) / p.gamma))

        add = {1: 0.0, -1: 0.0}                                              # +1 = my bid, -1 = my ask
        half_s = {1: half, -1: half}
        if p.use_gm:                               # my ask is hit by buyers (+1), my bid by sellers (-1)
            half_s[-1] = max(half, self.gm[1] + p.gm_margin)
            half_s[1] = max(half, self.gm[-1] + p.gm_margin)
        if p.use_markout:
            for s in (1, -1):
                add[s] += min(p.markout_cap, p.markout_kappa * max(0.0, p.markout_target - self.edge_ewma[s]))
        scale = {1: 1.0, -1: 1.0}
        if p.use_toxicity and self.z > p.z_widen:
            hit = -self.flow_dir                       # buy flow lifts my ask (side -1)
            over = self.z - p.z_widen
            add[hit] += p.tox_kappa * over
            scale[hit] = 1.0 / (1.0 + over)
            if self.z > p.z_pull:
                self.pull_until[hit] = t + p.pull_cooldown

        if degraded:
            add[1] += p.degraded_widen
            add[-1] += p.degraded_widen

        # competitive pricing: penny the best *other* quote if edge still >= minimum
        ob = self._other_best(obs.bids, obs.my_bid)
        oa = self._other_best(obs.asks, obs.my_ask)
        bid = math.floor(r - half_s[1] - add[1])
        ask = math.ceil(r + half_s[-1] + add[-1])
        if ob is not None:
            bid = min(bid, ob + p.penny_ticks)
        if oa is not None:
            ask = max(ask, oa - p.penny_ticks)
        bid, ask = self._hysteresis(1, bid), self._hysteresis(-1, ask)

        if p.use_lot_sizing:                      # D6 caps size per side from marginal-lot edge
            lot_cap = {1: self._lot_cap(-1, r - bid), -1: self._lot_cap(1, ask - r)}
        else:
            lot_cap = {1: p.max_lots, -1: p.max_lots}
        fb = max(0.0, 1 - max(0, q) / (0.8 * p.max_pos))
        fa = max(0.0, 1 + min(0, q) / (0.8 * p.max_pos))
        qb = int(round(p.base_qty * fb * scale[1]))
        qa = int(round(p.base_qty * fa * scale[-1]))
        if fb > 0 and qb == 0:
            qb = 1
        if fa > 0 and qa == 0:
            qa = 1
        qb, qa = min(qb, lot_cap[1]), min(qa, lot_cap[-1])
        if degraded:
            qb, qa = min(qb, 1), min(qa, 1)
        self.d7_pulled = 0
        if p.use_pred_pull and p.use_impact:       # D7: D1 forecasts a large move -> nothing rests in its path
            pred = self.lam * self.ofi
            if pred < -p.pred_pull and qb:
                qb, self.d7_pulled = 0, 1
            elif pred > p.pred_pull and qa:
                qa, self.d7_pulled = 0, -1
        if t < self.pull_until[1]:
            qb = 0
        if t < self.pull_until[-1]:
            qa = 0
        self.prev_px = {1: bid if qb else None, -1: ask if qa else None}

        take_side = take_qty = 0
        if p.use_unwind and abs(q) >= p.unwind_frac * p.max_pos:
            take_side = -1 if q > 0 else 1
            take_qty = abs(q) - int(p.unwind_to_frac * p.max_pos)
        if p.explain:
            self._explain(t, mid, fv, s2, q, r, half, half_s, add, lot_cap, bid, ask, qb, qa, take_qty, degraded)
        return Decision(Quote(bid, qb) if qb else None, Quote(ask, qa) if qa else None,
                        take_side, take_qty)

    def _explain(self, t, mid, fv, s2, q, r, half, half_s, add, lot_cap, bid, ask, qb, qa, take_qty, degraded):
        """Attribution of this decision to each component, for `python -m yubi_mm explain`."""
        p, why = self.p, []
        if degraded:
            why.append("feed gap -> degraded mode (wider, 1 lot)")
        if abs(fv - mid) >= 0.25:
            why.append(f"D1 fair value {fv - mid:+.2f} vs mid (lambda={self.lam:.3f}, OFI={self.ofi:+.1f})")
        for side, name, taker in ((1, "bid", -1), (-1, "ask", 1)):
            if half_s[side] > half + 1e-9:
                why.append(f"D5 {name} half-spread {half_s[side]:.2f} (takers' info {self.gm[taker]:+.2f})")
            if add[side] > 0.05:
                why.append(f"D2/D3 {name} widened +{add[side]:.2f}")
            if lot_cap[side] < p.base_qty:
                why.append(f"D6 {name} size capped at {lot_cap[side]}")
            if t < self.pull_until[side]:
                why.append(f"D3 {name} pulled (VPIN z={self.z:.1f})")
            if self.d7_pulled == side:
                why.append(f"D7 {name} pulled: D1 forecasts {self.lam * self.ofi:+.2f} ticks")
        if abs(q) >= 0.25 * p.max_pos:
            why.append(f"D4 inventory {q:+d} skews reservation by {r - fv:+.2f}")
        if take_qty:
            why.append(f"D4 IOC unwind {take_qty}")
        self.explain = {"step": t, "mid": mid, "fv": fv, "sigma": math.sqrt(s2), "pos": q, "r": r,
                        "bid": (bid, qb), "ask": (ask, qa), "reasons": why}

    # ------------------------------------------------------------- telemetry
    def health(self) -> dict:
        """Read-only snapshot for live monitoring: what a desk charts and alerts on (OPERATIONS.md).
        Every value is internal state the agent already keeps; calling this changes nothing."""
        return {
            "forecast_ticks": self.lam * self.ofi,                 # D1/D7: predicted move
            "lambda": self.lam,
            "toxicity_z": self.z,                                  # D3
            "own_markout_edge": {"bid": self.edge_ewma[1], "ask": self.edge_ewma[-1]},   # D2
            "taker_info_ticks": {"buyers": self.gm[1], "sellers": self.gm[-1]},          # D5
            "sigma_ticks": math.sqrt(self.var),
            "feed_alerts": self.feed_alerts,
            "degraded": self.last_step is not None and self.last_step < self.degraded_until,
            "d7_pulled": {1: "bid", -1: "ask"}.get(self.d7_pulled),
        }

    # --------------------------------------------------------------- helpers
    @staticmethod
    def _other_best(levels, mine):
        for lv in levels:
            qty = lv.qty - (mine.qty if mine and mine.px == lv.px else 0)
            if qty > 0:
                return lv.px
        return None

    def _lot_cap(self, taker: int, dist: float) -> int:
        """Largest k such that every lot 1..k keeps >= lot_margin of edge after expected adverse
        move from takers big enough to reach it. `dist` = my quote's distance from reservation."""
        p = self.p
        n, sm = self._lot_n[taker], self._lot_s[taker]
        k = 0
        while k < p.max_lots:
            exp_move = sm[k + 1] / (n[k + 1] + p.lot_prior)     # shrunk toward 0 when data is thin
            if dist - exp_move < p.lot_margin:
                break
            k += 1
        return max(k, 1)                                          # always show at least one lot

    def _hysteresis(self, side: int, target: int) -> int:
        """Keep an existing price unless the new target is *more defensive* or
        better by >= 2 ticks: cancel/replace burns queue priority."""
        prev = self.prev_px[side]
        if prev is None:
            return target
        worse = target < prev if side == 1 else target > prev
        better_by = (target - prev) if side == 1 else (prev - target)
        return target if (worse or better_by >= self.p.hysteresis) else prev
