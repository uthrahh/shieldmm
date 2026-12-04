"""Self-contained HTML dashboard (inline SVG, zero dependencies)."""
from __future__ import annotations

import html

from .registry import AGENTS
from .scenarios import SCENARIOS
from .world import World

COL = {"fixed_spread": "#9aa0a6", "as_microprice": "#e8a33d", "as_mid": "#a142f4", "shield_mm": "#1a73e8"}


def _line(series, w=560, h=170, pad=34, yfmt="{:.0f}", x0=0):
    """series: list[(label, color, [y...])] sharing the same x grid."""
    ys = [v for _, _, s in series for v in s if v is not None]
    lo, hi = min(ys), max(ys)
    if hi == lo:
        hi = lo + 1
    n = max(len(s) for _, _, s in series)
    sx = lambda i: pad + (w - 1.5 * pad) * i / max(1, n - 1)
    sy = lambda v: h - pad / 1.4 - (h - 1.6 * pad) * (v - lo) / (hi - lo)
    out = [f'<svg viewBox="0 0 {w} {h}" class="chart">']
    for k in range(5):
        v = lo + (hi - lo) * k / 4
        out.append(f'<line x1="{pad}" x2="{w-pad/2}" y1="{sy(v):.1f}" y2="{sy(v):.1f}" stroke="#e5e7eb"/>'
                   f'<text x="{pad-4}" y="{sy(v)+3:.1f}" text-anchor="end" font-size="9" fill="#6b7280">{yfmt.format(v)}</text>')
    out.append(f'<text x="{pad}" y="{h-4}" font-size="9" fill="#6b7280">step {x0}</text>'
               f'<text x="{w-pad/2}" y="{h-4}" font-size="9" text-anchor="end" fill="#6b7280">{x0+n-1}</text>')
    for _label, color, s in series:
        pts, seg = [], []
        for i, v in enumerate(s):
            if v is None:
                if seg:
                    pts.append(seg); seg = []
                continue
            seg.append(f"{sx(i):.1f},{sy(v):.1f}")
        if seg:
            pts.append(seg)
        for sg in pts:
            out.append(f'<polyline points="{" ".join(sg)}" fill="none" stroke="{color}" stroke-width="1.3"/>')
    out.append("</svg>")
    legend = "".join(f'<span><i style="background:{c}"></i>{html.escape(l)}</span>' for l, c, _ in series)
    return "".join(out) + f'<div class="legend">{legend}</div>'


def _bars(rows, w=560, h=24):
    """rows: list[(label, mean, lo, hi, color)] horizontal bars with CI whiskers."""
    m = max(1.0, max(abs(x) for _, mn, lo, hi, _c in rows for x in (mn, lo, hi)))
    mid = w * 0.55
    sx = lambda v: mid + v / m * (w * 0.4)
    out = [f'<svg viewBox="0 0 {w} {h*len(rows)+6}" class="chart">',
           f'<line x1="{mid}" x2="{mid}" y1="0" y2="{h*len(rows)+4}" stroke="#9ca3af"/>']
    for i, (lab, mn, lo, hi, c) in enumerate(rows):
        y = i * h + 4
        out.append(f'<text x="2" y="{y+13}" font-size="10" fill="#374151">{html.escape(lab)}</text>'
                   f'<rect x="{min(mid, sx(mn)):.1f}" y="{y+3}" width="{abs(sx(mn)-mid):.1f}" height="12" fill="{c}"/>'
                   f'<line x1="{sx(lo):.1f}" x2="{sx(hi):.1f}" y1="{y+9}" y2="{y+9}" stroke="#111" stroke-width="1.5"/>'
                   f'<text x="{w-2}" y="{y+13}" font-size="10" text-anchor="end" fill="#111">{mn:+.0f}</text>')
    out.append("</svg>")
    return "".join(out)


def _arena_html(arena: dict | None) -> str:
    if not arena:
        return "<p class='note'>Run <code>python -m yubi_mm arena --tag &lt;tag&gt;</code> then <code>report</code> to add this section.</p>"
    agents = arena["agents"]
    head = "".join(f"<th>{html.escape(a)}</th>" for a in agents)
    rows = ""
    for scen, v in arena["by_scenario"].items():
        best = max(agents, key=lambda a: v["mean_pnl"][a])
        cells = "".join(f"<td style='{'font-weight:700' if a == best else ''}'>{v['mean_pnl'][a]:+.0f}</td>" for a in agents)
        m, lo, hi = v["vs_best_rival"]
        rows += (f"<tr><td>{html.escape(scen)}</td><td></td>{cells}<td>{v['shield_first']*100:.0f}%</td>"
                 f"<td>{m:+.0f} [{lo:+.0f}, {hi:+.0f}]</td></tr>")
    tot = "".join(f"<td><b>{arena['total'][a]:+.0f}</b></td>" for a in agents)
    return (f"<p class='note'>All agents quote in ONE shared order book against the same flow ({len(arena['seeds'])} held-out seeds). "
            f"Bold = best mean PnL in that regime.</p><table><tr><th>regime</th><th></th>{head}<th>ShieldMM 1st</th>"
            f"<th>ShieldMM − best rival [95% CI]</th></tr>{rows}<tr><td><b>TOTAL</b></td><td></td>{tot}<td></td><td></td></tr></table>")


def render(table: dict, paired_vs: dict, trace_scenario: str = "toxic_burst", trace_seed: int = 0,
           title: str = "ShieldMM - Adversarial Market-Making Report", arena: dict | None = None) -> str:
    # one traced episode per main agent (same seed => identical market)
    traced = {}
    for a in ("fixed_spread", "as_microprice", "as_mid", "shield_mm"):
        traced[a] = World(SCENARIOS[trace_scenario], trace_seed, {a: AGENTS[a]()}).run()
    w0 = traced["shield_mm"]
    lo, hi = 560, 760
    price = [("fair value (hidden)", "#111", w0.F[lo:hi]), ("mid", "#9aa0a6", w0.mid[lo:hi]),
             ("ShieldMM bid", "#188038", [b for b, _ in w0.quote_px["shield_mm"][lo:hi]]),
             ("ShieldMM ask", "#d93025", [a for _, a in w0.quote_px["shield_mm"][lo:hi]])]
    eq = [(a, COL[a], traced[a].equity[a]) for a in traced]
    inv = [(a, COL[a], traced[a].pos[a]) for a in traced]

    rows = []
    for scen, by_agent in table.items():
        for a, m in by_agent.items():
            rows.append(f"<tr class='{'hl' if a == 'shield_mm' else ''}'><td>{scen}</td><td>{a}</td>"
                        f"<td>{m['pnl_mean']:+.0f} ± {m['pnl_sd']:.0f}</td><td>{m['pnl_worst']:+.0f}</td>"
                        f"<td>{m['sharpe']:.2f}</td><td>{m['max_dd']:.0f}</td><td>{m['max_abs_pos']}</td>"
                        f"<td>{m['markout']:+.2f}</td><td>{m['kills']}</td></tr>")
    bars = ""
    for base, d in paired_vs.items():
        rs = [(s, v["mean"], v["lo"], v["hi"], "#1a73e8" if v["mean"] >= 0 else "#d93025") for s, v in d.items()]
        bars += f"<h3>ShieldMM minus {html.escape(base)} (paired PnL, 95% bootstrap CI)</h3>" + _bars(rs)
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>{html.escape(title)}</title><style>
body{{font:14px/1.45 system-ui,sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;color:#111}}
h1{{font-size:22px}}h2{{margin-top:32px;border-bottom:1px solid #e5e7eb;padding-bottom:4px}}h3{{font-size:14px;margin:18px 0 4px}}
table{{border-collapse:collapse;width:100%;font-size:12.5px}}td,th{{padding:3px 8px;border-bottom:1px solid #eee;text-align:right}}
td:first-child,td:nth-child(2),th:first-child,th:nth-child(2){{text-align:left}}tr.hl{{background:#eef4ff}}
.chart{{width:100%;max-width:640px}}.legend span{{margin-right:14px;font-size:12px}}.legend i{{display:inline-block;width:10px;height:10px;margin-right:4px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:12px}}.note{{color:#555;font-size:12px}}</style></head><body>
<h1>{html.escape(title)}</h1>
<p class="note">Every number below is regenerated by <code>make run</code>. PnL is mid-marked in ticks×lots; Sharpe is per-episode over
{200}-step blocks; markout = ticks earned per passive lot {6} steps after the fill (negative = adverse selection).</p>
<h2>Scenario leaderboard</h2>
<table><tr><th>scenario</th><th>agent</th><th>PnL mean ± sd</th><th>worst</th><th>Sharpe</th><th>max DD</th><th>max |pos|</th><th>markout</th><th>kill-switch</th></tr>{''.join(rows)}</table>
<h2>Head-to-head arena (tournament format)</h2>{_arena_html(arena)}
<h2>Paired significance (solo, same market for every agent; random_mix = a different randomised market per seed)</h2><div class="grid"><div>{bars}</div></div>
<h2>One traced episode: {html.escape(trace_scenario)}, seed {trace_seed}</h2>
<div class="grid"><div><h3>Equity (mid-marked)</h3>{_line(eq)}</div><div><h3>Inventory (lots)</h3>{_line(inv)}</div>
<div><h3>Quotes vs hidden fair value, steps {lo}-{hi} (toxic window starts at 600)</h3>{_line(price, x0=lo, yfmt='{:.1f}')}</div></div>
</body></html>"""
