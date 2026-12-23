"""
Portfolio Risk Dashboard - USD 10m equity portfolio
Run:  pip install -r requirements.txt
      streamlit run app.py
"""
import io
import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from risk_engine import *

st.set_page_config(page_title="Portfolio Risk Dashboard", page_icon="📉", layout="wide")
HERE = os.path.dirname(os.path.abspath(__file__))
C = COLORS
SEQ_BLUE = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
DIVERGING = [[0, "#ec4647"], [0.5, "#efefef"], [1, "#257de0"]]
SECTOR_COLORS = dict(zip(sorted(set(SECTORS.values())),
                         ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647", "#8c8c8c"]))


# ============================================================================ data
@st.cache_data(show_spinner=False)
def load_bundled():
    return load_prices(os.path.join(HERE, "prices.csv"))


@st.cache_data(show_spinner="Downloading latest prices from Yahoo Finance ...", ttl=3600)
def load_live(start):
    import yfinance as yf
    tick = UNIVERSE + [BENCH, RATE_10Y, TBILL]
    df = yf.download(tick, start=start, auto_adjust=True, progress=False)["Close"]
    return df.dropna(how="all").ffill().dropna()


def pct(x, d=1):
    return "–" if pd.isna(x) else f"{x*100:.{d}f}%"


def usd(x):
    return "–" if pd.isna(x) else (f"-${abs(x):,.0f}" if x < 0 else f"${x:,.0f}")


def num(x, d=2, sign=False):
    return "–" if pd.isna(x) else (f"{x:+.{d}f}" if sign else f"{x:.{d}f}")


def fig_layout(fig, h=380, **kw):
    kw.setdefault("hovermode", "x unified")
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.15),
                      template="plotly_white", **kw)
    return fig


# ============================================================================ sidebar
st.sidebar.title("⚙️ Controls")
src = st.sidebar.radio("Price data", ["Bundled dataset (Jan-2022 to Dec-2026)", "Live download (yfinance)"],
                       help="The bundled file is the dataset used in the report. Live mode needs internet and the yfinance package.")
prices = load_bundled()
if src.startswith("Live"):
    try:
        prices = load_live("2022-01-01")
        st.sidebar.success(f"Live data to {prices.index[-1].date()}")
    except Exception as e:  # noqa
        st.sidebar.error(f"Live download failed ({e}). Using bundled data.")
        prices = load_bundled()

VALUE = st.sidebar.number_input("Portfolio value (USD)", 1_000_000, 1_000_000_000, 10_000_000, step=1_000_000)
dmin, dmax = prices.index[0].date(), prices.index[-1].date()
d0, d1 = st.sidebar.slider("Analysis window", min_value=dmin, max_value=dmax, value=(dmin, dmax), format="MMM YYYY")
if (pd.Timestamp(d1) - pd.Timestamp(d0)).days < 365:
    st.sidebar.warning("Window under 1 year - tail statistics will be unreliable.")
prices_w = prices.loc[str(d0):str(d1)]
rets, rf, y10 = split_data(prices_w)
rm = rets[BENCH]

st.sidebar.markdown("---")
st.sidebar.subheader("Portfolios")
revised_mode = st.sidebar.selectbox("Revised portfolio weights",
                                    ["Report weights (rounded ERC)", "Recompute ERC on this window"])
with st.sidebar.expander("✏️ Edit original weights (what-if)"):
    edit = pd.DataFrame({"Weight %": pd.Series(ORIGINAL_WEIGHTS) * 100})
    edit = edit.reindex(UNIVERSE).fillna(0.0)
    edited = st.data_editor(edit, key="w_edit", width="stretch",
                            column_config={"Weight %": st.column_config.NumberColumn(min_value=0.0, max_value=100.0, step=0.5)})
    tot = edited["Weight %"].sum()
    st.caption(f"Sum = {tot:.1f}% (weights are re-scaled to 100%)")

w_orig = normalise((edited["Weight %"] / 100).to_dict()) if tot > 0 else normalise(ORIGINAL_WEIGHTS)
if revised_mode.startswith("Recompute"):
    w_rev = erc_weights(rets, REVISED_TICKERS, max_w=0.10, sector_cap=0.20)
else:
    w_rev = normalise(REVISED_WEIGHTS)

ports = {"Original": port_returns(rets, w_orig), "Revised": port_returns(rets, w_rev), "S&P 500 (SPY)": rm}
M = {k: risk_metrics(v, rm, rf) for k, v in ports.items()}

# ============================================================================ header
st.title("📉 Portfolio Risk Analysis & Stress Testing")
st.caption(f"USD {VALUE/1e6:,.0f}m US large-cap equity portfolio · daily data {rets.index[0].date()} → "
           f"{rets.index[-1].date()} ({len(rets):,} trading days) · benchmark: S&P 500 (SPY) · "
           f"risk-free: 13-week T-bill (avg {pct(M['Original']['Risk-free rate (avg, ann.)'],2)})")

tabs = st.tabs(["🏠 Overview", "📊 Risk metrics", "🧩 Diversification", "🌪️ Stress tests",
                "⚖️ Original vs revised", "🚦 Limits & recommendations", "📚 Method & data"])

# ============================================================================ 1 overview
with tabs[0]:
    view = st.radio("Show cards for", ["Original", "Revised"], horizontal=True, key="ov")
    m, mo = M[view], M["Original"]
    other = M["Revised"] if view == "Original" else M["Original"]
    cards = [("CAGR", "Annualised return (CAGR)", True), ("Volatility", "Annualised volatility", False),
             ("Beta", "Beta vs S&P 500", None), ("Max drawdown", "Maximum drawdown", True),
             ("Sharpe", "Sharpe ratio", True), ("Sortino", "Sortino ratio", True),
             ("1-day VaR 99%", "VaR 99% (1-day, hist.)", False), ("1-day ES 99%", "ES 99% (1-day, hist.)", False)]
    cols = st.columns(4)
    for i, (lab, key, higher_good) in enumerate(cards):
        v, ov = m[key], other[key]
        if key in ("Beta vs S&P 500", "Sharpe ratio", "Sortino ratio"):
            val, delta = f"{v:.2f}", f"{v-ov:+.2f} vs {'revised' if view=='Original' else 'original'}"
        else:
            val, delta = pct(v), f"{(v-ov)*100:+.1f} pts"
        if key.startswith(("VaR", "ES")):
            val += f"  ({usd(v*VALUE)})"
        color = "off" if higher_good is None else ("normal" if higher_good else "inverse")
        cols[i % 4].metric(lab, val, delta, delta_color=color)

    c1, c2 = st.columns([3, 2])
    with c1:
        fig = go.Figure()
        for k, r in ports.items():
            s = (1 + r).cumprod() * VALUE
            fig.add_scatter(x=s.index, y=s, name=k, line=dict(color=C[k], width=2),
                            hovertemplate="%{y:$,.0f}")
        fig.update_yaxes(title="Portfolio value (USD)", tickformat="$,.2s")
        st.plotly_chart(fig_layout(fig, title="Cumulative value"), width="stretch")
    with c2:
        sel = st.radio("Allocation", ["Original", "Revised"], horizontal=True, key="alloc")
        w = w_orig if sel == "Original" else w_rev
        df = pd.DataFrame({"Ticker": w.index, "Weight": w.values, "Sector": [SECTORS[t] for t in w.index],
                           "USD": w.values * VALUE})
        fig = px.sunburst(df, path=["Sector", "Ticker"], values="Weight", color="Sector",
                          color_discrete_map=SECTOR_COLORS)
        fig.update_traces(hovertemplate="%{label}: %{value:.1%}", textinfo="label+percent root")
        st.plotly_chart(fig_layout(fig, h=380, title=f"{sel} allocation by sector"), width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure()
        for k, r in ports.items():
            d = drawdown(r)
            fig.add_scatter(x=d.index, y=d, name=k, line=dict(color=C[k], width=1.6), hovertemplate="%{y:.1%}")
        fig.update_yaxes(tickformat=".0%", title="Drawdown")
        st.plotly_chart(fig_layout(fig, h=330, title="Drawdown from peak"), width="stretch")
    with c2:
        win = st.select_slider("Rolling window (days)", [21, 63, 126, 252], value=63)
        fig = go.Figure()
        for k, r in ports.items():
            v = r.rolling(win).std() * np.sqrt(TRADING_DAYS)
            fig.add_scatter(x=v.index, y=v, name=k, line=dict(color=C[k], width=1.6), hovertemplate="%{y:.1%}")
        fig.update_yaxes(tickformat=".0%", title="Annualised volatility")
        st.plotly_chart(fig_layout(fig, h=330, title=f"Rolling {win}-day volatility"), width="stretch")

# ============================================================================ 2 risk metrics
with tabs[1]:
    tbl = pd.DataFrame(M).loc[[k for k in M["Original"] if not k.startswith("_")]]
    ratio_rows = ["Beta vs S&P 500", "Skewness", "Excess kurtosis", "Sharpe ratio", "Sortino ratio",
                  "Treynor ratio", "Information ratio", "Calmar ratio", "R-squared vs S&P 500"]
    show = tbl.copy().astype(object)
    for r in show.index:
        show.loc[r] = [num(x) if r in ratio_rows else pct(x, 2) for x in tbl.loc[r]]
    dollar_rows = ["VaR 95% (1-day, hist.)", "VaR 99% (1-day, hist.)", "VaR 99% (1-day, Cornish-Fisher)",
                   "ES 95% (1-day, hist.)", "ES 99% (1-day, hist.)", "Maximum drawdown"]
    c1, c2 = st.columns([3, 2])
    with c1:
        st.subheader("Risk & performance metrics")
        st.dataframe(show, width="stretch", height=780)
    with c2:
        st.subheader(f"Dollar risk on USD {VALUE/1e6:,.0f}m")
        dd = (tbl.loc[dollar_rows].astype(float).abs() * VALUE).map(usd)
        st.dataframe(dd, width="stretch")
        st.markdown(f"""
**Reading the tail numbers (original portfolio)**
- On 1 trading day in 100 the portfolio lost at least **{usd(M['Original']['VaR 99% (1-day, hist.)']*VALUE)}**; on those days the average loss was **{usd(M['Original']['ES 99% (1-day, hist.)']*VALUE)}**.
- Excess kurtosis of **{M['Original']['Excess kurtosis']:.1f}** means fat tails: the normal model understates 99% VaR ({pct(M['Original']['VaR 99% (1-day, normal)'],2)} vs {pct(M['Original']['VaR 99% (1-day, hist.)'],2)} historical).
- Worst drawdown **{pct(M['Original']['Maximum drawdown'])}** ({M['Original']['_mdd_peak'].date()} → {M['Original']['_mdd_trough'].date()}).
""")
        st.subheader("Daily return distribution")
        sel = st.selectbox("Portfolio", list(ports), key="hist")
        r = ports[sel]
        fig = go.Figure(go.Histogram(x=r, nbinsx=120, marker_color=C[sel], opacity=0.85, name=sel,
                                     hovertemplate="%{x:.2%}: %{y} days"))
        for lvl, dash in ((0.95, "dash"), (0.99, "dot")):
            v = -np.quantile(r, 1 - lvl)
            fig.add_vline(x=-v, line_dash=dash, line_color="#191919",
                          annotation_text=f"VaR {int(lvl*100)}%", annotation_position="top left")
        fig.update_xaxes(tickformat=".0%")
        st.plotly_chart(fig_layout(fig, h=300, showlegend=False, hovermode="closest"), width="stretch")

    st.subheader("Individual securities")
    stt = stock_table(rets, rf, sorted(set(w_orig.index) | set(w_rev.index)))
    stt["Weight (orig)"] = w_orig.reindex(stt.index).fillna(0)
    stt["Weight (rev)"] = w_rev.reindex(stt.index).fillna(0)
    fmt = {c: "{:.1%}" for c in ["CAGR", "Volatility", "Max drawdown", "VaR 95% (1d)", "Systematic share", "Weight (orig)", "Weight (rev)"]}
    fmt.update({"Beta": "{:.2f}", "Sharpe": "{:.2f}"})
    st.dataframe(stt.style.format(fmt), width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        win = 126
        fig = go.Figure()
        for k in ("Original", "Revised"):
            r = ports[k]
            b = r.rolling(win).cov(rm) / rm.rolling(win).var()
            fig.add_scatter(x=b.index, y=b, name=k, line=dict(color=C[k], width=1.6), hovertemplate="%{y:.2f}")
        fig.add_hline(y=1, line_dash="dot", line_color="#666")
        st.plotly_chart(fig_layout(fig, h=300, title="Rolling 126-day beta vs S&P 500"), width="stretch")
    with c2:
        fig = go.Figure()
        for k, r in ports.items():
            v = -r.rolling(252).quantile(0.01)
            fig.add_scatter(x=v.index, y=v * VALUE, name=k, line=dict(color=C[k], width=1.6), hovertemplate="%{y:$,.0f}")
        fig.update_yaxes(tickformat="$,.2s")
        st.plotly_chart(fig_layout(fig, h=300, title="Rolling 1-year historical 1-day VaR 99% (USD)"), width="stretch")

# ============================================================================ 3 diversification
with tabs[2]:
    which = st.radio("Portfolio", ["Original", "Revised"], horizontal=True, key="div")
    w = w_orig if which == "Original" else w_rev
    rc = risk_contributions(rets.cov(), w)
    ds = diversification_stats(rets, w)
    ss = systematic_split(ports[which], rm)
    cols = st.columns(5)
    cols[0].metric("Effective no. of risk bets", f"{ds['Effective number of risk bets']:.1f}", f"of {len(w)} holdings", delta_color="off")
    cols[1].metric("Diversification ratio", f"{ds['Diversification ratio']:.2f}")
    cols[2].metric("Top-5 share of risk", pct(ds["Top-5 risk contribution"]))
    cols[3].metric("Systematic share of variance", pct(ss["Systematic share"]))
    cols[4].metric("Avg corr: calm → stressed", f"{ds['Avg corr - low-volatility regime']:.2f} → {ds['Avg corr - high-volatility regime']:.2f}")

    c1, c2 = st.columns([1, 1])
    with c1:
        cm = rets[w.index].corr()
        fig = px.imshow(cm, text_auto=".2f", color_continuous_scale=DIVERGING, zmin=-1, zmax=1, aspect="auto")
        fig.update_traces(hovertemplate="%{x} / %{y}: %{z:.2f}<extra></extra>", textfont_size=9)
        st.plotly_chart(fig_layout(fig, h=520, title="Correlation heatmap (daily returns)", hovermode="closest"), width="stretch")
    with c2:
        d = rc.sort_values("% of portfolio risk")
        fig = go.Figure()
        fig.add_bar(y=d.index, x=d["Weight"], orientation="h", name="Capital weight", marker_color="#b6d5f8",
                    hovertemplate="%{y}: %{x:.1%}")
        fig.add_bar(y=d.index, x=d["% of portfolio risk"], orientation="h", name="Share of risk",
                    marker_color=C[which], hovertemplate="%{y}: %{x:.1%}")
        fig.update_xaxes(tickformat=".0%")
        st.plotly_chart(fig_layout(fig, h=520, title="Weight vs Euler risk contribution", barmode="group",
                                   hovermode="closest"), width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        sec = sector_table(w, rc).reset_index()
        fig = go.Figure()
        fig.add_bar(x=sec["Sector"], y=sec["Weight"], name="Weight", marker_color="#b6d5f8", hovertemplate="%{y:.1%}")
        fig.add_bar(x=sec["Sector"], y=sec["Risk share"], name="Risk share", marker_color=C[which], hovertemplate="%{y:.1%}")
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig_layout(fig, h=360, title="Sector concentration: weight vs risk", barmode="group"), width="stretch")
    with c2:
        roll = st.select_slider("Rolling correlation window", [21, 63, 126], value=63, key="rc")
        R = rets[w.index]
        iu = np.triu_indices(len(w), 1)
        rcorr = pd.Series({R.index[i]: R.iloc[i - roll:i].corr().values[iu].mean() for i in range(roll, len(R), 3)})
        fig = go.Figure(go.Scatter(x=rcorr.index, y=rcorr, line=dict(color=C[which], width=1.6), name="Avg corr",
                                   hovertemplate="%{y:.2f}"))
        st.plotly_chart(fig_layout(fig, h=360, title=f"Rolling {roll}-day average pairwise correlation", showlegend=False), width="stretch")

    st.subheader("Systematic vs unsystematic risk")
    c1, c2 = st.columns([1, 2])
    with c1:
        fig = go.Figure(go.Pie(labels=["Systematic (market)", "Unsystematic (stock-specific)"],
                               values=[ss["Systematic variance"], ss["Idiosyncratic variance"]], hole=0.55,
                               marker_colors=[C[which], "#cce3fd"], hovertemplate="%{label}: %{percent}"))
        st.plotly_chart(fig_layout(fig, h=300, title="Share of portfolio variance"), width="stretch")
    with c2:
        cl = ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN"]
        clw = [t for t in cl if t in w.index]
        iu2 = np.triu_indices(len(clw), 1)
        st.markdown(f"""
- **Total volatility {pct(ss['Total vol'])}** = market-driven **{pct(ss['Systematic vol'])}** + stock-specific **{pct(ss['Idiosyncratic vol'])}** (in variance terms {pct(ss['Systematic share'])} is systematic). Diversification has already removed most stock-specific risk; what remains is **market and factor risk that more names alone cannot remove**.
- **Hidden concentration:** the mega-cap growth / AI cluster ({', '.join(clw)}) is **{pct(w[clw].sum())} of capital but {pct(rc.loc[clw,'% of portfolio risk'].sum())} of risk**, with average correlation **{rets[clw].corr().values[iu2].mean():.2f}** among themselves – it behaves like one position.
- **Correlation breakdown:** average pairwise correlation is **{ds['Avg corr - low-volatility regime']:.2f}** in calm markets but **{ds['Avg corr - high-volatility regime']:.2f}** in high-volatility markets – diversification is weakest when it is needed most.
""")

# ============================================================================ 4 stress tests
with tabs[3]:
    st.markdown("Adjust the scenario assumptions; losses update for both portfolios. "
                "Expand each scenario for its method and per-stock impact.")
    c = st.columns(6)
    shock_mkt = c[0].slider("Market shock (S&P 500)", -50, -5, -25, 1, format="%d%%") / 100
    shock_bp = c[1].slider("Rate shock (bp)", 50, 400, 200, 25)
    shock_eps = c[2].slider("Index EPS shock", -40, -5, -20, 1, format="%d%%") / 100
    sector = c[3].selectbox("Crisis sector", sorted(set(SECTORS.values())), index=sorted(set(SECTORS.values())).index("Information Technology"))
    shock_sec = c[4].slider("Sector shock", -60, -10, -35, 1, format="%d%%") / 100
    rho_shift = c[5].slider("Correlation shift to 1", 0.0, 1.0, 0.6, 0.05)
    c = st.columns(6)
    vol_mult = c[0].slider("Crisis vol multiplier", 1.0, 3.0, 1.5, 0.1)
    derate = c[1].slider("P/E compression per beta>1", 0, 30, 10, 1, format="%d%%") / 100
    comb_mkt = c[2].slider("Combined: market leg", -50, -10, -30, 1, format="%d%%") / 100
    comb_bp = c[3].slider("Combined: rate leg (bp)", 0, 400, 200, 25)
    rate_win = c[4].selectbox("Rate-beta window", ["2022-23 hiking cycle", "Full sample"])
    beta_mode = c[5].selectbox("Crash beta", ["Worse of CAPM / downside", "CAPM beta", "Downside beta"])

    full_rets, _, full_y10 = split_data(prices)
    betas = rets.apply(lambda s: np.cov(s, rm)[0, 1] / rm.var())
    dbetas = downside_betas(rets)
    rb = rate_betas(full_rets, full_y10, window=HIKING_WINDOW if rate_win.startswith("2022") else None)

    def crash(w):
        t = stress_market_crash(w, betas, dbetas, shock_mkt)
        a, b = (t.Weight * t["Loss (CAPM beta)"]).sum(), (t.Weight * t["Loss (downside beta)"]).sum()
        return (min(a, b) if beta_mode.startswith("Worse") else a if beta_mode.startswith("CAPM") else b), t

    results, details = {}, {}
    for k, w in (("Original", w_orig), ("Revised", w_rev)):
        l1, t1 = crash(w)
        t2 = stress_rates(w, rb, shock_bp)
        t3 = stress_earnings(w, shock_eps, betas=betas, derate=derate)
        t4 = stress_sector(rets, w, sector, shock_sec)
        t5 = stress_correlation(rets, w, VALUE, rho_shift, vol_mult, 10, 0.99)
        t6 = stress_combined(w, dbetas, rb, comb_mkt, comb_bp)
        short = {"Information Technology": "Tech", "Communication Services": "Comm. svcs", "Consumer Discretionary": "Cons. disc.",
                 "Consumer Staples": "Staples"}.get(sector, sector)
        results[k] = {
            f"Market crash {shock_mkt:.0%}": l1,
            f"Rates +{shock_bp}bp": (t2.Weight * t2.Return).sum(),
            f"Earnings {shock_eps:.0%}": (t3.Weight * t3.Return.astype(float)).sum(),
            f"{short} crisis {shock_sec:.0%}": (t4.Weight * t4.Return.astype(float)).sum(),
            "Corr. breakdown (10d VaR)": -t5.loc["Correlation + volatility", "10-day VaR 99%"],
            "Combined crisis": (t6.Weight * t6.Return).sum(),
        }
        details[k] = (t1, t2, t3, t4, t5, t6)

    res = pd.DataFrame(results)
    res_d = res * VALUE
    c1, c2 = st.columns([1, 1])
    with c1:
        fig = go.Figure()
        for k in ("Original", "Revised"):
            fig.add_bar(y=res_d.index, x=res_d[k], orientation="h", name=k, marker_color=C[k],
                        text=[f"{v/1e6:,.2f}m" for v in res_d[k]], textposition="outside",
                        hovertemplate="%{y}: %{x:$,.0f}")
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(tickformat="$,.2s", title="Estimated loss (USD)", range=[res_d.min().min() * 1.3, 0])
        st.plotly_chart(fig_layout(fig, h=430, title="Scenario losses", barmode="group", hovermode="closest"), width="stretch")
    with c2:
        mfmt = lambda x: f"-${abs(x)/1e6:,.2f}m" if x < 0 else f"${x/1e6:,.2f}m"
        out = pd.DataFrame({"Original": [f"{pct(a)} ({mfmt(b)})" for a, b in zip(res["Original"], res_d["Original"])],
                            "Revised": [f"{pct(a)} ({mfmt(b)})" for a, b in zip(res["Revised"], res_d["Revised"])],
                            "Loss avoided": (res_d["Revised"] - res_d["Original"]).map(mfmt)}, index=res.index)
        st.dataframe(out, width="stretch", column_config={"_index": st.column_config.Column(width="medium")})
        worst = res["Original"].idxmin()
        st.info(f"Worst case for the original portfolio: **{worst}** – {pct(res['Original'][worst])} "
                f"({usd(res_d['Original'][worst])}). The revised portfolio loses {pct(res['Revised'][worst])}.")

    pk = st.radio("Per-stock detail for", ["Original", "Revised"], horizontal=True, key="sd")
    t1, t2, t3, t4, t5, t6 = details[pk]
    with st.expander("1 · Market crash – method & detail"):
        st.markdown("Loss_i = beta_i × market shock. **CAPM beta** uses all days; **downside beta** uses only the worst 10% "
                    "of S&P 500 days, capturing how stocks behave in sell-offs. Defensive names tend to have higher downside than full-sample betas.")
        st.dataframe(t1.style.format("{:.2f}", subset=["Weight", "Beta", "Downside beta"]).format("{:.1%}", subset=["Loss (CAPM beta)", "Loss (downside beta)"]), width="stretch")
    with st.expander("2 · Interest rates – method & detail"):
        st.markdown("Weekly stock returns regressed on weekly changes in the 10-year Treasury yield. The 2022-23 tightening cycle "
                    "is used by default because it is the only sustained rate shock in the sample (10y +3.3pp); full-sample "
                    "betas are much smaller because yields and equities often rose together on growth news after 2023.")
        st.dataframe(t2.style.format("{:.3f}", subset=["Weight", "Rate beta (per +1pp)"]).format("{:.1%}", subset=["Return"]), width="stretch")
    with st.expander("3 · Earnings contraction – method & detail"):
        st.markdown("EPS_i change = index EPS shock × sector sensitivity (cyclicals > 1, defensives < 1). "
                    "Price = (1 + ΔEPS)(1 + ΔP/E) − 1, with P/E compression for stocks whose beta exceeds 1 (growth de-rating).")
        st.dataframe(pd.Series(EARNINGS_SENS, name="EPS sensitivity").to_frame().T, width="stretch")
        st.dataframe(t3, width="stretch")
    with st.expander("4 · Sector crisis – method & detail"):
        st.markdown("Stocks in the crisis sector fall by the shock. Every other stock moves by its regression beta to the "
                    "equal-weighted sector index × shock (the expected spill-over given that sector's fall).")
        st.dataframe(t4, width="stretch")
        allsec = {}
        for s in sorted(set(SECTORS.values())):
            a = stress_sector(rets, w_orig, s, shock_sec); b = stress_sector(rets, w_rev, s, shock_sec)
            allsec[s] = {"Original": (a.Weight * a.Return.astype(float)).sum(), "Revised": (b.Weight * b.Return.astype(float)).sum()}
        st.markdown(f"**Every sector at {shock_sec:.0%}:**")
        st.dataframe(pd.DataFrame(allsec).T.sort_values("Original").style.format("{:.1%}"), width="stretch")
    with st.expander("5 · Correlation breakdown – method & detail"):
        st.markdown(f"Stressed correlation ρ' = ρ + {rho_shift:.2f}·(1 − ρ); volatilities × {vol_mult:.1f}. "
                    "Reported as 10-day 99% parametric VaR. The diversification ratio shows how much of the "
                    "diversification benefit survives.")
        st.dataframe(t5.style.format({"Daily vol": "{:.2%}", "Ann. vol": "{:.1%}", "10-day VaR 99%": "{:.1%}",
                                      "10-day VaR $": "${:,.0f}", "Diversification ratio": "{:.2f}"}), width="stretch")
    with st.expander("6 · Combined economic crisis – method & detail"):
        st.markdown("Stagflationary recession: market leg = downside beta × equity shock; rate leg = **partial** rate beta "
                    "(estimated controlling for the market, so the two legs are not double-counted) × rate shock.")
        st.dataframe(t6.style.format("{:.1%}"), width="stretch")

    st.subheader("Historical replay – current weights through actual sell-offs")
    eps_ = historical_episodes(rm, n=4)
    rows = []
    for a, b, dd in eps_:
        o, s_ = replay(rets, w_orig, a, b); r_, _ = replay(rets, w_rev, a, b)
        rows.append({"From (peak)": a.date(), "To (trough)": b.date(), "S&P 500": pct(s_), "Original": pct(o),
                     "Original $": usd(o * VALUE), "Revised": pct(r_), "Revised $": usd(r_ * VALUE)})
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

# ============================================================================ 5 comparison
with tabs[4]:
    keys = ["Annualised return (CAGR)", "Annualised volatility", "Beta vs S&P 500", "Downside deviation (ann.)",
            "Maximum drawdown", "VaR 99% (1-day, hist.)", "ES 99% (1-day, hist.)", "Sharpe ratio", "Sortino ratio",
            "Calmar ratio", "Tracking error", "Information ratio", "Skewness", "Excess kurtosis"]
    cmp_ = pd.DataFrame({k: [M[k][x] for x in keys] for k in M}, index=keys)
    cmp_["Change (rev − orig)"] = cmp_["Revised"] - cmp_["Original"]
    ratio_like = {"Beta vs S&P 500", "Sharpe ratio", "Sortino ratio", "Calmar ratio", "Information ratio", "Skewness", "Excess kurtosis"}
    disp = cmp_.copy().astype(object)
    for r in disp.index:
        disp.loc[r] = [num(x, sign=True) if (r in ratio_like and j == 3) else num(x) if r in ratio_like
                       else (f"{x*100:+.1f} pts" if j == 3 else pct(x)) for j, x in enumerate(cmp_.loc[r])]
    c1, c2 = st.columns([1, 1])
    with c1:
        st.subheader("Side-by-side metrics")
        st.dataframe(disp, width="stretch", height=530)
    with c2:
        st.subheader("Weights")
        wt = pd.DataFrame({"Original": w_orig, "Revised": w_rev}).fillna(0)
        wt["Sector"] = [SECTORS[t] for t in wt.index]
        wt["Change"] = wt["Revised"] - wt["Original"]
        wt = wt.sort_values("Change")
        fig = go.Figure(go.Bar(x=wt["Change"], y=wt.index, orientation="h",
                               marker_color=[C["Revised"] if v > 0 else C["Original"] for v in wt["Change"]],
                               hovertemplate="%{y}: %{x:+.1%}"))
        fig.update_xaxes(tickformat="+.0%")
        st.plotly_chart(fig_layout(fig, h=520, title="Weight change (revised − original)", showlegend=False, hovermode="closest"), width="stretch")

    st.subheader("Trade-off explorer: blend between original and revised")
    alpha = st.slider("% of capital in the revised portfolio", 0, 100, 50, 10) / 100
    blend_rows = []
    for a in np.linspace(0, 1, 11):
        w = (w_orig.reindex(UNIVERSE).fillna(0) * (1 - a) + w_rev.reindex(UNIVERSE).fillna(0) * a)
        w = w[w > 0]
        mm = risk_metrics(port_returns(rets, w), rm, rf)
        blend_rows.append({"a": a, "CAGR": mm["Annualised return (CAGR)"], "Vol": mm["Annualised volatility"],
                           "MDD": mm["Maximum drawdown"], "Sharpe": mm["Sharpe ratio"], "TE": mm["Tracking error"],
                           "ES99": mm["ES 99% (1-day, hist.)"]})
    bl = pd.DataFrame(blend_rows)
    c1, c2 = st.columns([2, 1])
    with c1:
        fig = go.Figure()
        fig.add_scatter(x=bl.Vol, y=bl.CAGR, mode="lines+markers", line=dict(color="#8c8c8c", width=1),
                        marker=dict(size=8, color="#84b9f3"), name="Blends",
                        customdata=bl.a, hovertemplate="%{customdata:.0%} revised<br>vol %{x:.1%}, CAGR %{y:.1%}")
        sel = bl.iloc[int(round(alpha * 10))]
        fig.add_scatter(x=[sel.Vol], y=[sel.CAGR], mode="markers", marker=dict(size=16, color=C["Revised"], line=dict(width=2, color="white")),
                        name="Selected blend")
        fig.add_scatter(x=[M["S&P 500 (SPY)"]["Annualised volatility"]], y=[M["S&P 500 (SPY)"]["Annualised return (CAGR)"]],
                        mode="markers", marker=dict(size=12, color=C["S&P 500 (SPY)"]), name="S&P 500")
        fig.update_xaxes(tickformat=".0%", title="Volatility"); fig.update_yaxes(tickformat=".0%", title="CAGR")
        st.plotly_chart(fig_layout(fig, h=380, hovermode="closest"), width="stretch")
    with c2:
        st.metric("CAGR", pct(sel.CAGR), f"{(sel.CAGR-bl.CAGR[0])*100:+.1f} pts vs original")
        st.metric("Volatility", pct(sel.Vol), f"{(sel.Vol-bl.Vol[0])*100:+.1f} pts", delta_color="inverse")
        st.metric("Max drawdown", pct(sel.MDD), f"{(sel.MDD-bl.MDD[0])*100:+.1f} pts")
        st.metric("Tracking error vs S&P 500", pct(sel.TE), f"{(sel.TE-bl.TE[0])*100:+.1f} pts", delta_color="inverse")

    st.subheader("Out-of-sample check (avoids hindsight)")
    st.markdown("ERC weights re-estimated using **2022-2024 data only**, then held through **2025-2026**.")
    full_r, full_rf, _ = split_data(prices)
    if full_r.index[-1] > pd.Timestamp("2025-06-30"):
        wtr = erc_weights(full_r, REVISED_TICKERS, max_w=0.10, sector_cap=0.20, train_end="2024-12-31")
        test = full_r.loc["2025-01-01":]
        o = {"Original": risk_metrics(port_returns(test, normalise(ORIGINAL_WEIGHTS)), test[BENCH], full_rf.loc[test.index]),
             "Revised (trained 2022-24)": risk_metrics(port_returns(test, wtr), test[BENCH], full_rf.loc[test.index]),
             "S&P 500": risk_metrics(test[BENCH], test[BENCH], full_rf.loc[test.index])}
        ok = ["Annualised return (CAGR)", "Annualised volatility", "Maximum drawdown", "ES 99% (1-day, hist.)", "Sharpe ratio"]
        od = pd.DataFrame({k: [v[x] for x in ok] for k, v in o.items()}, index=ok)
        st.dataframe(od.style.format("{:.2%}").format("{:.2f}", subset=pd.IndexSlice[["Sharpe ratio"], :]), width="stretch")

# ============================================================================ 6 limits & recommendations
with tabs[5]:
    st.subheader("Risk-limit monitor")
    lim = st.columns(4)
    L_name = lim[0].number_input("Max single-name weight", 0.0, 1.0, 0.10, 0.01, format="%.2f")
    L_sector = lim[1].number_input("Max sector weight", 0.0, 1.0, 0.25, 0.01, format="%.2f")
    L_rc = lim[2].number_input("Max single-name risk share", 0.0, 1.0, 0.15, 0.01, format="%.2f")
    L_var = lim[3].number_input("Max 1-day VaR 99% (% NAV)", 0.0, 0.10, 0.030, 0.0025, format="%.4f")
    lim = st.columns(4)
    L_es = lim[0].number_input("Max 1-day ES 99% (% NAV)", 0.0, 0.10, 0.040, 0.0025, format="%.4f")
    L_vol = lim[1].number_input("Max annualised vol", 0.0, 0.5, 0.16, 0.01, format="%.2f")
    L_top5 = lim[2].number_input("Max top-5 risk share", 0.0, 1.0, 0.50, 0.05, format="%.2f")
    L_stress = lim[3].number_input("Max combined-crisis loss (% NAV)", 0.0, 1.0, 0.25, 0.01, format="%.2f")

    def check(w, k):
        rc = risk_contributions(rets.cov(), w)
        sec = sector_table(w, rc)
        comb = stress_combined(w, downside_betas(rets), rate_betas(*split_data(prices)[::2]), -0.30, 200)
        items = [
            ("Largest single-name weight", w.max(), L_name, f"{w.idxmax()}"),
            ("Largest sector weight", sec["Weight"].max(), L_sector, sec["Weight"].idxmax()),
            ("Largest single-name risk share", rc["% of portfolio risk"].max(), L_rc, rc["% of portfolio risk"].idxmax()),
            ("Top-5 names' share of risk", rc["% of portfolio risk"].nlargest(5).sum(), L_top5, ""),
            ("1-day VaR 99% (hist.)", M[k]["VaR 99% (1-day, hist.)"], L_var, usd(M[k]["VaR 99% (1-day, hist.)"] * VALUE)),
            ("1-day ES 99% (hist.)", M[k]["ES 99% (1-day, hist.)"], L_es, usd(M[k]["ES 99% (1-day, hist.)"] * VALUE)),
            ("Annualised volatility", M[k]["Annualised volatility"], L_vol, ""),
            ("Combined-crisis loss", -(comb.Weight * comb.Return).sum(), L_stress, usd(-(comb.Weight * comb.Return).sum() * VALUE)),
        ]
        return pd.DataFrame([{"Limit": a, "Value": pct(v), "Limit level": pct(l), "Status": "🟢 Within" if v <= 0.9 * l else ("🟠 Near limit" if v <= l else "🔴 Breach"), "Note": n} for a, v, l, n in items])

    c1, c2 = st.columns(2)
    c1.markdown("**Original portfolio**"); c1.dataframe(check(w_orig, "Original"), width="stretch", hide_index=True)
    c2.markdown("**Revised portfolio**"); c2.dataframe(check(w_rev, "Revised"), width="stretch", hide_index=True)
    st.caption("Drawdown triggers (not shown as a static limit): −10% from peak → risk committee review; −15% → cut beta by 0.1 and re-test.")

    st.subheader("Managerial recommendations")
    st.markdown(f"""
1. **Cut the hidden mega-cap growth bet.** Five correlated names hold {pct(w_orig[[t for t in ['AAPL','MSFT','NVDA','GOOGL','AMZN'] if t in w_orig.index]].sum(),0)} of capital but drive the majority of risk; NVDA alone is the largest risk contributor. Cap any name at 10% of capital **and 15% of risk**.
2. **Rebalance toward the revised (risk-parity) portfolio** – in full, or in steps (the trade-off explorer shows each 10% step). Replace AMZN and HD with WMT and LMT to add genuinely low-correlation exposures.
3. **Budget risk, not capital.** Manage to risk contributions and 99% ES; review monthly, and rebalance when any name drifts beyond ±2 pts of its risk budget.
4. **Plan for correlation breakdown.** Average correlation rises from about {diversification_stats(rets, w_orig)['Avg corr - low-volatility regime']:.2f} in calm markets to {diversification_stats(rets, w_orig)['Avg corr - high-volatility regime']:.2f} in volatile ones; hold a tactical hedge budget (e.g. index put spreads costing ≤0.5% NAV a year) that can be switched on when 63-day realised vol exceeds 25%.
5. **Monitor daily** VaR/ES, beta and risk shares; **weekly** the stress suite; **quarterly** re-estimate betas and rate sensitivities and back-test VaR (exceptions vs 1% expected).
""")

# ============================================================================ 7 method & data
with tabs[6]:
    st.subheader("Data")
    st.markdown(f"""
- **Source:** Yahoo Finance daily adjusted close (dividends and splits included). Bundled file `prices.csv`, retrieved 21-Dec-2026.
- **Sample:** {prices.index[0].date()} to {prices.index[-1].date()} – about 5 years, covering the 2022 bear market, the 2023-24 recovery, the April-2025 sell-off and the late-2026 drawdown.
- **Universe:** 15 original holdings + WMT and LMT (used in the revised portfolio). Benchmark SPY; risk-free 13-week T-bill (^IRX); 10-year Treasury yield (^TNX) for the rate scenario.
""")
    st.subheader("Key conventions")
    st.markdown("""
- Simple daily returns, constant weights (daily rebalanced), 252 trading days per year.
- VaR/ES: 1-day, historical simulation (primary); normal and Cornish-Fisher for comparison. Dollar figures = % × portfolio value.
- Sharpe and Sortino use excess returns over the T-bill; downside deviation = RMS of returns below the T-bill rate.
- Risk contributions: Euler decomposition of portfolio volatility (sums to 100%).
- Revised portfolio: equal risk contribution with Ledoit-Wolf shrinkage covariance, 10% name cap, 20% sector cap.
""")
    st.subheader("Downloads")
    c1, c2, c3 = st.columns(3)
    c1.download_button("Prices (CSV)", prices.to_csv().encode(), "prices.csv", "text/csv")
    c2.download_button("Portfolio daily returns (CSV)", pd.DataFrame(ports).to_csv().encode(), "portfolio_returns.csv", "text/csv")
    c3.download_button("Stress results (CSV)", res_d.to_csv().encode(), "stress_results.csv", "text/csv")
    st.caption("Analytics are estimates based on historical data and stated assumptions; they are not forecasts or investment advice.")
