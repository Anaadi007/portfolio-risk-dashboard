"""
risk_engine.py - Portfolio risk analytics used by the Streamlit dashboard and the report.

All calculations use daily adjusted-close prices (dividends and splits included),
simple returns, a 252-day year, and a constant-mix portfolio (weights rebalanced daily).
The risk-free rate is the 13-week US T-bill yield (^IRX), converted to a daily rate.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats, optimize

TRADING_DAYS = 252
BENCH = "SPY"
RATE_10Y = "^TNX"
TBILL = "^IRX"

SECTORS = {
    "AAPL": "Information Technology", "MSFT": "Information Technology", "NVDA": "Information Technology",
    "GOOGL": "Communication Services", "AMZN": "Consumer Discretionary", "HD": "Consumer Discretionary",
    "JPM": "Financials", "V": "Financials", "JNJ": "Health Care", "UNH": "Health Care",
    "PG": "Consumer Staples", "KO": "Consumer Staples", "WMT": "Consumer Staples",
    "XOM": "Energy", "CAT": "Industrials", "LMT": "Industrials", "NEE": "Utilities",
}
NAMES = {
    "AAPL": "Apple", "MSFT": "Microsoft", "NVDA": "NVIDIA", "GOOGL": "Alphabet", "AMZN": "Amazon",
    "HD": "Home Depot", "JPM": "JPMorgan Chase", "V": "Visa", "JNJ": "Johnson & Johnson",
    "UNH": "UnitedHealth", "PG": "Procter & Gamble", "KO": "Coca-Cola", "WMT": "Walmart",
    "XOM": "Exxon Mobil", "CAT": "Caterpillar", "LMT": "Lockheed Martin", "NEE": "NextEra Energy",
}

# Original portfolio: benchmark-aware, quality large caps, 15 names, 9 sectors.
ORIGINAL_WEIGHTS = {
    "AAPL": 0.10, "MSFT": 0.10, "NVDA": 0.12, "GOOGL": 0.08, "AMZN": 0.08, "HD": 0.05,
    "JPM": 0.07, "V": 0.06, "JNJ": 0.05, "UNH": 0.06, "PG": 0.04, "KO": 0.03,
    "XOM": 0.05, "CAT": 0.06, "NEE": 0.05,
}
UNIVERSE = list(SECTORS.keys())
# Revised portfolio names: drop AMZN (redundant mega-cap growth, highest vol after NVDA, corr ~0.6 with
# MSFT/GOOGL) and HD (most rate-sensitive name after NEE in the 2022-23 tightening cycle);
# add WMT (defensive staples) and LMT (defence, near-zero correlation with tech).
REVISED_TICKERS = ["AAPL", "MSFT", "NVDA", "GOOGL", "JPM", "V", "JNJ", "UNH", "PG", "KO",
                   "XOM", "CAT", "NEE", "WMT", "LMT"]
# Equal-risk-contribution weights (Ledoit-Wolf covariance, 10% name cap, 20% sector cap),
# rounded to the nearest 0.5% for implementation. Recomputed live in the dashboard.
REVISED_WEIGHTS = {
    "AAPL": 0.055, "MSFT": 0.060, "NVDA": 0.035, "GOOGL": 0.055, "JPM": 0.060, "V": 0.065,
    "JNJ": 0.100, "UNH": 0.070, "PG": 0.070, "KO": 0.070, "XOM": 0.085, "CAT": 0.055,
    "NEE": 0.070, "WMT": 0.060, "LMT": 0.090,
}
COLORS = {"Original": "#257de0", "Revised": "#f47230", "S&P 500 (SPY)": "#00b894"}  # 17 names: original 15 + WMT, LMT as defensive candidates

# Earnings-recession sensitivity by sector (multiple of the index-level EPS shock).
# Judgemental assumption reflecting operating leverage: cyclical sectors' earnings fall more than
# the index, defensive sectors' less. Editable in the dashboard; not estimated from data.
EARNINGS_SENS = {
    "Information Technology": 1.10, "Communication Services": 1.00, "Consumer Discretionary": 1.40,
    "Financials": 1.30, "Health Care": 0.50, "Consumer Staples": 0.40, "Energy": 1.80,
    "Industrials": 1.50, "Utilities": 0.30,
}


# ----------------------------------------------------------------------------- data
def load_prices(path: str = "prices.csv") -> pd.DataFrame:
    p = pd.read_csv(path, index_col=0, parse_dates=True).sort_index()
    return p


def split_data(prices: pd.DataFrame):
    """Returns (stock simple returns incl. SPY, daily rf series, 10y yield level)."""
    eq = prices.drop(columns=[c for c in (RATE_10Y, TBILL) if c in prices.columns])
    rets = eq.pct_change().dropna()
    rf = (prices[TBILL] / 100.0 / TRADING_DAYS).reindex(rets.index).ffill()
    y10 = prices[RATE_10Y].reindex(rets.index).ffill()
    return rets, rf, y10


def normalise(w: dict) -> pd.Series:
    s = pd.Series({k: v for k, v in w.items() if v > 0}, dtype=float)
    return s / s.sum()


def port_returns(rets: pd.DataFrame, w: pd.Series) -> pd.Series:
    return rets[w.index].mul(w, axis=1).sum(axis=1)


# ----------------------------------------------------------------------------- metrics
def drawdown(r: pd.Series) -> pd.Series:
    wealth = (1 + r).cumprod()
    return wealth / wealth.cummax() - 1


def max_drawdown_info(r: pd.Series) -> dict:
    dd = drawdown(r)
    trough = dd.idxmin()
    peak = (1 + r).cumprod().loc[:trough].idxmax()
    rec = dd.loc[trough:]
    recovered = rec[rec >= 0]
    rec_date = recovered.index[0] if len(recovered) else None
    return {"mdd": dd.min(), "peak": peak, "trough": trough, "recovery": rec_date}


def var_es(r: pd.Series, level: float) -> dict:
    """1-day VaR/ES as positive loss fractions. Historical, parametric (normal), Cornish-Fisher."""
    a = 1 - level
    hist_var = -np.quantile(r, a)
    tail = r[r <= -hist_var]
    hist_es = -tail.mean()
    mu, sd = r.mean(), r.std()
    z = stats.norm.ppf(a)
    par_var = -(mu + z * sd)
    par_es = -(mu - sd * stats.norm.pdf(z) / a)
    s, k = stats.skew(r), stats.kurtosis(r)  # excess kurtosis
    zcf = z + (z**2 - 1) * s / 6 + (z**3 - 3 * z) * k / 24 - (2 * z**3 - 5 * z) * s**2 / 36
    cf_var = -(mu + zcf * sd)
    return {"hist_var": hist_var, "hist_es": hist_es, "param_var": par_var,
            "param_es": par_es, "cf_var": cf_var}


def risk_metrics(rp: pd.Series, rm: pd.Series, rf: pd.Series) -> dict:
    n = len(rp)
    wealth = (1 + rp).prod()
    cagr = wealth ** (TRADING_DAYS / n) - 1
    vol = rp.std() * np.sqrt(TRADING_DAYS)
    ex = rp - rf
    exm = rm - rf
    beta = np.cov(rp, rm)[0, 1] / rm.var()
    alpha_d = ex.mean() - beta * exm.mean()
    downside = np.minimum(ex, 0)
    dd_dev = np.sqrt((downside**2).mean()) * np.sqrt(TRADING_DAYS)
    rf_ann = rf.mean() * TRADING_DAYS
    sharpe = ex.mean() * TRADING_DAYS / vol
    sortino = ex.mean() * TRADING_DAYS / dd_dev
    te = (rp - rm).std() * np.sqrt(TRADING_DAYS)
    ir = (rp - rm).mean() * TRADING_DAYS / te if te > 1e-12 else np.nan
    mdd = max_drawdown_info(rp)
    v95, v99 = var_es(rp, 0.95), var_es(rp, 0.99)
    corr = np.corrcoef(rp, rm)[0, 1]
    return {
        "Annualised return (CAGR)": cagr,
        "Annualised volatility": vol,
        "Beta vs S&P 500": beta,
        "Jensen's alpha (ann.)": alpha_d * TRADING_DAYS,
        "Downside deviation (ann.)": dd_dev,
        "Maximum drawdown": mdd["mdd"],
        "Skewness": stats.skew(rp),
        "Excess kurtosis": stats.kurtosis(rp),
        "VaR 95% (1-day, hist.)": v95["hist_var"],
        "VaR 99% (1-day, hist.)": v99["hist_var"],
        "VaR 95% (1-day, normal)": v95["param_var"],
        "VaR 99% (1-day, normal)": v99["param_var"],
        "VaR 99% (1-day, Cornish-Fisher)": v99["cf_var"],
        "ES 95% (1-day, hist.)": v95["hist_es"],
        "ES 99% (1-day, hist.)": v99["hist_es"],
        "Sharpe ratio": sharpe,
        "Sortino ratio": sortino,
        "Treynor ratio": (ex.mean() * TRADING_DAYS) / beta,
        "Tracking error": te,
        "Information ratio": ir,
        "Calmar ratio": cagr / abs(mdd["mdd"]),
        "R-squared vs S&P 500": corr**2,
        "Risk-free rate (avg, ann.)": rf_ann,
        "_mdd_peak": mdd["peak"], "_mdd_trough": mdd["trough"], "_mdd_recovery": mdd["recovery"],
    }


def stock_table(rets: pd.DataFrame, rf: pd.Series, tickers) -> pd.DataFrame:
    rm = rets[BENCH]
    rows = {}
    for t in tickers:
        r = rets[t]
        beta = np.cov(r, rm)[0, 1] / rm.var()
        vol = r.std() * np.sqrt(TRADING_DAYS)
        sys_var = beta**2 * rm.var() * TRADING_DAYS
        tot_var = r.var() * TRADING_DAYS
        rows[t] = {
            "Name": NAMES.get(t, t), "Sector": SECTORS.get(t, ""),
            "CAGR": (1 + r).prod() ** (TRADING_DAYS / len(r)) - 1,
            "Volatility": vol, "Beta": beta,
            "Max drawdown": drawdown(r).min(),
            "VaR 95% (1d)": -np.quantile(r, 0.05),
            "Sharpe": (r - rf).mean() * TRADING_DAYS / vol,
            "Systematic share": sys_var / tot_var,
        }
    return pd.DataFrame(rows).T


# ----------------------------------------------------------------------------- risk decomposition
def risk_contributions(cov: pd.DataFrame, w: pd.Series) -> pd.DataFrame:
    c = cov.loc[w.index, w.index].values * TRADING_DAYS
    wv = w.values
    sigma = np.sqrt(wv @ c @ wv)
    mcr = c @ wv / sigma
    ccr = wv * mcr
    return pd.DataFrame({"Weight": wv, "Marginal contribution": mcr,
                         "Risk contribution (vol pts)": ccr, "% of portfolio risk": ccr / sigma},
                        index=w.index)


def systematic_split(rp: pd.Series, rm: pd.Series) -> dict:
    beta = np.cov(rp, rm)[0, 1] / rm.var()
    tot = rp.var() * TRADING_DAYS
    sysv = beta**2 * rm.var() * TRADING_DAYS
    return {"Total variance": tot, "Systematic variance": sysv, "Idiosyncratic variance": tot - sysv,
            "Systematic share": sysv / tot, "Total vol": np.sqrt(tot),
            "Systematic vol": np.sqrt(sysv), "Idiosyncratic vol": np.sqrt(max(tot - sysv, 0))}


def diversification_stats(rets: pd.DataFrame, w: pd.Series) -> dict:
    R = rets[w.index]
    cov = R.cov() * TRADING_DAYS
    vols = np.sqrt(np.diag(cov))
    sp = np.sqrt(w.values @ cov.values @ w.values)
    rc = risk_contributions(R.cov(), w)["% of portfolio risk"].clip(lower=1e-12)
    corr = R.corr().values
    iu = np.triu_indices_from(corr, 1)
    eig = np.linalg.eigvalsh(R.corr().values)[::-1]
    rv = rets[BENCH].rolling(21).std()
    hi = rv >= rv.quantile(0.75)
    lo = rv <= rv.quantile(0.25)
    cd = R[hi].corr().values[iu].mean()
    cu = R[lo].corr().values[iu].mean()
    return {
        "Number of holdings": len(w),
        "Effective N (1/sum w^2)": 1 / (w**2).sum(),
        "Effective number of risk bets": float(np.exp(-(rc * np.log(rc)).sum())),
        "Diversification ratio": float((w.values @ vols) / sp),
        "Average pairwise correlation": corr[iu].mean(),
        "Avg corr - high-volatility regime": cd,
        "Avg corr - low-volatility regime": cu,
        "1st principal component share": eig[0] / eig.sum(),
        "Top-5 risk contribution": rc.sort_values(ascending=False).head(5).sum(),
    }


def sector_table(w: pd.Series, rc: pd.DataFrame) -> pd.DataFrame:
    df = pd.DataFrame({"Weight": w, "Risk share": rc["% of portfolio risk"]})
    df["Sector"] = [SECTORS[t] for t in df.index]
    return df.groupby("Sector").sum().sort_values("Risk share", ascending=False)


# ----------------------------------------------------------------------------- stress testing
def weekly(rets: pd.DataFrame, y10: pd.Series):
    wk = (1 + rets).resample("W-FRI").prod() - 1
    dy = y10.resample("W-FRI").last().diff()
    df = wk.join(dy.rename("dY")).dropna()
    return df


HIKING_WINDOW = ("2022-01-01", "2023-10-31")  # 2022-23 Fed tightening cycle (10y yield peak Oct-2023)


def rate_betas(rets: pd.DataFrame, y10: pd.Series, window=HIKING_WINDOW) -> pd.DataFrame:
    """Weekly regressions. 'Total' = return per +1.00pp change in 10y yield.
    'Partial' controls for the market: r_i = a + b_m r_SPY + b_y dY."""
    if window is not None:
        rets, y10 = rets.loc[window[0]:window[1]], y10.loc[window[0]:window[1]]
    df = weekly(rets, y10)
    out = {}
    for t in [c for c in rets.columns]:
        y = df[t].values
        X1 = np.column_stack([np.ones(len(df)), df["dY"].values])
        b1 = np.linalg.lstsq(X1, y, rcond=None)[0]
        X2 = np.column_stack([np.ones(len(df)), df[BENCH].values, df["dY"].values])
        b2 = np.linalg.lstsq(X2, y, rcond=None)[0]
        out[t] = {"Total rate beta": b1[1], "Partial rate beta": b2[2] if t != BENCH else 0.0}
    return pd.DataFrame(out).T


def downside_betas(rets: pd.DataFrame, q: float = 0.10) -> pd.Series:
    rm = rets[BENCH]
    m = rm <= rm.quantile(q)
    sub = rets[m]
    return sub.apply(lambda s: np.cov(s, sub[BENCH])[0, 1] / sub[BENCH].var())


def stress_market_crash(w, betas, dbetas, shock=-0.25):
    capm = (betas[w.index] * shock)
    down = (dbetas[w.index] * shock)
    return pd.DataFrame({"Weight": w, "Beta": betas[w.index], "Downside beta": dbetas[w.index],
                         "Loss (CAPM beta)": capm, "Loss (downside beta)": down})


def stress_rates(w, rb, bp=200, partial=False):
    col = "Partial rate beta" if partial else "Total rate beta"
    imp = rb.loc[w.index, col] * bp / 100.0
    return pd.DataFrame({"Weight": w, "Rate beta (per +1pp)": rb.loc[w.index, col], "Return": imp})


def stress_earnings(w, eps_shock=-0.20, sens=None, betas=None, derate=0.10):
    """Price impact = sector-scaled EPS shock (constant P/E) + P/E compression for
    high-beta (growth) stocks, scaled by how far beta exceeds 1."""
    sens = sens or EARNINGS_SENS
    rows = {}
    for t in w.index:
        s = sens[SECTORS[t]]
        eps = eps_shock * s
        b = float(betas[t]) if betas is not None else 1.0
        pe = -derate * max(b - 1.0, 0.0)
        rows[t] = {"Weight": w[t], "Sector": SECTORS[t], "EPS change": eps, "P/E change": pe,
                   "Return": (1 + eps) * (1 + pe) - 1}
    return pd.DataFrame(rows).T


def sector_index(rets, sector, members):
    ts = [t for t in members if SECTORS.get(t) == sector]
    return rets[ts].mean(axis=1), ts


def stress_sector(rets, w, sector, shock=-0.35):
    """Sector stocks fall by 'shock'; others move by their regression beta to the sector index
    (conditional expectation E[r_i | r_sector = shock])."""
    universe = [t for t in rets.columns if t in SECTORS]
    s_idx, members = sector_index(rets, sector, universe)
    rows = {}
    for t in w.index:
        if t in members:
            imp = shock
            b = 1.0
        else:
            b = np.cov(rets[t], s_idx)[0, 1] / s_idx.var()
            imp = b * shock
        rows[t] = {"Weight": w[t], "Sector": SECTORS[t], "Beta to sector": b, "Return": imp}
    return pd.DataFrame(rows).T


def stressed_cov(rets, w, corr_shift=0.6, vol_mult=1.5):
    R = rets[w.index]
    corr = R.corr().values
    vols = R.std().values * vol_mult
    sc = corr + corr_shift * (1 - corr)
    np.fill_diagonal(sc, 1.0)
    return np.outer(vols, vols) * sc, R.cov().values


def stress_correlation(rets, w, value, corr_shift=0.6, vol_mult=1.5, horizon=10, level=0.99):
    scov, base = stressed_cov(rets, w, corr_shift, vol_mult)
    wv = w.values
    z = stats.norm.ppf(level)
    out = {}
    for lab, c in (("Base", base), ("Correlation only", stressed_cov(rets, w, corr_shift, 1.0)[0]),
                   ("Correlation + volatility", scov)):
        sd = np.sqrt(wv @ c @ wv)
        out[lab] = {"Daily vol": sd, "Ann. vol": sd * np.sqrt(TRADING_DAYS),
                    f"{horizon}-day VaR {int(level*100)}%": z * sd * np.sqrt(horizon),
                    f"{horizon}-day VaR $": z * sd * np.sqrt(horizon) * value,
                    "Diversification ratio": (wv @ np.sqrt(np.diag(c))) / sd}
    return pd.DataFrame(out).T


def stress_combined(w, dbetas, rb, mkt=-0.30, bp=200):
    m = dbetas[w.index] * mkt
    r = rb.loc[w.index, "Partial rate beta"] * bp / 100
    return pd.DataFrame({"Weight": w, "Market leg": m, "Rate leg": r, "Return": m + r})


def historical_episodes(rm: pd.Series, n=4, min_depth=-0.08):
    """Find the n deepest non-overlapping benchmark drawdown episodes (peak->trough)."""
    wealth = (1 + rm).cumprod()
    dd = wealth / wealth.cummax() - 1
    episodes, used = [], pd.Series(False, index=rm.index)
    for _ in range(n * 3):
        dd_m = dd.where(~used)
        if dd_m.min() > min_depth or dd_m.isna().all():
            break
        trough = dd_m.idxmin()
        peak = wealth.loc[:trough].idxmax()
        after = dd.loc[trough:]
        rec = after[after >= 0]
        end = rec.index[0] if len(rec) else dd.index[-1]
        if used.loc[peak:end].any():
            used.loc[peak:end] = True
            continue
        episodes.append((peak, trough, dd.loc[trough]))
        used.loc[peak:end] = True
        if len(episodes) >= n:
            break
    return sorted(episodes, key=lambda e: e[0])


def replay(rets, w, start, end):
    sub = rets.loc[start:end].iloc[1:]
    rp = port_returns(sub, w)
    return (1 + rp).prod() - 1, (1 + sub[BENCH]).prod() - 1


# ----------------------------------------------------------------------------- optimisation
def ledoit_wolf_cov(R: pd.DataFrame) -> np.ndarray:
    from sklearn.covariance import LedoitWolf
    return LedoitWolf().fit(R.values).covariance_


def optimise_revised(rets, tickers, max_w=0.10, min_w=0.03, sector_cap=0.20,
                     max_beta=0.80, growth_floor=0.20, min_names=12, train_end=None):
    """Minimum-variance (Ledoit-Wolf) with constraints. growth_floor keeps a minimum combined
    weight in Tech/Comm/Cons.Disc so the portfolio retains growth exposure."""
    R = rets[tickers] if train_end is None else rets.loc[:train_end, tickers]
    rm = (rets[BENCH] if train_end is None else rets.loc[:train_end, BENCH])
    cov = ledoit_wolf_cov(R)
    betas = np.array([np.cov(R[t], rm)[0, 1] / rm.var() for t in tickers])
    n = len(tickers)
    secs = sorted({SECTORS[t] for t in tickers})
    growth = np.array([SECTORS[t] in ("Information Technology", "Communication Services",
                                      "Consumer Discretionary") for t in tickers], float)
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1},
            {"type": "ineq", "fun": lambda w: max_beta - w @ betas},
            {"type": "ineq", "fun": lambda w: w @ growth - growth_floor}]
    for s in secs:
        m = np.array([SECTORS[t] == s for t in tickers], float)
        cons.append({"type": "ineq", "fun": lambda w, m=m: sector_cap - w @ m})
    bounds = [(min_w, max_w)] * n
    x0 = np.ones(n) / n
    res = optimize.minimize(lambda w: w @ cov @ w * 1e4, x0, method="SLSQP",
                            bounds=bounds, constraints=cons, options={"maxiter": 500, "ftol": 1e-12})
    w = pd.Series(res.x, index=tickers)
    w[w < 1e-4] = 0
    w = (w / w.sum()).round(4)
    w = w / w.sum()
    return w[w > 0], res.success


def erc_weights(rets, tickers, max_w=0.12, train_end=None, sector_cap=None):
    """Equal-risk-contribution (risk parity) weights using Ledoit-Wolf covariance."""
    R = rets[tickers] if train_end is None else rets.loc[:train_end, tickers]
    cov = ledoit_wolf_cov(R)
    n = len(tickers)

    def obj(w):
        sp = np.sqrt(w @ cov @ w)
        rc = w * (cov @ w) / sp
        return ((rc - sp / n) ** 2).sum() * 1e6

    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1}]
    if sector_cap:
        for s in {SECTORS[t] for t in tickers}:
            m = np.array([SECTORS[t] == s for t in tickers], float)
            cons.append({"type": "ineq", "fun": lambda w, m=m: sector_cap - w @ m})
    res = optimize.minimize(obj, np.ones(n) / n, method="SLSQP", bounds=[(0.01, max_w)] * n,
                            constraints=cons,
                            options={"maxiter": 1000, "ftol": 1e-14})
    w = pd.Series(res.x, index=tickers)
    return w / w.sum()
