"""
VolEst.py — Rough Fractional Stochastic Volatility (RFSV) end-to-end script.

  Week 2  : Load Oxford-Man realized variance.
  Week 3  : Hurst exponent calibration via q-th moment regression.
  Week 4  : Exact fBm simulation by Cholesky.
  Week 5  : RFSV model assembly  log σ_t = m + ν · W^H_t  + price simulation.
  Week 6  : Forecasting engine — discretized Nuzman-Poor / GJR projection
            of future log-variance from the past, plus lognormal correction
            to get E[σ²_{t+Δ} | F_t].
  Week 7  : Walk-forward backtest of RFSV vs GARCH(1,1), single horizon
            and multi-horizon (Δ = 1, 5, 10, 20 days).
  Week 8  : Vectorised (FFT-convolution) forecaster + speed benchmark
            against the naive Python loop.
"""

import os
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import fftconvolve
from scipy.special import gamma
from sklearn.linear_model import LinearRegression
from arch import arch_model

warnings.filterwarnings("ignore", category=FutureWarning)


# ======================================================================
# 1.  DATA  (Week 2)
# ======================================================================
def load_man_data(file_name="MAN_data.csv", symbol=".SPX"):
    """
    Load the Oxford-Man realized library and filter to one index symbol.

    Returns
    -------
    dates  : pandas.Series of timestamps
    rv     : np.ndarray of realized *variance* (rv5, daily, units σ²)
    ret    : np.ndarray of daily open-to-close log returns
    """
    if not os.path.exists(file_name):
        raise FileNotFoundError(f"Could not find {file_name} in cwd.")

    df = pd.read_csv(file_name)
    df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce")
    df = df[df["Symbol"] == symbol].sort_values("date").reset_index(drop=True)
    df = df[(df["rv5"] > 0) & df["open_to_close"].notna()].reset_index(drop=True)

    return df["date"].reset_index(drop=True), df["rv5"].to_numpy(), df["open_to_close"].to_numpy()


# ======================================================================
# 2.  HURST + VOL-OF-VOL CALIBRATION  (Week 3 / 5)
# ======================================================================
def estimate_hurst(rv, q=2, max_lag=30):
    """
    Estimate (H, ν) from realized variance via q-th order moment regression
    on log-volatility ( log σ_t = ½ log rv_t ).

        m(q, Δ) = c_q · ν^q · Δ^{qH}
        log m(q, Δ) = q·H · log Δ + [ q log ν + log c_q ]

    For q=2 we have c_2 = 1, so   ν = exp(intercept / 2).
    """
    log_vol = pd.Series(0.5 * np.log(rv))

    lags, mq = [], []
    for lag in range(1, max_lag + 1):
        inc = np.abs(log_vol.diff(lag).dropna()) ** q
        if inc.size and inc.mean() > 0:
            lags.append(lag)
            mq.append(inc.mean())
    lags = np.asarray(lags, dtype=float)
    mq = np.asarray(mq)

    x = np.log(lags).reshape(-1, 1)
    y = np.log(mq)

    model = LinearRegression().fit(x, y)
    slope = float(model.coef_[0])
    intercept = float(model.intercept_)

    H = slope / q
    nu = float(np.exp(intercept / q))
    return H, nu, lags, mq


# ======================================================================
# 3.  fBm SIMULATOR  (Week 4, vectorised covariance)
# ======================================================================
def simulate_fbm(H, n_steps=500, dt=1.0, rng=None):
    """Exact fBm via Cholesky of the covariance kernel."""
    rng = rng if rng is not None else np.random.default_rng()
    t = np.arange(1, n_steps + 1) * dt
    s = t[:, None]
    u = t[None, :]
    C = 0.5 * (s ** (2 * H) + u ** (2 * H) - np.abs(s - u) ** (2 * H))
    L = np.linalg.cholesky(C + 1e-10 * np.eye(n_steps))
    fbm = L @ rng.standard_normal(n_steps)
    return np.concatenate(([0.0], t)), np.concatenate(([0.0], fbm))


# ======================================================================
# 4.  RFSV MODEL ASSEMBLY  (Week 5)
# ======================================================================
def simulate_rfsv_volatility(H, nu, m_logvol, n_steps=500, dt=1.0, rng=None):
    """log σ_t = m + ν · W^H_t  →  σ_t = exp(...)."""
    t, fbm = simulate_fbm(H, n_steps=n_steps, dt=dt, rng=rng)
    sigma = np.exp(m_logvol + nu * fbm)
    return t, sigma


def simulate_price_under_rfsv(sigma_path, dt=1.0, S0=100.0, mu=0.0, rng=None):
    """Euler–log discretisation of  dS = μ S dt + σ S dB  with B ⊥ W^H."""
    rng = rng if rng is not None else np.random.default_rng()
    n = len(sigma_path)
    Z = rng.standard_normal(n - 1)
    log_S = np.empty(n)
    log_S[0] = np.log(S0)
    for k in range(n - 1):
        log_S[k + 1] = log_S[k] + (mu - 0.5 * sigma_path[k] ** 2) * dt \
                                + sigma_path[k] * np.sqrt(dt) * Z[k]
    return np.exp(log_S)


# ======================================================================
# 5.  RFSV FORECASTING ENGINE  (Week 6)
# ----------------------------------------------------------------------
#   GJR (2018) eq. 5.1 — the projection formula:
#
#     E[ log σ²_{t+Δ} | F_t ]
#         =  cos(πH)/π · Δ^{H+½}
#            · ∫_{−∞}^{t}  log σ²_s / [(t−s+Δ)·(t−s)^{H+½}]  ds
#
#   Discretised on a daily grid (τ = 1, 2, ..., max_lag):
#
#     w(τ)  =  Δ^{H+½} / [(τ + Δ) · τ^{H+½}]      (then normalised to Σw = 1)
#
#   The lognormal-mean correction (eq. 5.2) for E[σ²|F_t]:
#
#     E[σ²_{t+Δ}|F_t] = exp( Ê[log σ²] + ½ · 4ν² · c_H · Δ^{2H} )
#         c_H = Γ(3/2 − H) / [ 2H · Γ(2 − 2H) · Γ(H + ½) ]
# ======================================================================
def rfsv_kernel_weights(H, delta, max_lag):
    """Discretized projection kernel, normalised to sum to 1."""
    tau = np.arange(1, max_lag + 1, dtype=float)
    raw = (delta ** (H + 0.5)) / ((tau + delta) * (tau ** (H + 0.5)))
    return raw / raw.sum()


def rfsv_var_correction(H, nu, delta=1.0):
    """½ · Var[ log σ²_{t+Δ} | F_t ]  for the lognormal forecast bias-correction."""
    cH = gamma(1.5 - H) / (2.0 * H * gamma(2.0 - 2.0 * H) * gamma(H + 0.5))
    return 4.0 * nu ** 2 * cH * (delta ** (2.0 * H))


def rfsv_forecast_log_var_naive(log_var, weights):
    """
    Slow reference implementation (Python loop), used only for benchmarking.
    Returns array of length len(log_var) - len(weights);
    output[k] is the forecast for log_var[k + len(weights)].
    """
    N = len(weights)
    n_pred = len(log_var) - N
    w_rev = weights[::-1]
    out = np.empty(n_pred)
    for k in range(n_pred):
        out[k] = np.dot(w_rev, log_var[k:k + N])
    return out


def rfsv_forecast_log_var_fast(log_var, weights):
    """
    Vectorised forecaster via FFT convolution  (Week 8 optimisation).
    Identical semantics to the naive version.

    NOTE on the lack of weights[::-1] :  scipy/numpy's convolution flips one
    operand internally, so passing `weights` (un-reversed) realises the
    correlation we actually want — i.e. weights[0] (the lag-1 weight) lines
    up with the most recent observation in each window.
    """
    full = fftconvolve(log_var, weights, mode="valid")
    # 'valid' length = len(log_var) − N + 1; the last entry would be the
    # "tomorrow" forecast that has no realised target — drop for backtest alignment.
    return full[:-1]


# ======================================================================
# 6.  GARCH(1,1) BENCHMARK  (Week 7)
# ======================================================================
def fit_garch11(returns):
    """Fit a zero-mean GARCH(1,1) by MLE (arch package)."""
    am = arch_model(returns * 100.0, vol="GARCH", p=1, q=1, mean="Zero", dist="Normal")
    res = am.fit(disp="off")
    return res


def garch_one_step_var_series(garch_res, returns):
    """
    1-step-ahead conditional variance σ²_{t|t-1} for the whole series, using
    the *fitted* parameters and rolling the recursion forward (no refit).
    Returned units match raw returns² (we undo the ×100 scaling at the end).
    """
    omega = float(garch_res.params["omega"])
    alpha = float(garch_res.params["alpha[1]"])
    beta  = float(garch_res.params["beta[1]"])

    r = returns * 100.0
    n = len(r)
    sigma2 = np.empty(n)
    ab = alpha + beta
    sigma2[0] = omega / max(1.0 - ab, 1e-6)        # unconditional variance
    for t in range(1, n):
        sigma2[t] = omega + alpha * r[t - 1] ** 2 + beta * sigma2[t - 1]
    return sigma2 / 1e4                             # back to native scale


def garch_h_step_var(g1, h, omega, alpha, beta):
    """h-step-ahead variance forecast from the 1-step series g1."""
    if h == 1:
        return g1.copy()
    ab = alpha + beta
    if abs(1.0 - ab) < 1e-9:
        const = omega * (h - 1)
    else:
        const = omega * (1.0 - ab ** (h - 1)) / (1.0 - ab)
    out = np.full(len(g1), np.nan)
    out[h:] = const + (ab ** (h - 1)) * g1[1:len(g1) - h + 1]
    return out


# ======================================================================
# 7.  WALK-FORWARD BACKTEST  (Week 7)
# ======================================================================
def backtest_rfsv_vs_garch(symbol=".SPX",
                           file_name="MAN_data.csv",
                           in_sample_frac=0.7,
                           max_lag=500,
                           horizons=(1, 5, 10, 20)):
    dates, rv, ret = load_man_data(file_name, symbol=symbol)
    n = len(rv)
    n_in = int(n * in_sample_frac)

    # ---- in-sample calibration --------------------------------------
    H, nu, _, _ = estimate_hurst(rv[:n_in], q=2, max_lag=30)
    m_logvol = float(np.mean(0.5 * np.log(rv[:n_in])))

    garch_res = fit_garch11(ret[:n_in])
    omega = float(garch_res.params["omega"]) / 1e4    # rescale ω for native units
    alpha = float(garch_res.params["alpha[1]"])
    beta  = float(garch_res.params["beta[1]"])

    # ---- forecasts ---------------------------------------------------
    log_var = np.log(rv)                               # log σ²_t = log rv_t

    rfsv_log_pred = {}                                 # h → length-n forecast of log σ²
    rfsv_var_pred = {}                                 # h → length-n forecast of σ²
    for h in horizons:
        w = rfsv_kernel_weights(H, delta=h, max_lag=max_lag)
        f_log = rfsv_forecast_log_var_fast(log_var, w)
        var_corr = rfsv_var_correction(H, nu, delta=h)
        # `f_log[k]` is a Δ-day-ahead forecast made at end-of-day (k+max_lag-1)
        # for day  (k+max_lag-1)+Δ = k + max_lag + Δ - 1.
        target_idx = np.arange(max_lag, max_lag + len(f_log)) + (h - 1)
        keep = target_idx < n

        full_log = np.full(n, np.nan)
        full_var = np.full(n, np.nan)
        full_log[target_idx[keep]] = f_log[keep]
        full_var[target_idx[keep]] = np.exp(f_log[keep] + 0.5 * var_corr)
        rfsv_log_pred[h] = full_log
        rfsv_var_pred[h] = full_var

    g1 = garch_one_step_var_series(garch_res, ret)
    garch_var_pred = {h: garch_h_step_var(g1, h, omega, alpha, beta) for h in horizons}

    # ---- MSE on log-σ² in OOS region --------------------------------
    log_rv = np.log(rv)
    horizon_table = []
    for h in horizons:
        rp_log = rfsv_log_pred[h]
        gp_var = garch_var_pred[h]
        m = ~np.isnan(rp_log) & ~np.isnan(gp_var)
        m[:n_in] = False                                # OOS only
        actual = log_rv[m]
        mse_r = float(np.mean((rp_log[m]                  - actual) ** 2))
        mse_g = float(np.mean((np.log(gp_var[m])          - actual) ** 2))
        horizon_table.append((h, mse_r, mse_g, mse_g / mse_r if mse_r > 0 else np.nan))

    return {
        "dates": dates, "rv": rv, "returns": ret,
        "n": n, "n_in": n_in, "max_lag": max_lag,
        "H": H, "nu": nu, "m_logvol": m_logvol,
        "garch_params": (omega, alpha, beta),
        "rfsv_log_pred": rfsv_log_pred,
        "rfsv_var_pred": rfsv_var_pred,
        "garch_var_pred": garch_var_pred,
        "horizon_table": horizon_table,
        "horizons": horizons,
        "symbol": symbol,
    }


# ======================================================================
# 8.  SPEED BENCHMARK  (Week 8)
# ======================================================================
def benchmark_forecasters(log_var, weights, n_repeats=3):
    t0 = time.perf_counter()
    for _ in range(n_repeats):
        out_naive = rfsv_forecast_log_var_naive(log_var, weights)
    t_naive = (time.perf_counter() - t0) / n_repeats

    t0 = time.perf_counter()
    for _ in range(n_repeats):
        out_fast = rfsv_forecast_log_var_fast(log_var, weights)
    t_fast = (time.perf_counter() - t0) / n_repeats

    max_abs_diff = float(np.max(np.abs(out_naive - out_fast)))
    return t_naive, t_fast, max_abs_diff


# ======================================================================
# 9.  VISUALISATIONS
# ======================================================================
def plot_calibration_and_simulation(rv, H, nu, m_logvol, lags, mq, rng_seed=42):
    rng = np.random.default_rng(rng_seed)
    n_days = 500
    t_sim, sigma_sim = simulate_rfsv_volatility(H, nu, m_logvol, n_steps=n_days, dt=1.0, rng=rng)
    S_sim = simulate_price_under_rfsv(sigma_sim, dt=1.0, S0=100.0, rng=rng)
    t_r, rough  = simulate_fbm(H=0.1, n_steps=500, dt=1 / 500, rng=rng)
    _,   smooth = simulate_fbm(H=0.5, n_steps=500, dt=1 / 500, rng=rng)
    emp = np.sqrt(rv)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle("Weeks 3–5: calibration, fBm, RFSV simulation", fontsize=13, fontweight="bold")

    ax = axes[0, 0]
    ax.plot(np.log(lags), np.log(mq), "bo", label="market")
    x_line = np.log(lags)
    ax.plot(x_line, 2 * H * x_line + 2 * np.log(nu), "r--",
            label=f"fit  2H={2*H:.3f}, ν={nu:.3f}")
    ax.set_title(f"Week 3 — log-log scaling   ⇒   H = {H:.4f}")
    ax.set_xlabel("log Δ"); ax.set_ylabel("log m(2, Δ)")
    ax.legend(); ax.grid(True)

    ax = axes[0, 1]
    ax.plot(t_r, rough,  color="red",  alpha=0.85, label="rough  H=0.1")
    ax.plot(t_r, smooth, color="blue", alpha=0.55, label="Brownian  H=0.5")
    ax.set_title("Week 4 — fBm sample paths")
    ax.set_xlabel("t"); ax.legend(); ax.grid(True)

    ax = axes[1, 0]
    emp_tail = emp[-(n_days + 1):]
    ax.plot(np.arange(len(emp_tail)), emp_tail, color="gray", alpha=0.55, label="empirical σ")
    ax.plot(t_sim, sigma_sim, color="darkgreen", lw=1.2, label="simulated σ (RFSV)")
    ax.set_title(f"Week 5 — RFSV simulated vol   (H={H:.3f}, ν={nu:.3f})")
    ax.set_xlabel("days"); ax.set_ylabel("σ_t")
    ax.legend(); ax.grid(True)

    ax = axes[1, 1]
    ax.plot(t_sim, S_sim, color="black", lw=1.0)
    ax.axhline(100, color="gray", ls=":")
    ax.set_title("Week 5 — Simulated price under RFSV")
    ax.set_xlabel("days"); ax.set_ylabel("S_t")
    ax.grid(True)

    plt.tight_layout()
    return fig


def plot_backtest(bt, t_naive, t_fast):
    dates = bt["dates"]
    rv = bt["rv"]
    n_in = bt["n_in"]
    horizons = bt["horizons"]
    rfsv_log_pred = bt["rfsv_log_pred"]
    rfsv_var_pred = bt["rfsv_var_pred"]
    garch_var_pred = bt["garch_var_pred"]

    log_rv = np.log(rv)
    rfsv_log_1 = rfsv_log_pred[1]
    rfsv_var_1 = rfsv_var_pred[1]
    garch_var_1 = garch_var_pred[1]

    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    fig.suptitle(
        f"Weeks 6–8: forecasting ({bt['symbol']}), RFSV vs GARCH(1,1) — OOS backtest",
        fontsize=13, fontweight="bold",
    )

    # -- (0,0) Realized vol vs both 1-day-ahead forecasts (last ~2y of OOS for clarity)
    ax = axes[0, 0]
    tail = 500
    idx = np.arange(len(rv) - tail, len(rv))
    ax.plot(dates.iloc[idx], np.sqrt(rv[idx]),           color="gray",       alpha=0.6, label="realised σ")
    ax.plot(dates.iloc[idx], np.sqrt(rfsv_var_1[idx]),   color="darkgreen",  lw=1.0,    label="RFSV  σ̂")
    ax.plot(dates.iloc[idx], np.sqrt(garch_var_1[idx]),  color="darkorange", lw=1.0,    label="GARCH σ̂")
    ax.set_title("1-day-ahead vol forecasts (last ~2y)")
    ax.set_ylabel("σ"); ax.legend(); ax.grid(True)
    for lbl in ax.get_xticklabels():
        lbl.set_rotation(20)

    # -- (0,1) Predicted vs actual scatter (log-σ²)
    ax = axes[0, 1]
    m = ~np.isnan(rfsv_log_1) & ~np.isnan(garch_var_1)
    m_oos = m & (np.arange(len(rv)) >= n_in)
    actual = log_rv[m_oos]
    ax.scatter(actual, rfsv_log_1[m_oos],         s=6, alpha=0.4, color="darkgreen",  label="RFSV")
    ax.scatter(actual, np.log(garch_var_1[m_oos]), s=6, alpha=0.4, color="darkorange", label="GARCH")
    lo, hi = actual.min(), actual.max()
    ax.plot([lo, hi], [lo, hi], "k--", lw=1)
    ax.set_xlabel("actual log σ²"); ax.set_ylabel("predicted log σ²")
    ax.set_title("Predicted vs actual (1-day, OOS)")
    ax.legend(); ax.grid(True)

    # -- (0,2) MSE bars at h=1
    ax = axes[0, 2]
    h1_row = next(r for r in bt["horizon_table"] if r[0] == 1)
    _, mse_r, mse_g, ratio = h1_row
    bars = ax.bar(["RFSV", "GARCH(1,1)"], [mse_r, mse_g],
                  color=["darkgreen", "darkorange"])
    for b, v in zip(bars, [mse_r, mse_g]):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.4f}",
                ha="center", va="bottom", fontsize=10)
    ax.set_ylabel("MSE on log σ² (OOS)")
    ax.set_title(f"1-day MSE   GARCH/RFSV = {ratio:.2f}×")
    ax.grid(True, axis="y")

    # -- (1,0) Cumulative running MSE
    ax = axes[1, 0]
    err_r = (rfsv_log_1[m_oos]         - actual) ** 2
    err_g = (np.log(garch_var_1[m_oos]) - actual) ** 2
    cum_r = np.cumsum(err_r) / np.arange(1, len(err_r) + 1)
    cum_g = np.cumsum(err_g) / np.arange(1, len(err_g) + 1)
    oos_dates = dates.iloc[np.where(m_oos)[0]].reset_index(drop=True)
    ax.plot(oos_dates, cum_r, color="darkgreen",  label="RFSV")
    ax.plot(oos_dates, cum_g, color="darkorange", label="GARCH(1,1)")
    ax.set_title("Running mean MSE (log σ²) over OOS")
    ax.set_ylabel("cumulative mean SE"); ax.legend(); ax.grid(True)
    for lbl in ax.get_xticklabels():
        lbl.set_rotation(20)

    # -- (1,1) MSE vs forecast horizon
    ax = axes[1, 1]
    hs = [r[0] for r in bt["horizon_table"]]
    mr = [r[1] for r in bt["horizon_table"]]
    mg = [r[2] for r in bt["horizon_table"]]
    width = 0.38
    x = np.arange(len(hs))
    ax.bar(x - width / 2, mr, width, color="darkgreen",  label="RFSV")
    ax.bar(x + width / 2, mg, width, color="darkorange", label="GARCH(1,1)")
    ax.set_xticks(x); ax.set_xticklabels([f"Δ={h}" for h in hs])
    ax.set_ylabel("MSE on log σ² (OOS)")
    ax.set_title("Multi-horizon forecasting accuracy")
    ax.legend(); ax.grid(True, axis="y")

    # -- (1,2) Speed benchmark
    ax = axes[1, 2]
    bars = ax.bar(["naive\nPython loop", "FFT convolve\n(Week 8)"],
                  [t_naive * 1e3, t_fast * 1e3],
                  color=["gray", "steelblue"])
    for b, v in zip(bars, [t_naive * 1e3, t_fast * 1e3]):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f} ms",
                ha="center", va="bottom", fontsize=10)
    ax.set_ylabel("ms per full backtest (lower = better)")
    ax.set_yscale("log")
    speedup = t_naive / max(t_fast, 1e-9)
    ax.set_title(f"Forecaster speed   →   {speedup:.0f}× speed-up")
    ax.grid(True, axis="y", which="both", alpha=0.3)

    plt.tight_layout()
    return fig


# ======================================================================
# MAIN
# ======================================================================
if __name__ == "__main__":
    SYMBOL = ".SPX"

    # ---- Phase 1: calibrate on the chosen symbol --------------------
    dates, rv, ret = load_man_data("MAN_data.csv", symbol=SYMBOL)
    H_est, nu_est, lags, mq = estimate_hurst(rv, q=2, max_lag=30)
    m_logvol = float(np.mean(0.5 * np.log(rv)))

    bar = "=" * 72
    print(bar)
    print(f"DATA  —  symbol = {SYMBOL}    rows = {len(rv):,}    "
          f"date range = {dates.iloc[0].date()} → {dates.iloc[-1].date()}")
    print(bar)
    print("WEEK 3 — Roughness calibration")
    print(f"  H = {H_est:.4f}    (Brownian benchmark = 0.50;  H ≪ ½ ⇒ rough)")
    print()
    print("WEEK 5 — RFSV parameters")
    print(f"  ν = {nu_est:.4f}    m = {m_logvol:.4f}")
    print(f"  log σ_t = {m_logvol:+.3f} + {nu_est:.3f}·W^H_t,   H = {H_est:.3f}")
    print()

    fig1 = plot_calibration_and_simulation(rv, H_est, nu_est, m_logvol, lags, mq)

    # ---- Phase 2: backtest RFSV vs GARCH(1,1) -----------------------
    print(bar)
    print("WEEK 7 — Walk-forward backtest  (in-sample 70%, OOS 30%)")
    print(bar)
    bt = backtest_rfsv_vs_garch(symbol=SYMBOL, in_sample_frac=0.7,
                                max_lag=500, horizons=(1, 5, 10, 20))
    omega, alpha, beta = bt["garch_params"]
    print(f"  GARCH(1,1) MLE :  ω = {omega:.3e}    α = {alpha:.4f}    β = {beta:.4f}    "
          f"α+β = {alpha + beta:.4f}")
    print(f"  RFSV          :  H = {bt['H']:.4f}   ν = {bt['nu']:.4f}   m = {bt['m_logvol']:.4f}")
    print()
    print(f"  In-sample size : {bt['n_in']:,}    OOS size : {bt['n'] - bt['n_in']:,}")
    print()
    print("  MSE on log σ² (lower = better)")
    print(f"  {'horizon':>9} | {'RFSV':>10} | {'GARCH(1,1)':>12} | {'GARCH/RFSV':>11}")
    print(f"  {'-'*9:>9} | {'-'*10:>10} | {'-'*12:>12} | {'-'*11:>11}")
    for h, mr, mg, ratio in bt["horizon_table"]:
        print(f"  Δ = {h:>3}d  | {mr:>10.5f} | {mg:>12.5f} | {ratio:>10.2f}×")
    print()

    # ---- Phase 3: speed benchmark -----------------------------------
    print(bar)
    print("WEEK 8 — Speed benchmark of the forecasting kernel")
    print(bar)
    log_var = np.log(rv)
    bench_w = rfsv_kernel_weights(bt["H"], delta=1.0, max_lag=bt["max_lag"])
    t_naive, t_fast, max_diff = benchmark_forecasters(log_var, bench_w, n_repeats=3)
    print(f"  naive Python loop     : {t_naive*1e3:8.2f} ms / pass")
    print(f"  FFT-convolve (vectorised) : {t_fast*1e3:8.2f} ms / pass")
    print(f"  speed-up              : {t_naive / max(t_fast, 1e-9):8.0f}×")
    print(f"  max |naive − fast|    : {max_diff:.2e}    (numerical agreement check)")
    print(bar)
    print("Two figures opened: (1) calibration + simulation,  (2) backtest + benchmark.")

    fig2 = plot_backtest(bt, t_naive, t_fast)
    plt.show()
