"""Forecasting next-month realised volatility of the S&P 500.

Target at day t: log of the annualised realised variance over days t+1 ... t+21.
Every feature is known at the close of day t.

Models (all refitted once a year on all data available before that year, with
the last 21 days before the test year purged so no target overlaps the test):
- HAR      : Corsi (2009), daily / weekly / monthly realised variance
- HAR-X    : HAR + implied variance (VIX^2), the strong linear benchmark
- GARCH    : GARCH(1,1) on daily returns, average forecast variance over 21 days
- Boosting : gradient-boosted trees on all features
- Network  : small neural network on all features, average of 5 seeds
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import stats

HORIZON = 21
FIRST_TEST_YEAR = 2011
DEV = (2012, 2020)            # where the research was done
HOLDOUT = (2021, 2025)        # touched once, settings frozen before
ALL_FEATURES = ["log_rv_d", "log_rv_w", "log_rv_m", "log_rv_q", "log_iv2", "log_ts", "ret_w", "ret_m",
                "log_rv_down"]
HAR = ["log_rv_d", "log_rv_w", "log_rv_m"]
HARX = HAR + ["log_iv2"]
MODELS = ["HAR", "HAR-X", "GARCH", "Boosting", "Network"]
EPS = 1e-8


def build_dataset(m: pd.DataFrame) -> pd.DataFrame:
    r2 = 252 * m.ret ** 2
    down = 252 * (m.ret.clip(upper=0)) ** 2
    df = pd.DataFrame(index=m.index)
    df["log_rv_d"] = np.log(r2 + 1e-6)
    df["log_rv_w"] = np.log(r2.rolling(5).mean() + 1e-6)
    df["log_rv_m"] = np.log(r2.rolling(21).mean() + 1e-6)
    df["log_rv_q"] = np.log(r2.rolling(63).mean() + 1e-6)
    df["log_rv_down"] = np.log(down.rolling(21).mean() + 1e-6)
    df["log_iv2"] = np.log(m.vix ** 2)
    df["log_ts"] = np.log(m.vix / m.vix3m)                 # > 0 when short-term fear exceeds long-term
    df["ret_w"] = np.log(m.spy).diff(5)
    df["ret_m"] = np.log(m.spy).diff(21)
    future = r2[::-1].rolling(HORIZON).mean()[::-1].shift(-1)   # mean of r^2 over t+1..t+21
    df["target"] = np.log(future + 1e-6)
    df["rv_next"] = future
    df["iv2"] = m.vix ** 2
    return df.dropna(subset=ALL_FEATURES)


# --- Models ---
def _ols(x_train, y_train, x_test):
    X = np.column_stack([np.ones(len(x_train)), x_train])
    beta, *_ = np.linalg.lstsq(X, y_train, rcond=None)
    resid = y_train - X @ beta
    return np.column_stack([np.ones(len(x_test)), x_test]) @ beta, resid.var()


class _Net(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(n, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, x):
        return self.layers(x).squeeze(-1)


def _network(x_train, y_train, x_test, seeds=5, epochs=400):
    """Standardised inputs; the last 20 % of the training years pick the stopping epoch."""
    mu, sd = x_train.mean(0), x_train.std(0) + 1e-9
    ym, ys = y_train.mean(), y_train.std()
    xt = torch.tensor((x_train - mu) / sd, dtype=torch.float32)
    yt = torch.tensor((y_train - ym) / ys, dtype=torch.float32)
    xs = torch.tensor((x_test - mu) / sd, dtype=torch.float32)
    cut = int(0.8 * len(xt))
    preds, resid_var = [], []
    for seed in range(seeds):
        torch.manual_seed(seed)
        net = _Net(xt.shape[1])
        opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
        best, best_state = np.inf, None
        for _ in range(epochs):
            opt.zero_grad()
            loss = ((net(xt[:cut]) - yt[:cut]) ** 2).mean()
            loss.backward()
            opt.step()
            with torch.no_grad():
                val = ((net(xt[cut:]) - yt[cut:]) ** 2).mean().item()
            if val < best:
                best, best_state = val, {k: v.clone() for k, v in net.state_dict().items()}
        net.load_state_dict(best_state)
        with torch.no_grad():
            preds.append(net(xs).numpy() * ys + ym)
            resid_var.append(((net(xt[:cut]).numpy() * ys + ym - y_train[:cut]) ** 2).mean())
    return np.mean(preds, axis=0), float(np.mean(resid_var))


def _boosting(x_train, y_train, x_test):
    from sklearn.ensemble import HistGradientBoostingRegressor

    model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                          min_samples_leaf=50, random_state=0)
    model.fit(x_train, y_train)
    return model.predict(x_test), float(np.var(y_train - model.predict(x_train)))


def _garch(returns: pd.Series, train_end, test_index):
    """Fit on returns up to train_end, forecast every test day with frozen parameters."""
    from arch import arch_model

    r = 100 * returns
    fit = arch_model(r.loc[:train_end], mean="Constant", vol="GARCH", p=1, q=1).fit(disp="off")
    fixed = arch_model(r.loc[:test_index[-1]], mean="Constant", vol="GARCH", p=1, q=1).fix(fit.params)
    fc = fixed.forecast(horizon=HORIZON, start=test_index[0], reindex=False).variance
    avg = fc.mean(axis=1).reindex(test_index).to_numpy() * 252 / 1e4
    return np.log(avg + 1e-6)


def walk_forward(df: pd.DataFrame, returns: pd.Series, last_year=HOLDOUT[1], log=print) -> pd.DataFrame:
    """Out-of-sample forecasts of next-month variance for every model, one year at a time."""
    out = []
    data = df.dropna(subset=["target"])
    for year in range(FIRST_TEST_YEAR, last_year + 1):
        test = df[df.index.year == year]
        start = test.index[0]
        train = data[data.index < start].iloc[:-HORIZON]          # purge overlapping targets
        if test.empty or len(train) < 500:
            continue
        y = train.target.to_numpy()
        res = pd.DataFrame(index=test.index)
        for name, cols in (("HAR", HAR), ("HAR-X", HARX)):
            pred, s2 = _ols(train[cols].to_numpy(), y, test[cols].to_numpy())
            res[name] = np.exp(pred + s2 / 2)                     # lognormal mean correction
        pred, s2 = _boosting(train[ALL_FEATURES].to_numpy(), y, test[ALL_FEATURES].to_numpy())
        res["Boosting"] = np.exp(pred + s2 / 2)
        pred, s2 = _network(train[ALL_FEATURES].to_numpy(), y, test[ALL_FEATURES].to_numpy())
        res["Network"] = np.exp(pred + s2 / 2)
        res["GARCH"] = np.exp(_garch(returns, train.index[-1], test.index))
        res["realised"] = test.rv_next
        res["implied"] = test.iv2
        out.append(res)
        if log:
            log(f"  forecasts for {year} done")
    return pd.concat(out)


# --- Evaluation ---
def qlike(realised, forecast):
    """Patton (2011) loss, robust to noise in the realised variance. Lower is better."""
    ratio = realised / forecast
    return ratio - np.log(ratio) - 1


def diebold_mariano(loss_a, loss_b, lag=HORIZON):
    """H0: equal accuracy. Returns (t-stat, one-sided p-value that A beats B). Newey-West variance."""
    d = np.asarray(loss_a) - np.asarray(loss_b)
    d = d[np.isfinite(d)]
    n = len(d)
    dc = d - d.mean()
    var = np.dot(dc, dc) / n
    for k in range(1, lag + 1):
        var += 2 * (1 - k / (lag + 1)) * np.dot(dc[k:], dc[:-k]) / n
    t = d.mean() / np.sqrt(var / n)
    return float(t), float(stats.norm.cdf(t))


def scorecard(fc: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label, (a, b) in (("2012-2020 (development)", DEV), ("2021-2025 (holdout)", HOLDOUT)):
        part = fc[(fc.index.year >= a) & (fc.index.year <= b)].dropna(subset=["realised"])
        if part.empty:
            continue
        base = qlike(part.realised, part["HAR-X"])
        for m in MODELS + ["implied"]:
            loss = qlike(part.realised, part[m])
            t, p = diebold_mariano(loss, base) if m != "HAR-X" else (np.nan, np.nan)
            err = np.log(part[m]) - np.log(part.realised)
            rows.append({"period": label, "model": "VIX^2 (no model)" if m == "implied" else m,
                         "QLIKE": loss.mean(), "RMSE log": np.sqrt((err ** 2).mean()),
                         "bias log": err.mean(), "DM t vs HAR-X": t, "p (beats HAR-X)": p})
    return pd.DataFrame(rows)
