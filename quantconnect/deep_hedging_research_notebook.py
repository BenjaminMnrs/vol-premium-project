# Deep hedging, version 2 : volatilite qui change (Heston) et echeances variables.
#
# A coller en entier dans une cellule de research.ipynb, puis Maj+Entree.
# A la fin, les reseaux sont enregistres dans l'Object Store, pour le backtest.
# Tout est fixe avant de lancer : entrainement sur marches simules, test unique
# sur les vrais prix du SPY de 2012 a 2020.

import json
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

torch.manual_seed(0)
np.random.seed(0)
torch.set_num_threads(2)

# --- Reglages ---
DT = 1 / 252
MIN_DAYS, MAX_DAYS = 14, 40   # echeances possibles, en jours de bourse (comme la strategie)
TAU_MAX = MAX_DAYS * DT
COSTS_BP = [1, 10, 50]        # 1 pb : cout realiste sur SPY
ALPHA = 0.95                  # on minimise la perte moyenne des 5 % pires scenarios
BAND = 0.05                   # la regle de la strategie : on ne bouge qu'au-dela de 5 deltas
TRAIN_STEPS = 600
BATCH = 4096
N_TEST = 40_000

# Modele de Heston : la variance v est tiree vers THETA, avec ses propres chocs,
# correles negativement avec ceux du prix (quand l'indice chute, la volatilite monte)
KAPPA, THETA, XI, RHO = 3.0, 0.04, 0.7, -0.7
VOL0_RANGE = (0.08, 0.60)     # volatilite de depart, tiree au hasard
SUBSTEPS = 4                  # 4 petits pas par jour pour simuler plus precisement

NORMAL = torch.distributions.Normal(0.0, 1.0)


# --- Black-Scholes (taux nul) ---
def bs_d1(s, k, tau, vol):
    return (torch.log(s / k) + 0.5 * vol ** 2 * tau) / (vol * tau.sqrt())


def bs_delta(s, k, tau, vol):
    """Delta d'un straddle."""
    return 2 * NORMAL.cdf(bs_d1(s, k, tau, vol)) - 1


def bs_price(s, k, tau, vol):
    """Prix d'un straddle."""
    d1 = bs_d1(s, k, tau, vol)
    d2 = d1 - vol * tau.sqrt()
    return s * (2 * NORMAL.cdf(d1) - 1) - k * (2 * NORMAL.cdf(d2) - 1)


# --- Marches simules ---
def heston_implied(v, tau):
    """Volatilite 'juste' pour la duree restante : la variance moyenne attendue."""
    x = (KAPPA * tau).clamp(min=1e-8)
    return (THETA + (v - THETA) * (1 - torch.exp(-x)) / x).clamp(min=1e-6).sqrt()


def simulate(n):
    """Prix, volatilite 'implicite', strike et echeance de n scenarios."""
    log_vol0 = torch.empty(n).uniform_(*np.log(VOL0_RANGE))
    v = torch.exp(2 * log_vol0)
    log_s = torch.zeros(n)
    prices, variances = [torch.full((n,), 100.0)], [v]
    h = DT / SUBSTEPS
    for _ in range(MAX_DAYS):
        for _ in range(SUBSTEPS):
            z1, z2 = torch.randn(n), torch.randn(n)
            zv = RHO * z1 + (1 - RHO ** 2) ** 0.5 * z2
            vp = v.clamp(min=0)
            log_s = log_s - 0.5 * vp * h + (vp * h).sqrt() * z1
            v = v + KAPPA * (THETA - vp) * h + XI * (vp * h).sqrt() * zv
        prices.append(100 * torch.exp(log_s))
        variances.append(v.clamp(min=0))
    paths = torch.stack(prices, dim=1)
    var = torch.stack(variances, dim=1)
    days = torch.randint(MIN_DAYS, MAX_DAYS + 1, (n,))
    strike = 100 * (1 + 0.01 * (2 * torch.rand(n) - 1))   # strike au plus pres, a 1 % pres
    tau = (days[:, None] - torch.arange(MAX_DAYS + 1)[None, :]).clamp(min=0) * DT
    implied = heston_implied(var, tau)
    return paths, implied, strike, days


# --- Les facons de se couvrir ---
class HedgeNet(nn.Module):
    """(distance au strike, temps restant, couverture actuelle, delta BS, volatilite)
    -> nouvelle couverture entre -1 et 1."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(5, 32), nn.SiLU(),
            nn.Linear(32, 32), nn.SiLU(),
            nn.Linear(32, 1), nn.Tanh(),
        )

    def forward(self, features):
        return self.layers(features).squeeze(-1)


def features(s, k, tau, vol, previous, delta):
    """Toujours les memes informations, dans le notebook comme dans le backtest."""
    return torch.stack(
        [torch.log(s / k) / (vol * tau.sqrt()), tau / TAU_MAX, previous, delta, vol / 0.2],
        dim=-1,
    )


def hedge_positions(paths, implied, strike, days, method, net=None):
    """Couverture detenue chaque jour (0 apres l'echeance)."""
    n = paths.shape[0]
    previous = torch.zeros(n)
    positions = []
    for k in range(MAX_DAYS):
        active = k < days
        tau = ((days - k) * DT).clamp(min=DT)
        s, vol = paths[:, k], implied[:, k].clamp(min=0.02)
        delta = bs_delta(s, strike, tau, vol)
        if method == "Black-Scholes":
            new = delta
        elif method == "Bande 5 deltas":
            move = (delta - previous).abs() > BAND
            new = torch.where(move | (k == 0), delta, previous)
        else:
            new = net(features(s, strike, tau, vol, previous, delta))
        new = torch.where(active, new, torch.zeros_like(new))
        positions.append(new)
        previous = new
    return torch.stack(positions, dim=1)


def profit(paths, implied, strike, days, positions, cost_bp):
    """Resultat du vendeur, en points d'indice (indice a 100 au depart)."""
    cost = cost_bp / 10_000
    final = paths.gather(1, days[:, None]).squeeze(1)
    premium = bs_price(paths[:, 0], strike, days * DT, implied[:, 0])
    hedge = (positions * (paths[:, 1:] - paths[:, :-1])).sum(dim=1)
    held = torch.cat([torch.zeros(len(paths), 1), positions, torch.zeros(len(paths), 1)], 1)
    trades = (held[:, 1:] - held[:, :-1]).abs()          # le dernier = revente de la couverture
    fees = cost * (trades * paths).sum(dim=1)
    return premium - (final - strike).abs() + hedge - fees, fees


def cvar(pnl):
    losses = np.sort(-np.asarray(pnl))
    return float(losses[int(ALPHA * len(losses)):].mean())


# --- Entrainement : un reseau par niveau de couts ---
def train(cost_bp):
    net, w = HedgeNet(), torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.Adam(list(net.parameters()) + [w], lr=3e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, TRAIN_STEPS)
    for _ in range(TRAIN_STEPS):
        sample = simulate(BATCH)     # des scenarios neufs a chaque etape
        pnl, _ = profit(*sample, hedge_positions(*sample, "Reseau", net), cost_bp)
        loss = w + torch.relu(-pnl - w).mean() / (1 - ALPHA)   # CVaR (Rockafellar-Uryasev)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    return net.eval()


start = time.time()
nets = {}
for c in COSTS_BP:
    nets[c] = train(c)
    print(f"Reseau entraine pour {c} pb de couts ({time.time() - start:.0f} s)")


# --- Comparaison ---
METHODS = ["Black-Scholes", "Bande 5 deltas", "Reseau"]


def evaluate(sample, cost_bp):
    rows, monthly = [], {}
    with torch.no_grad():
        for m in METHODS:
            pnl, fees = profit(*sample, hedge_positions(*sample, m, nets[cost_bp]), cost_bp)
            monthly[m] = pnl.numpy()
            rows.append({"Couts (pb)": cost_bp, "Methode": m,
                         "Gain moyen": pnl.mean().item(), "Ecart-type": pnl.std().item(),
                         "CVaR 95 %": cvar(pnl), "Couts payes": fees.mean().item()})
    return rows, monthly


torch.manual_seed(1)
test = simulate(N_TEST)
sim = pd.DataFrame([r for c in COSTS_BP for r in evaluate(test, c)[0]])
print("\nMarches simules jamais vus (Heston, echeances de 14 a 40 jours)\n")
print(sim.round(3).to_string(index=False))


# --- Test unique sur les vrais prix du SPY, 2012-2020 ---
qb = QuantBook()
start_date, end_date = pd.Timestamp(2012, 1, 1), pd.Timestamp(2021, 1, 1)


def daily_closes(symbol):
    h = qb.history(symbol, start_date, end_date, Resolution.DAILY)["close"]
    h = h.droplevel(0) if isinstance(h.index, pd.MultiIndex) else h
    h.index = pd.to_datetime(h.index).normalize()
    return h[~h.index.duplicated(keep="last")]


spy = daily_closes(qb.add_equity("SPY").symbol)
try:
    vol = daily_closes(qb.add_index("VIX").symbol) / 100
    vol_source = "VIX (volatilite implicite a 30 jours du S&P 500)"
except Exception:
    vol = np.log(spy).diff().rolling(21).std() * np.sqrt(252)
    vol_source = "volatilite realisee sur 21 jours (VIX indisponible)"
market = pd.concat([spy, vol], axis=1, keys=["spy", "vol"]).dropna()
print(f"\nVolatilite utilisee : {vol_source}")

WINDOW = 21


def real_sample(step):
    starts = range(0, len(market) - WINDOW, step)
    p = np.stack([100 * market.spy.to_numpy()[i:i + MAX_DAYS + 1]
                  / market.spy.to_numpy()[i] if i + MAX_DAYS + 1 <= len(market)
                  else np.pad(100 * market.spy.to_numpy()[i:] / market.spy.to_numpy()[i],
                              (0, i + MAX_DAYS + 1 - len(market)), mode="edge")
                  for i in starts])
    v = np.stack([np.pad(market.vol.to_numpy()[i:i + MAX_DAYS + 1],
                         (0, max(0, i + MAX_DAYS + 1 - len(market))), mode="edge")
                  for i in starts])
    n = len(p)
    return (torch.tensor(p, dtype=torch.float32), torch.tensor(v, dtype=torch.float32),
            torch.full((n,), 100.0), torch.full((n,), WINDOW, dtype=torch.long)), \
        market.index[list(starts)]


real, _ = real_sample(5)
results = pd.DataFrame([r for c in COSTS_BP for r in evaluate(real, c)[0]])
print(f"\nVrais prix du SPY : {len(real[0])} fenetres d'un mois (elles se chevauchent)\n")
print(results.round(3).to_string(index=False))


# --- Courbes de resultat cumule, mois apres mois sans chevauchement ---
months, dates = real_sample(WINDOW)
fig, axes = plt.subplots(1, len(COSTS_BP), figsize=(15, 4), sharey=False)
summary = []
for ax, c in zip(axes, COSTS_BP):
    _, monthly = evaluate(months, c)
    for m in METHODS:
        ax.plot(dates, np.cumsum(monthly[m]), label=m)
        x = monthly[m]
        summary.append({"Couts (pb)": c, "Methode": m,
                        "Resultat total (% du nominal)": x.sum(),
                        "Pire mois": x.min(),
                        "Ratio gain / risque (annuel)": x.mean() / x.std() * np.sqrt(12)})
    ax.set_title(f"Couts de couverture : {c} pb")
    ax.set_ylabel("Resultat cumule (% du nominal)")
    ax.legend()
plt.tight_layout()
plt.show()
print(pd.DataFrame(summary).round(2).to_string(index=False))


# --- Enregistrement des reseaux pour le backtest ---
for c, net in nets.items():
    weights = {name: p.detach().numpy().tolist() for name, p in net.state_dict().items()}
    qb.object_store.save(f"deep_hedge_{c}bp", json.dumps({"tau_max": TAU_MAX, "weights": weights}))
print("\nReseaux enregistres :", ", ".join(f"deep_hedge_{c}bp" for c in COSTS_BP))
