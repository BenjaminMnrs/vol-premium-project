"""Interactive 3D surfaces: the learned hedge next to the Black-Scholes delta.

Axes: distance to strike x time left; height: hedge chosen today, starting from
a position already equal to the Black-Scholes delta. Writes an HTML file you can
rotate with the mouse.

    python scripts/plot_surface_3d.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import torch  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402

from volpremium import config as C  # noqa: E402
from volpremium import deep_hedging as dh  # noqa: E402

VOL = 0.16
COSTS_SHOWN = [1, 50]


def surfaces(net):
    moneyness = np.linspace(-0.06, 0.06, 61)          # log(S / K)
    days_left = np.arange(1, C.MAX_DAYS + 1)
    m, d = np.meshgrid(moneyness, days_left)
    s = torch.tensor(100 * np.exp(m), dtype=torch.float32).ravel()
    tau = torch.tensor(d * C.DT, dtype=torch.float32).ravel()
    k = torch.full_like(s, 100.0)
    vol = torch.full_like(s, VOL)
    delta = dh.bs_delta(s, k, tau, vol)
    with torch.no_grad():
        hedge = net(dh.features(s, k, tau, vol, delta, delta))
    shape = m.shape
    return 100 * moneyness, days_left, delta.reshape(shape).numpy(), hedge.reshape(shape).numpy()


def main():
    fig = make_subplots(rows=1, cols=len(COSTS_SHOWN), specs=[[{"type": "surface"}] * len(COSTS_SHOWN)],
                        subplot_titles=[f"Hedging cost {c} bp" for c in COSTS_SHOWN])
    for i, c in enumerate(COSTS_SHOWN, start=1):
        net = dh.load(ROOT / "models" / f"hedge_net_{c}bp.pt")
        x, y, delta, hedge = surfaces(net)
        fig.add_trace(go.Surface(x=x, y=y, z=delta, opacity=0.35, colorscale="Greys",
                                 showscale=False, name="Black-Scholes delta"), row=1, col=i)
        fig.add_trace(go.Surface(x=x, y=y, z=hedge, colorscale="Viridis", showscale=False,
                                 name="Learned hedge"), row=1, col=i)
    axes = dict(xaxis_title="Distance to strike (%)", yaxis_title="Trading days left",
                zaxis_title="Hedge (delta)")
    fig.update_layout(title=f"Learned hedge (colour) vs Black-Scholes delta (grey), implied vol {VOL:.0%}",
                      scene=axes, scene2=axes, height=650)
    out = ROOT / "results" / "hedge_surface_3d.html"
    fig.write_html(out, include_plotlyjs="cdn")
    print(f"Written {out}")


if __name__ == "__main__":
    main()
