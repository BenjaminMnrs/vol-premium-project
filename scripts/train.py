"""Train one hedging network per cost level on simulated Heston markets,
then compare it with the two baselines on 40,000 unseen simulated scenarios.

    python scripts/train.py
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from volpremium import config as C  # noqa: E402
from volpremium import deep_hedging as dh  # noqa: E402
from volpremium.simulation import simulate_heston  # noqa: E402


def main():
    torch.set_num_threads(max(1, torch.get_num_threads()))
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)

    start = time.time()
    nets = dh.train_all(log=lambda m: print(f"{m} ({time.time() - start:.0f} s)", flush=True))
    for c, net in nets.items():
        dh.save(net, ROOT / "models" / f"hedge_net_{c}bp.pt")

    torch.manual_seed(C.TEST_SEED)
    table = dh.evaluate_table(simulate_heston(C.N_TEST), nets)
    table.to_csv(ROOT / "results" / "simulated_heston.csv", index=False)
    print("\nUnseen simulated Heston markets (maturities 14-40 days)\n")
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
