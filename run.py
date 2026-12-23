"""One command for everything: computes the research results if needed, then opens the dashboard.

    python run.py             # first run: about 10-20 minutes of computing, then the browser opens
    python run.py --fast      # one network per cost instead of five (a few minutes)
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NEEDED = ["forecast_scorecard.csv", "strategy_summary.csv", "robust_verdict.csv"]


def main():
    fast = "--fast" in sys.argv
    if not all((ROOT / "results" / f).exists() for f in NEEDED):
        cmd = [sys.executable, str(ROOT / "scripts" / "run_research.py")] + (["--fast"] if fast else [])
        subprocess.run(cmd, check=True)
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(ROOT / "app.py")], check=True)


if __name__ == "__main__":
    main()
