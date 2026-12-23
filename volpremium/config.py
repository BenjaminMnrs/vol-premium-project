"""All settings, fixed before any run. Same values as the QuantConnect notebook."""

DT = 1 / 252
MIN_DAYS, MAX_DAYS = 14, 40       # option life in trading days, as in the strategy
TAU_MAX = MAX_DAYS * DT
COSTS_BP = [1, 10, 50]            # hedge cost per trade; 1 bp is realistic for SPY
ALPHA = 0.95                      # minimise the mean loss of the worst 5 % (CVaR 95)
BAND = 0.05                       # baseline rule: rebalance only beyond 5 deltas
TRAIN_STEPS = 600
BATCH = 4096
N_TEST = 40_000
WINDOW = 21                       # real-data test: one-month windows

# Heston: variance mean-reverts to THETA, its shocks are negatively correlated
# with price shocks (when the index falls, volatility rises)
KAPPA, THETA, XI, RHO = 3.0, 0.04, 0.7, -0.7
VOL0_RANGE = (0.08, 0.60)         # starting volatility, drawn at random
SUBSTEPS = 4                      # simulation sub-steps per day

TRAIN_SEED, TEST_SEED = 0, 1
REAL_START, REAL_END = "2012-01-01", "2021-01-01"
