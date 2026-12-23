from AlgorithmImports import *
from collections import deque
import numpy as np


class MomentumLongShort(QCAlgorithm):
    """Momentum 12-1 : chaque mois, achat des gagnantes et vente des perdantes.

    V2 : la taille des positions s'adapte a la volatilite passee de la strategie.
    """

    # --- Parametres a figer avant de toucher a 2021-2025 ---
    UNIVERSE_SIZE = 500   # actions US les plus echangees
    MIN_PRICE = 5         # on evite les penny stocks
    LOOKBACK = 252        # performance sur 12 mois...
    SKIP = 21             # ...en ignorant le dernier mois
    N_SIDE = 50           # 50 achats et 50 ventes (10 % de chaque cote)
    KEEP_RANK = 100       # on garde une action tant qu'elle reste dans les 20 %
    GROSS = 1.0           # exposition totale : 50 % achat + 50 % vente
    MAX_DRIFT = 0.5       # on retouche une position si elle s'ecarte de 50 % de sa cible

    # --- Ciblage de volatilite : fixe avant de lancer, un seul essai ---
    USE_VOL_TARGET = True  # False : on retrouve la V1
    TARGET_VOL = 0.12      # 12 % par an
    VOL_WINDOW = 126       # mesuree sur 6 mois, uniquement passes
    MAX_SCALE = 1.5        # jamais plus de 150 % d'exposition visee
    SCALE_STEP = 0.2       # on change la taille si elle doit bouger de plus de 20 %

    def initialize(self):
        self.set_start_date(2012, 1, 1)
        self.set_end_date(2020, 12, 31)
        # 1 M$ fictif : avec 100 positions, le minimum de 1 $ par ordre
        # peserait beaucoup trop lourd sur un petit compte
        self.set_cash(1_000_000)
        self.set_brokerage_model(
            BrokerageName.INTERACTIVE_BROKERS_BROKERAGE, AccountType.MARGIN
        )

        self.longs, self.shorts = [], []
        self.rebalance_needed = False

        self.scale = 1.0
        self.unit_returns = deque(maxlen=self.VOL_WINDOW)
        self.last_value = None    # capital a la cloture precedente
        self.last_gross = 0.0     # exposition a la cloture precedente

        self.set_benchmark("SPY")
        self.universe_settings.resolution = Resolution.DAILY
        self.universe_settings.leverage = 2.0
        self.universe_settings.schedule.on(self.date_rules.month_start())
        self.add_universe(self._select)

    # --- 1. Choisir les actions (une fois par mois) ---

    def _select(self, fundamental):
        eligible = [
            f for f in fundamental
            if f.has_fundamental_data and f.price > self.MIN_PRICE
        ]
        eligible.sort(key=lambda f: f.dollar_volume, reverse=True)
        ranking = self._rank([f.symbol for f in eligible[:self.UNIVERSE_SIZE]])
        if len(ranking) < 2 * self.KEEP_RANK:
            return Universe.UNCHANGED

        self.longs = self._pick(ranking, self.longs)
        self.shorts = self._pick(ranking[::-1], self.shorts)
        self.rebalance_needed = True
        return self.longs + self.shorts

    def _rank(self, symbols):
        """Classe les actions de la meilleure a la pire performance 12-1."""
        history = self.history(symbols, self.LOOKBACK + 1, Resolution.DAILY)
        if history.empty:
            return []
        closes = history["close"].unstack(level=0)
        scores = {}
        for symbol in symbols:
            if symbol not in closes.columns:
                continue
            prices = closes[symbol].dropna()
            if len(prices) < self.LOOKBACK + 1:  # cotee depuis moins d'un an
                continue
            scores[symbol] = prices.iloc[-1 - self.SKIP] / prices.iloc[0] - 1
        return sorted(scores, key=scores.get, reverse=True)

    def _pick(self, ranking, current):
        """Garde les positions encore bien classees, complete avec les meilleures."""
        still_good = set(ranking[:self.KEEP_RANK])
        kept = [s for s in current if s in still_good]
        already = set(kept)
        new = [s for s in ranking if s not in already]
        return kept + new[:self.N_SIDE - len(kept)]

    # --- 2. Passer les ordres ---

    def on_data(self, data):
        if len(data.bars) == 0:
            return
        self._record_day()

        # Decision a la cloture, execution a l'ouverture suivante
        if not self.rebalance_needed:
            return
        self.rebalance_needed = False

        resize_all = self._update_scale()
        weight = self.scale * self.GROSS / (2 * self.N_SIDE)
        targets = {s: weight for s in self.longs}
        targets.update({s: -weight for s in self.shorts})

        for holding in list(self.portfolio.values()):
            if holding.invested and holding.symbol not in targets:
                self.liquidate(holding.symbol)

        orders = []
        for symbol, target in targets.items():
            if not self.securities[symbol].has_data:
                continue
            current = (
                self.portfolio[symbol].holdings_value
                / self.portfolio.total_portfolio_value
            )
            if resize_all or abs(current - target) > self.MAX_DRIFT * weight:
                orders.append(PortfolioTarget(symbol, target))
        if orders:
            self.set_holdings(orders)

    # --- 3. Adapter la taille a la volatilite ---

    def _record_day(self):
        """Note le rendement du jour, ramene a 100 % d'exposition."""
        value = float(self.portfolio.total_portfolio_value)
        if self.last_value and self.last_gross > 0.1:
            daily_return = value / self.last_value - 1
            self.unit_returns.append(daily_return / self.last_gross)
        self.last_value = value
        self.last_gross = float(self.portfolio.total_holdings_value) / value

    def _update_scale(self):
        """Strategie agitee : on reduit. Calme : on augmente. Vrai si la taille change."""
        if not self.USE_VOL_TARGET or len(self.unit_returns) < self.VOL_WINDOW:
            return False
        volatility = np.std(self.unit_returns, ddof=1) * np.sqrt(252)
        if volatility == 0:
            return False
        wanted = min(self.TARGET_VOL / volatility, self.MAX_SCALE)
        if abs(wanted / self.scale - 1) <= self.SCALE_STEP:
            return False
        self.scale = float(wanted)
        self.plot("Taille", "Exposition visee", self.scale)
        return True

    def on_securities_changed(self, changes):
        for security in changes.added_securities:
            security.set_slippage_model(ConstantSlippageModel(0.0005))  # 0,05 %
