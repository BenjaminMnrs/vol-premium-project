from AlgorithmImports import *
from collections import namedtuple
import base64
from datetime import timedelta
from math import erf, exp, floor, log, pi, sqrt

import numpy as np

# --- Black-Scholes ecrit a la main, pour un straddle (call + put, meme strike) ---

Straddle = namedtuple("Straddle", "price delta gamma vega theta")


def norm_cdf(x):
    return 0.5 * (1 + erf(x / sqrt(2)))


def norm_pdf(x):
    return exp(-0.5 * x * x) / sqrt(2 * pi)


def implied_forward(call, put, strike, rate, years):
    """Parite call-put : C - P = e^(-rT) (F - K)."""
    return strike + (call - put) * exp(rate * years)


def price_straddle(spot, forward, strike, years, vol, rate):
    """Prix et grecques, par unite d'indice. Theta est par an."""
    discount = exp(-rate * years)
    carry = discount * forward / spot          # vaut e^(-qT), q = dividendes
    spread = vol * sqrt(years)
    d1 = log(forward / strike) / spread + 0.5 * spread
    d2 = d1 - spread

    price = discount * (
        forward * (2 * norm_cdf(d1) - 1) - strike * (2 * norm_cdf(d2) - 1)
    )
    delta = carry * (2 * norm_cdf(d1) - 1)
    gamma = 2 * carry * norm_pdf(d1) / (spot * spread)
    vega = 2 * spot * carry * norm_pdf(d1) * sqrt(years)
    theta = -0.5 * gamma * spot ** 2 * vol ** 2  # Ito : le loyer du gamma
    return Straddle(price, delta, gamma, vega, theta)


def implied_vol(price, spot, forward, strike, years, rate):
    """Volatilite qui redonne le prix du marche (dichotomie). None si impossible."""
    low, high = 0.005, 4.0
    if not (
        price_straddle(spot, forward, strike, years, low, rate).price
        < price
        < price_straddle(spot, forward, strike, years, high, rate).price
    ):
        return None
    for _ in range(60):
        middle = 0.5 * (low + high)
        if price_straddle(spot, forward, strike, years, middle, rate).price < price:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


# --- Nettoyage des prix ---

class CleanOptionPrices(SecurityDataFilter):
    """Ne garde que les cotations d'options plausibles.

    Une transaction mal enregistree suffit a fausser le capital et a stopper le
    backtest. On valorise donc uniquement avec l'achat / la vente affiches. Les
    limites dependent du strike, jamais du fait que le prix nous arrange ou non.
    """

    MAX_PRICE = 0.6      # prix maximum, en part du strike
    MAX_SPREAD = 0.05    # ecart achat-vente maximum, en part du strike

    def __init__(self, rejected):
        super().__init__()
        self.rejected = rejected

    def filter(self, vehicle, data):
        strike = float(data.symbol.id.strike_price)
        if float(data.value) > self.MAX_PRICE * strike:
            if len(self.rejected) < 20:
                self.rejected.append(
                    f"{data.end_time} {data.symbol.value} : {float(data.value):.2f}"
                )
            return False
        if data.data_type != MarketDataType.QUOTE_BAR:
            return False
        if data.bid is None or data.ask is None:
            return False
        bid, ask = float(data.bid.close), float(data.ask.close)
        return 0 < bid <= ask and ask - bid <= self.MAX_SPREAD * strike


# --- Reglement a l'echeance ---

class SettlementFill(ImmediateFillModel):
    """Le jour du reglement, l'option vaut exactement ce que l'indice lui doit.

    Le reste du temps, execution normale : on vend au prix acheteur affiche.
    """

    def __init__(self, settlement_values):
        super().__init__()
        self.settlement_values = settlement_values

    def market_fill(self, asset, order):
        fill = super().market_fill(asset, order)
        value = self.settlement_values.get(str(asset.symbol))
        if value is not None:
            fill.fill_price = value
            fill.fill_quantity = order.quantity
            fill.status = OrderStatus.FILLED
        return fill


# --- Le reseau de couverture, entraine dans research.ipynb ---

# Poids des reseaux entraines par deep_hedging_v2.py (memes graines, memes resultats).
# Le plan gratuit ne permet pas de les passer par l'Object Store : ils sont donc ici.
NETWORK_WEIGHTS = {  # nombres a virgule (float32) encodes en base64
    1: (
        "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"
    ),
}


class HedgeNetwork:
    """Relit les poids du reseau entraine dans le notebook et refait le meme calcul en numpy."""

    DT = 1 / 252

    def __init__(self, packed):
        flat = np.frombuffer(base64.b64decode(packed), dtype=np.float32).astype(float)
        self.tau_max = 40 / 252
        self.layers, start = [], 0
        for rows, cols in ((32, 5), (32, 32), (1, 32)):
            weight = flat[start:start + rows * cols].reshape(rows, cols)
            bias = flat[start + rows * cols:start + rows * cols + rows]
            self.layers.append((weight, bias))
            start += rows * cols + rows

    def __call__(self, spot, strike, years, vol, previous, delta):
        tau, vol = max(years, self.DT), max(vol, 0.02)   # memes limites qu'a l'entrainement
        x = np.array([log(spot / strike) / (vol * sqrt(tau)), tau / self.tau_max,
                      previous, delta, vol / 0.2])
        for i, (weight, bias) in enumerate(self.layers):
            x = weight @ x + bias
            x = np.tanh(x) if i == 2 else x / (1 + np.exp(-x))   # SiLU, puis tanh a la fin
        return float(x[0])


# --- La strategie ---

Snapshot = namedtuple("Snapshot", "time spot vol greeks hedge_price hedge_shares")


class ShortVolatility(QCAlgorithm):
    """Vente de volatilite sur le S&P 500, couverte en delta.

    Version 3 : comme la version 2 (options gardees jusqu'au reglement), mais la
    couverture peut etre choisie par le reseau entraine dans research.ipynb.
    """

    # --- Reglages fixes avant le lancement ---
    MIN_DAYS = 20        # on vend la premiere echeance mensuelle a plus de 20 jours
    NOTIONAL = 1.0       # indice couvert par les options / capital
    DELTA_BAND = 0.05    # on ne retouche la couverture qu'au-dela de 5 deltas
    MULTIPLIER = 100     # un contrat SPX = 100 fois l'indice
    HEDGE = "reseau"     # "reseau" ou "bande" (la regle des 5 deltas de la version 2)
    COST_BP = 1          # couts reels du SPY (le reseau a ete entraine pour 1 pb)

    def initialize(self):
        self.set_start_date(2012, 1, 1)
        self.set_end_date(2020, 12, 31)
        self.set_cash(1_000_000)
        self.set_brokerage_model(
            BrokerageName.INTERACTIVE_BROKERS_BROKERAGE, AccountType.MARGIN
        )

        self.settlement_values = {}
        self.rejected = []      # prix aberrants, affiches dans les logs a la fin
        self.add_security_initializer(self._prepare_option)

        self.spx = self.add_index("SPX", Resolution.MINUTE)
        self.spy = self.add_equity(
            "SPY", Resolution.MINUTE,
            data_normalization_mode=DataNormalizationMode.RAW,
        )
        self.set_benchmark(self.spy.symbol)
        if self.COST_BP > 1:
            # Cout ajoute a chaque achat ou vente de SPY, en plus des frais du courtier
            self.spy.set_slippage_model(ConstantSlippageModel(self.COST_BP / 10_000))
        self.network = None
        if self.HEDGE == "reseau":
            if self.COST_BP not in NETWORK_WEIGHTS:
                raise ValueError("Seul le reseau entraine pour COST_BP = 1 est inclus")
            self.network = HedgeNetwork(NETWORK_WEIGHTS[self.COST_BP])
        self.chain_symbol = Symbol.create_canonical_option(
            self.spx.symbol, Market.USA, "?SPX"
        )

        self.legs = None        # (call, put) choisis
        self.contracts = 0      # nombre de straddles vendus (0 = pas encore ouvert)
        self.last = None        # etat de la veille, pour expliquer le gain
        self.attribution = dict.fromkeys(
            ["Theta", "Gamma", "Vega", "Delta", "Reste", "Derniere nuit"], 0.0
        )
        self.skipped_days = 0
        self.closing = False    # reglement demande, pas encore execute
        self.sold = 0           # nombre de straddles vendus

        self.schedule.on(
            self.date_rules.every_day(self.spy.symbol),
            self.time_rules.before_market_close(self.spy.symbol, 30),
            self._daily,
        )
        self.schedule.on(
            self.date_rules.every_day(self.spy.symbol),
            self.time_rules.after_market_open(self.spy.symbol, 5),
            self._settle_if_due,
        )

    def _prepare_option(self, security):
        if security.type == SecurityType.INDEX_OPTION and not security.symbol.is_canonical():
            security.set_data_filter(CleanOptionPrices(self.rejected))
            security.set_fill_model(SettlementFill(self.settlement_values))

    # --- 1. La routine quotidienne, 30 minutes avant la cloture ---

    def _daily(self):
        if self.closing:
            self._finish_close()
            return
        if self.contracts > 0:
            self._explain_and_hedge()
        elif self.contracts == 0:
            self._choose_legs()

    def on_data(self, data):
        # Un contrat ajoute n'a un prix qu'a la minute suivante
        if self.closing:
            self._finish_close()
        elif self.legs and self.contracts == 0:
            self._open()

    # --- 2. Ouvrir et regler le straddle ---

    def _choose_legs(self):
        """Call et put de meme strike, au plus pres du niveau de l'indice."""
        self._drop_legs()
        spot = self.spx.price
        limit = self.time.date() + timedelta(days=self.MIN_DAYS)
        symbols = [c.symbol for c in self.option_chain(self.chain_symbol)]
        symbols = [s for s in symbols if s.id.date.date() >= limit]
        if not symbols or spot <= 0:
            return

        expiry = min(s.id.date for s in symbols)
        calls, puts = {}, {}
        for s in symbols:
            if s.id.date == expiry:
                side = calls if s.id.option_right == OptionRight.CALL else puts
                side[float(s.id.strike_price)] = s
        strikes = calls.keys() & puts.keys()
        if not strikes:
            return

        strike = min(strikes, key=lambda k: abs(k - spot))
        self.legs = (calls[strike], puts[strike])
        for leg in self.legs:
            self.add_index_option_contract(leg, Resolution.MINUTE)

    def _open(self):
        state = self._read_market()
        if state is None:
            return
        size = floor(
            self.NOTIONAL * float(self.portfolio.total_portfolio_value)
            / (self.MULTIPLIER * state.spot)
        )
        if size < 1:
            return
        for leg in self.legs:
            self.market_order(leg, -size)
        self.contracts = size
        self.sold += 1
        self._hedge(state, force=True)
        self._remember(state)

    def _settle_if_due(self):
        """Le matin de l'echeance : options reglees en argent, couverture vendue."""
        if self.contracts == 0 or self.closing:
            return
        if self.time.date() < self._settlement().date():
            return
        spot, strike = float(self.spx.price), float(self.legs[0].id.strike_price)
        call_value, put_value = max(spot - strike, 0.0), max(strike - spot, 0.0)

        old, units = self.last, self.contracts * self.MULTIPLIER
        self.attribution["Derniere nuit"] += (
            -units * (call_value + put_value - old.greeks.price)
            + old.hedge_shares * (float(self.spy.price) - old.hedge_price)
        )
        for leg, value in zip(self.legs, (call_value, put_value)):
            self.settlement_values[str(leg)] = value
        self.closing = True
        for leg in self.legs:
            self.liquidate(leg)
        self._finish_close()

    def _finish_close(self):
        """On garde la couverture tant que les options ne sont pas toutes reglees."""
        if any(self.portfolio[leg].invested for leg in self.legs):
            return
        self.liquidate(self.spy.symbol)
        self.closing = False
        self.contracts = 0
        self.last = None
        self._drop_legs()

    def _drop_legs(self):
        if self.legs:
            for leg in self.legs:
                self.remove_security(leg)
        self.legs = None

    # --- 3. Lire le marche avec notre Black-Scholes ---

    def _read_market(self):
        prices = []
        for leg in self.legs:
            option = self.securities[leg]
            bid, ask = float(option.bid_price), float(option.ask_price)
            if bid <= 0 or ask < bid:
                return None
            prices.append(0.5 * (bid + ask))
        call, put = prices
        spot, hedge_price = float(self.spx.price), float(self.spy.price)
        strike = float(self.legs[0].id.strike_price)
        years = self._years_left()
        if years <= 0 or spot <= 0 or hedge_price <= 0:
            return None

        rate = float(self.risk_free_interest_rate_model.get_interest_rate(self.time))
        forward = implied_forward(call, put, strike, rate, years)
        vol = implied_vol(call + put, spot, forward, strike, years, rate)
        if vol is None:
            # Presque a l'echeance, l'option n'a plus de valeur temps mesurable :
            # on garde la derniere volatilite connue pour rester couvert
            if self.last is None:
                return None
            vol = self.last.vol
        greeks = price_straddle(spot, forward, strike, years, vol, rate)
        return Snapshot(self.time, spot, vol, greeks, hedge_price, 0)

    def _years_left(self):
        end = self._settlement().replace(hour=9, minute=30)
        return (end - self.time).total_seconds() / (365 * 86400)

    def _settlement(self):
        """Dernier jour de bourse a la date d'echeance ou juste avant.

        Jusqu'en 2015, l'echeance officielle est notee le samedi.
        """
        day = self.legs[0].id.date
        while not self.spy.exchange.hours.is_date_open(day):
            day -= timedelta(days=1)
        return day

    # --- 4. Couvrir le delta avec des actions SPY ---

    def _hedge(self, state, force=False):
        units = self.contracts * self.MULTIPLIER
        # On a vendu le straddle : notre delta est l'oppose, on le compense
        held = float(self.portfolio[self.spy.symbol].quantity)
        current = held * state.hedge_price / (units * state.spot)
        if self.network is None:
            wanted = state.greeks.delta
            if not force and abs(wanted - current) <= self.DELTA_BAND:
                return
        else:
            wanted = self.network(
                state.spot, float(self.legs[0].id.strike_price), self._years_left(),
                state.vol, current, state.greeks.delta,
            )
            self.plot("Couverture", "Reseau", wanted)
            self.plot("Couverture", "Black-Scholes", state.greeks.delta)
        shares = round(units * wanted * state.spot / state.hedge_price - held)
        if shares != 0:
            self.market_order(self.spy.symbol, shares)

    def _remember(self, state):
        held = float(self.portfolio[self.spy.symbol].quantity)
        self.last = state._replace(hedge_shares=held)

    # --- 5. Expliquer le gain du jour ---

    def _explain_and_hedge(self):
        state = self._read_market()
        if state is None:
            self.skipped_days += 1
            return
        old, units = self.last, self.contracts * self.MULTIPLIER
        move = state.spot - old.spot
        years = (state.time - old.time).total_seconds() / (365 * 86400)

        hedge = old.hedge_shares * (state.hedge_price - old.hedge_price)
        total = -units * (state.greeks.price - old.greeks.price) + hedge
        parts = {
            "Theta": -units * old.greeks.theta * years,
            "Gamma": -units * 0.5 * old.greeks.gamma * move ** 2,
            "Vega": -units * old.greeks.vega * (state.vol - old.vol),
            "Delta": -units * old.greeks.delta * move + hedge,
        }
        parts["Reste"] = total - sum(parts.values())
        for name, value in parts.items():
            self.attribution[name] += value
            self.plot("Explication du gain", name, self.attribution[name])
        self.plot("Volatilite", "Implicite", 100 * state.vol)

        self._hedge(state)
        self._remember(state)

    def on_end_of_algorithm(self):
        for name, value in self.attribution.items():
            self.log(f"{name} : {value:,.0f} $")
        self.log(f"Jours sans prix utilisable : {self.skipped_days}")
        self.log(f"Straddles vendus : {self.sold}")
        for line in self.rejected:
            self.log(f"Prix aberrant ignore : {line}")
